import math
import os

import pandas as pd
import torch
from matplotlib import pyplot as plt
from torch import nn, Tensor
from torch.nn.functional import silu
from tqdm import tqdm

from models.common import Conv, C3, SPPF, Concat
from models.modules.quant_blocks import QuantConv, QuantC3, QuantSPPF, QuantDetect
from models.modules.quant_ops import QuantUpsample, QuantConcat, Quantizer, QuantPreprocess, QuantConv2d, QuantSiLU, \
    QuantizedOperator
from models.yolo import Detect, BaseModel, DetectionModel
from utils.general import TQDM_BAR_FORMAT


def quant_convert(model, a_bits=8, w_bits=8, bn_fuse=False, use_lut=False):
    for i in range(len(model.save)):
        model.save[i] += 1
    model.model = nn.Sequential(QuantPreprocess(), *model.model)
    for i, (name, child) in enumerate(model.model.named_children()):
        if isinstance(child, Conv):
            if i in [1]:
                quant_child = QuantConv(child, a_bits=a_bits, w_bits=8, bn_fuse=bn_fuse, use_lut=use_lut)
            else:
                quant_child = QuantConv(child, a_bits=a_bits, w_bits=w_bits, bn_fuse=bn_fuse, use_lut=use_lut)
        elif isinstance(child, C3):
            if i in [18, 21, 24]:
                quant_child = QuantC3(child, a_bits=a_bits, w_bits=w_bits, bn_fuse=bn_fuse, use_lut=use_lut)
            else:
                quant_child = QuantC3(child, a_bits=a_bits, w_bits=w_bits, bn_fuse=bn_fuse, use_lut=use_lut)
        elif isinstance(child, SPPF):
            quant_child = QuantSPPF(child, a_bits=a_bits, w_bits=w_bits, bn_fuse=bn_fuse, use_lut=use_lut)
        elif isinstance(child, nn.Upsample):
            quant_child = QuantUpsample(child, a_bits=a_bits)
        elif isinstance(child, Concat):
            quant_child = QuantConcat(dim=child.d, a_bits=a_bits)
        elif isinstance(child, Detect):
            quant_child = QuantDetect(child, a_bits=8, w_bits=8)
        else:
            continue
        if hasattr(child, 'f'):
            if isinstance(child.f, list):
                child.f = [(f + 1 if f != -1 else -1) for f in child.f]
            elif isinstance(child.f, int):
                child.f = (child.f + 1) if child.f != -1 else -1
            setattr(quant_child, 'f', child.f)
        if hasattr(child, 'i'):
            setattr(quant_child, 'i', child.i + 1)
        setattr(model.model, name, quant_child)
    return model


def update_thresholds(model: BaseModel, epoch, *args):
    epochs, scaling_grads = args[0], args[1]
    # epoch, period = epoch, epochs // 16
    epoch, period = epoch, epochs
    if scaling_grads:
        thr1 = torch.tensor(0.1 + 0.35 * ((epoch / period) - math.floor(epoch / period)))
        thr2 = torch.tensor(0.1 - 0.05 * ((epoch / period) - math.floor(epoch / period)))
        g_min = torch.tensor(1 - 0.1 * ((epoch / period) - math.floor(epoch / period)))
    else:
        thr1 = torch.tensor(0.0)
        thr2 = torch.tensor(0.0)
        g_min = torch.tensor(1.0)
    for n, m in model.named_modules():
        if isinstance(m, Quantizer):
            m.thr1 = thr1.to(m.scale.device)
            m.thr2 = thr2.to(m.scale.device)
            m.g_min = g_min.to(m.scale.device)


def plot_weight_hist(model: BaseModel, epoch, *args) -> None:
    save_dir = args[2]
    for (n, m) in model.named_modules():
        if isinstance(m, QuantConv2d):
            directory = save_dir / 'weight_hist' / n
            if not os.path.exists(directory):
                os.makedirs(directory)
            w = m.weight.detach()
            wq = m.weight_quantizer(w)
            w, qw = w[0].flatten().cpu(), wq.value[0].flatten().cpu()
            w_min, w_max = min(w.min(), qw.min()).item(), max(w.max(), qw.max()).item()
            data = {'fp weight': w, 'quantized weight': qw}
            plt.close()
            plt.figure(figsize=(10, 6))
            df = pd.DataFrame(data)
            df.plot.hist(bins=200, density=True, histtype='barstacked', range=[w_min, w_max])
            plt.title(n)
            plt.savefig(directory / ('epoch%d.png' % epoch))
            plt.close()


def in_range(x: Tensor, r_min, r_max) -> Tensor:
    return torch.logical_and(torch.ge(x, r_min), torch.le(x, r_max))


@torch.no_grad()
def gr_p(x: Tensor, max_val, min_val, thr1: Tensor, thr2: Tensor, g_min: Tensor, g_max=1):
    if torch.eq(g_min, 1.0):
        mul_p = torch.ones_like(x)
    else:
        p0 = x - x.round()
        mul_p = torch.ones_like(x)
        mul_p[in_range(p0, -0.5, -thr1)] = (p0[in_range(p0, -0.5, -thr1)] - (-0.5)) * (g_min - g_max) / (
                (-thr1) - (-0.5)) + g_max
        mul_p[in_range(p0, -thr1, 0)] = g_min
        mul_p[in_range(p0, 0, thr2)] = (p0[in_range(p0, 0, thr2)] - 0) * (g_max - g_min) / (thr2 - 0) + g_min
        mul_p[in_range(p0, thr2, 0.5)] = g_max
        mul_p[x >= max_val], mul_p[x <= min_val] = (x - max_val)[x >= max_val], 0
        # mul_p[x >= max_val], mul_p[x <= min_val] = 0, 0
        if x.shape[0] == 255:
            mul_p[4], mul_p[89], mul_p[174] = 1, 1, 1
        if x.shape[0] == 75:
            mul_p[4], mul_p[29], mul_p[54] = 1, 1, 1
    return mul_p


@torch.no_grad()
def gr_n(x: Tensor, max_val, min_val, thr1: Tensor, thr2: Tensor, g_min: Tensor, g_max=1):
    if torch.eq(g_min, 1.0):
        mul_n = torch.ones_like(x)
    else:
        n0 = x - x.round()
        mul_n = torch.ones_like(x)
        mul_n[in_range(n0, thr1, 0.5)] = (n0[in_range(n0, thr1, 0.5)] - 0.5) * (g_min - g_max) / (
                thr1 - 0.5) + g_max
        mul_n[in_range(n0, 0, thr1)] = g_min
        mul_n[in_range(n0, -thr2, 0)] = (n0[in_range(n0, -thr2, 0)] - 0) * (g_max - g_min) / (-thr2 - 0) + g_min
        mul_n[in_range(n0, -0.5, -thr2)] = g_max
        mul_n[x >= max_val], mul_n[x <= min_val] = 0, (min_val - x)[x <= min_val]
        # mul_n[x >= max_val], mul_n[x <= min_val] = 0, 0
        if x.shape[0] == 255:
            mul_n[4], mul_n[89], mul_n[174] = 1, 1, 1
        if x.shape[0] == 75:
            mul_n[4], mul_n[29], mul_n[54] = 1, 1, 1
    return mul_n


class OscillationTrack:
    def __init__(self):
        self.last_weight = None
        self.last_direction = None
        self.oscillating_ratio = 0
        self.oscillation_len = torch.ones(512, 256, 3, 3)

    @torch.no_grad()
    def __call__(self, *args):
        model = args[0]
        module = dict(model.named_modules())['model.8.conv']
        weight = module.quant_weight
        self.oscillation_len = self.oscillation_len.to(weight.device)
        if self.last_weight is not None:
            direction = torch.sign(weight - self.last_weight)
            is_updating = torch.ne(direction, 0)
            num_updating = is_updating[is_updating].numel()
            if self.last_direction is not None:
                is_oscillating = torch.eq(self.last_direction * direction, -1)
                self.oscillation_len.mul_(is_oscillating.int()).add_(is_oscillating.int())
                if num_updating > 0:
                    self.oscillating_ratio = is_oscillating[is_oscillating].numel() / num_updating
                else:
                    self.oscillating_ratio = 0.0
            self.last_direction = direction
        self.last_weight = weight


def calibrate(model: nn.Module, loader, resume):
    if resume:
        for m in model.modules():
            if isinstance(m, QuantSiLU) and m.use_lut:
                m.lut_ready.copy_(torch.tensor([True], device=m.lut_ready.device))
        return
    device = model.model[0].scale_in.device
    model.train()
    pbar = enumerate(loader)
    pbar = tqdm(pbar, total=len(loader), bar_format=TQDM_BAR_FORMAT)  # progress bar
    with torch.no_grad():
        for i, (imgs, targets, paths, _) in pbar:
            if i > 20:
                break
            imgs = imgs.to(device, non_blocking=True).float()
            model(imgs)


def freeze_quant(**kwargs):
    model, imgsz = kwargs['model'], kwargs['imgsz']
    p0 = [p for p in model.parameters() if p.dtype.is_floating_point][0]
    device, dtype = p0.device, p0.dtype
    dummy_input = torch.zeros(1, 3, imgsz, imgsz, device=device)
    for (n, m) in model.named_modules():
        if isinstance(m, QuantizedOperator):
            m.trace = True
    with torch.inference_mode():
        model(dummy_input)
    for (n, m) in model.named_modules():
        if isinstance(m, QuantizedOperator):
            m.trace = False


def qact_loss(model):
    aux_loss_sum, lut_count = 0.0, 0
    for m in model.modules():
        if isinstance(m, QuantSiLU):
            aux_loss_sum += m.aux_loss
            lut_count += 1
            m.aux_loss = None

    if lut_count > 0:
        aux_loss_avg = aux_loss_sum / lut_count
    else:
        aux_loss_avg = 0.0
    return aux_loss_avg * 1


def silu_mode(model: DetectionModel, train=False):
    for (n, p) in model.named_parameters():
        if 'context_net' in n:
            p.requires_grad = train


def init_silu_lut(model:DetectionModel):
    device = model.model[0].scale_in.device
    for m in model.modules():
        if isinstance(m, QuantSiLU) and m.use_lut:
            m.init_lut()
