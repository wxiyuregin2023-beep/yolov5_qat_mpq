from math import inf
from typing import List, Optional
import torch
import torch.nn.functional as func
from torch import nn, Tensor, tensor
from torch.autograd import Function
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class IntQuantTensor:
    q: Tensor
    scale: Tensor
    zero_point: Tensor
    prequant: Optional[Tensor]
    bits: torch.IntTensor
    training: bool

    def __init__(self, q, scale, zero_point, bits, training, uint=False, prequant=None):
        assert not q.isnan().any()
        assert not scale.isnan().any()
        assert not zero_point.isnan().any()
        q_type = torch.uint8 if uint else torch.int8
        zero_point = tensor(zero_point, device=q.device).to(q_type)
        if not isinstance(bits, torch.IntTensor):
            bits = tensor(bits, device=q.device).to(torch.int8)
        # if training:
        #     self.q = q
        # else:
        #     self.q = tensor(q, device=q.device).to(q_type)
        self.q = q
        self.scale = scale
        self.zero_point = zero_point
        self.bits = bits
        self.training = training
        self.prequant = prequant

    def dequantize(self) -> Tensor:
        f_dtype = self.scale.dtype
        return self.scale * (self.q.to(f_dtype) - self.zero_point.to(f_dtype))

    @property
    def value(self) -> Tensor:
        return self.dequantize()

    @property
    def dtype(self):
        return self.q.dtype

    @property
    def shape(self):
        return self.q.shape

    def __getitem__(self, index):
        assert isinstance(index[1], slice) and isinstance(index[2], slice)
        return IntQuantTensor(self.q[index], self.scale, self.zero_point, self.bits, self.training)

    def chunk(self, *args, **kwargs):
        q_list = self.q.chunk(*args, **kwargs)
        int_q_tensors = [IntQuantTensor(q, self.scale, self.zero_point, self.bits, self.training) for q in q_list]
        return int_q_tensors

    def split(self, *args, **kwargs):
        q_list = self.q.split(*args, **kwargs)
        int_q_tensors = [IntQuantTensor(q, self.scale, self.zero_point, self.bits, self.training) for q in q_list]
        return int_q_tensors

    def roll(self, *args, **kwargs):
        q_roll = self.q.roll(*args, **kwargs)
        if self.prequant is not None:
            prequant_roll = self.prequant.roll(*args, **kwargs)
        else:
            prequant_roll = None
        return IntQuantTensor(q_roll, self.scale, self.zero_point, self.bits, self.training, prequant=prequant_roll)

    def __str__(self):
        return (f"IntQuantTensor:\n\n"
                f"value\n{self.value},\n\n"
                f"q\n{self.q},\n\n"
                f"scale\n{self.scale},\n\n"
                f"zero_point\n{self.zero_point},\n\n"
                f"bits\n{self.bits},\n\n"
                f"training\n{self.training},\n\n")

    def __repr__(self):
        return self.__str__()

    def detach_(self):
        self.q.detach_(), self.scale.detach_(), self.zero_point.detach_(), self.bits.detach_(),

    def detach(self):
        values = [
            self.q.detach(),
            self.scale.detach(),
            self.zero_point.detach(),
            self.bits.detach(),
            self.training
        ]
        return IntQuantTensor(*values)

    def to(self, *args, **kwargs):
        values = [
            self.q.to(*args, **kwargs),
            self.scale.to(*args, **kwargs),
            self.zero_point.to(*args, **kwargs),
            self.bits.to(*args, **kwargs),
            self.training
        ]
        return IntQuantTensor(*values)

    def cuda(self, *args, **kwargs):
        values = [
            self.q.cuda(*args, **kwargs),
            self.scale.cuda(*args, **kwargs),
            self.zero_point.cuda(*args, **kwargs),
            self.bits.cuda(*args, **kwargs),
            self.training
        ]
        return IntQuantTensor(*values)

    def half(self):
        values = [
            self.q.half(),
            self.scale.half(),
            self.zero_point.half(),
            self.bits.half(),
            self.training
        ]
        return IntQuantTensor(*values)

    def float(self):
        values = [
            self.q.float(),
            self.scale.float(),
            self.zero_point.float(),
            self.bits.float(),
            self.training
        ]
        return IntQuantTensor(*values)

    def cpu(self, *args, **kwargs):
        values = [
            self.q.cpu(*args, **kwargs),
            self.scale.cpu(*args, **kwargs),
            self.zero_point.cpu(*args, **kwargs),
            self.bits.cpu(*args, **kwargs),
            self.training
        ]
        return IntQuantTensor(*values)


class QuantizedOperator(nn.Module):
    def __init__(self, a_bits=8, uint=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.a_bits = a_bits
        self.output_quantizer = AsymmetricQuantizer(
            bits=a_bits, activation_weight_flag=1,
            observer=1, q_level='L', channels=None, uint=uint
        )
        self.trace = False
        # self.register_buffer('trace', torch.tensor(False, dtype=torch.bool))

    @staticmethod
    def rescale_multiplier(rescale: Tensor, m0_msb=10):
        exp = torch.log2(rescale.to(torch.float32) / (2 ** m0_msb)).ceil().to(torch.int8)
        m0 = (rescale / (2.0 ** exp)).round().clamp(0, 2 ** m0_msb).to(torch.int16)
        assert not m0.isnan().any()
        assert not m0.isinf().any()
        assert not exp.isnan().any()
        assert not exp.isinf().any()
        # if exp.le(-32).any():
        #     print('')
        # print(m0.flatten().tolist(), exp.flatten().tolist())
        return m0, exp

    @staticmethod
    def rsr(x: torch.Tensor, bits: torch.IntTensor) -> Tensor:
        assert x.dtype in (torch.int32, torch.int64)
        assert bits.dtype == torch.int8

        bits_unsigned = bits.to(torch.uint8)  # 转为 uint8 以满足 Pow 的要求
        bits_minus_1 = bits_unsigned - 1
        ones = torch.ones_like(bits_minus_1, dtype=torch.int32)

        # 导出为 Mul(ones, Pow(2, bits_minus_1))
        # offset = torch.bitwise_left_shift(ones, bits_minus_1)
        offset = ones << bits_minus_1

        shift_31 = torch.tensor(31, dtype=torch.uint8, device=x.device)

        # 导出为 Div(x, Pow(2, 31))  <--- 这就是算术右移！
        # sign = torch.bitwise_right_shift(x, shift_31)
        sign = x >> shift_31

        offset1 = offset - sign
        y_add = x + offset1

        # 导出为 Div(y_add, Pow(2, bits_unsigned)) <--- 这就是算术右移！
        # y = torch.bitwise_right_shift(y_add, bits_unsigned)
        y = y_add >> bits_unsigned
        return y

    # @staticmethod
    # def rsr(x: torch.IntTensor, bits: torch.IntTensor) -> torch.IntTensor:
    #     """
    #     right shift + round
    #     :param x: 输入整数张量 dtype=torch.int32
    #     :param bits: 右移位数张量 dtype=torch.int8
    #     """
    #     assert x.dtype in (torch.int32, torch.int64)
    #     assert bits.dtype == torch.int8
    #     bits = bits.to(torch.uint8)
    #
    #     # 计算偏移量(2^(n-1))用于四舍五入
    #     offset = torch.ones_like(bits, dtype=torch.int32) << (bits - 1)
    #
    #     # 处理负数的情况
    #     sign = x >> 31  # 获取符号位
    #     offset = offset - sign  # 调整负数的偏移量
    #
    #     y = (x + offset) >> bits
    #     return y


class WeightQuantizedOperator(QuantizedOperator):
    def __init__(self, channels=None, a_bits=8, w_bits=8, uint=False, *args, **kwargs):
        # QuantizedOperator.__init__(self, a_bits, uint=uint)
        super().__init__(a_bits, uint=uint, *args, **kwargs)
        self.w_bits = w_bits
        self.weight_quantizer = SymmetricQuantizer(
            bits=w_bits, activation_weight_flag=0, channels=channels, observer=0, q_level='C'
        )


class Quantizer(nn.Module):
    def __init__(self, bits, activation_weight_flag, observer: int, q_level, channels=None, uint=False):
        super(Quantizer, self).__init__()
        self.bits = bits
        self.uint = uint
        if observer == 0:
            self.observer = self.MinMaxObserver(bits, q_level, channels)
        elif observer == 1:
            self.observer = self.MovingAverageMinMaxObserver(bits, q_level, channels, uint=uint)
        else:
            raise Exception('Observer Type Error')
        self.activation_weight_flag = activation_weight_flag
        self.init_qminmax()

        # scale/zero_point/eps
        if self.observer.q_level == "L":
            self.register_buffer("scale", torch.ones(1, dtype=torch.float32))
            self.register_buffer("zero_point", torch.zeros(1, dtype=torch.int8))
        elif self.observer.q_level == "C":
            self.register_buffer("scale", torch.ones((self.observer.out_channels, 1, 1, 1), dtype=torch.float32))
            self.register_buffer("zero_point", torch.zeros((self.observer.out_channels, 1, 1, 1), dtype=torch.int8))
        self.register_buffer("eps", tensor(torch.finfo(torch.float32).eps, dtype=torch.float32))

        # others
        self.thr1 = tensor(0.0, dtype=torch.float32)
        self.thr2 = tensor(0.0, dtype=torch.float32)
        self.g_min = tensor(1.0, dtype=torch.float32)

    def update_qparams(self):
        raise NotImplementedError

    def set_qminmax(self):
        raise NotImplementedError

    def init_qminmax(self):
        raise NotImplementedError

    def set_bw(self, bit: int):
        self.bits = bit
        self.set_qminmax()
        self.update_qparams()

    def forward(self, x: Tensor, keep_prequant=False):
        assert not x.isnan().any()
        assert not x.isinf().any()
        if self.bits == 1:
            raise Exception("！Binary quantization is not supported ！")
        elif self.bits == 32:
            return x
        else:
            if self.training:
                self.observer.forward(x)  # 更新最小最大值
                self.update_qparams()  # 更新 scale 和 zero_point
            min_val, max_val = (self.observer.min_val, self.observer.max_val) if self.training or isinstance(
                self.observer, self.MinMaxObserver) else (self.observer.running_min_val, self.observer.running_max_val)
            shifted_x = x / self.scale.clone() + self.zero_point.clone()
            q = self.round(  # 根据公式计算出量化值
                shifted_x,
                min_val / self.scale + self.zero_point,
                max_val / self.scale + self.zero_point,
                self.quant_min_val, self.quant_max_val
            )
            # 量化值打包输出
            output = IntQuantTensor(
                q, self.scale.clone(), self.zero_point.clone(), self.bits, self.training, self.uint,
                shifted_x if keep_prequant else None)
        return output

    # 取整(ste)
    def round(self, x, min_val, max_val, q_min, q_max) -> Tensor:
        activation_weight_flag = 0 if isinstance(self, SymmetricQuantizer) else 1
        if activation_weight_flag == 1:
            if self.training:
                output = self.ActRound.apply(
                    x, min_val, max_val, q_min, q_max
                ).clamp(q_min, q_max)
            else:
                output = x.round().clamp(q_min, q_max)
        else:
            if self.training:
                output = self.WeightRound.apply(
                    x, min_val, max_val, q_min, q_max, self.thr1, self.thr2, self.g_min
                )
            else:
                max_val = torch.max(torch.abs(min_val), torch.abs(max_val))
                min_val = -max_val
                output = x.round().clamp(min_val, max_val)
        return output

    # ********************* quantizers（量化器，量化） *********************
    # 取整(饱和/截断ste)
    class WeightRound(Function):
        @staticmethod
        def forward(self, *args, **kwargs):
            x, min_val, max_val, q_min, q_max, thr1, thr2, g_min = \
                args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7]
            max_val = torch.max(torch.abs(min_val), torch.abs(max_val))
            min_val = -max_val
            q = x.round().clamp(q_min, q_max)
            self.save_for_backward(x, min_val, max_val, thr1, thr2, g_min)
            return q

        @staticmethod
        def backward(self, *grad_output):
            x, min_val, max_val, thr1, thr2, g_min = self.saved_tensors

            mask_pos, mask_neg = torch.gt(grad_output[0], 0), torch.lt(grad_output[0], 0)
            from utils.quantization import gr_p, gr_n
            gp = gr_p(x, max_val, min_val, thr1, thr2, g_min)
            gn = gr_n(x, max_val, min_val, thr1, thr2, g_min)
            g_round = mask_pos * gp + mask_neg * gn
            grad_input = g_round * grad_output[0]

            return grad_input, None, None, None, None, None, None, None

    # ********************* quantizers（量化器，量化） *********************
    # 取整(饱和/截断ste)
    class ActRound(Function):
        @staticmethod
        def forward(self, *args, **kwargs):
            q = args[0].round()
            return q

        @staticmethod
        def backward(self, *grad_output):
            grad_input = grad_output[0].clone()
            return grad_input, None, None, None, None

    # ********************* observers(统计min/max) *********************
    class ObserverBase(nn.Module):
        def __init__(self, bits, q_level, uint=False):
            super().__init__()
            self.q_level = q_level
            self.bits = bits
            self.uint = uint

        def update_range(self, min_val, max_val):
            raise NotImplementedError

        @torch.no_grad()
        def forward(self, x):
            if self.q_level == "L":  # layer级(activation/weight)
                if self.bits >= 6:
                    min_val, max_val = torch.min(x), torch.max(x)
                else:
                    if self.uint:
                        min_val, max_val = torch.min(x), torch.max(x)
                    else:
                        var, mean = torch.var_mean(x)
                        std = var.sqrt()
                        min_val0, max_val0 = mean - 4 * std, mean + 4 * std
                        min_val, max_val = torch.maximum(torch.min(x), min_val0), torch.minimum(torch.max(x), max_val0)
                    # var, mean = torch.var_mean(x)
                    # std = var.sqrt()
                    # min_val0, max_val0 = mean - 4 * std, mean + 4 * std
                    # min_val, max_val = torch.maximum(torch.min(x), min_val0), torch.minimum(torch.max(x), max_val0)
            elif self.q_level == "C":  # channel级(conv_weight)
                x = x.flatten(1, -1)
                if self.bits >= 6:
                    min_val, max_val = torch.min(x, dim=1)[0], torch.max(x, dim=1)[0]
                else:
                    var, mean = torch.var_mean(x, dim=1)
                    std = var.sqrt()
                    min_val0, max_val0 = mean - 3 * std, mean + 3 * std
                    min_val, max_val = (torch.maximum(torch.min(x, dim=1)[0], min_val0),
                                        torch.minimum(torch.max(x, dim=1)[0], max_val0))
            elif self.q_level == "FC":  # channel级(fc_weight)
                min_val = torch.min(x, 1, keepdim=True)[0]
                max_val = torch.max(x, 1, keepdim=True)[0]
            else:
                raise Exception("q_level exception")
            self.update_range(min_val, max_val)

    class MinMaxObserver(ObserverBase):
        def __init__(self, bits, q_level, out_channels):
            super().__init__(bits, q_level)
            self.num_flag = 0
            self.out_channels = out_channels
            if self.q_level == "L":
                self.register_buffer("min_val", torch.zeros(1, dtype=torch.float32))
                self.register_buffer("max_val", torch.zeros(1, dtype=torch.float32))
            elif self.q_level == "C":
                self.register_buffer("min_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32))
                self.register_buffer("max_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32))
            elif self.q_level == "FC":
                self.register_buffer("min_val", torch.zeros((out_channels, 1), dtype=torch.float32))
                self.register_buffer("max_val", torch.zeros((out_channels, 1), dtype=torch.float32))

        def update_range(self, min_val_cur, max_val_cur):
            if self.q_level == "C":
                min_val_cur.resize_(self.min_val.shape)
                max_val_cur.resize_(self.max_val.shape)
            min_val = min_val_cur
            max_val = max_val_cur
            self.min_val.copy_(min_val)
            self.max_val.copy_(max_val)

    class MovingAverageMinMaxObserver(ObserverBase):
        def __init__(self, bits, q_level, out_channels, momentum=0.9, uint=False):
            super().__init__(bits, q_level, uint)
            self.momentum = momentum
            self.num_flag = 0
            self.out_channels = out_channels
            if self.q_level == "L":
                self.register_buffer("min_val", torch.zeros(1, dtype=torch.float32))
                self.register_buffer("max_val", torch.zeros(1, dtype=torch.float32))
                self.register_buffer("running_min_val", torch.zeros(1, dtype=torch.float32))
                self.register_buffer("running_max_val", torch.zeros(1, dtype=torch.float32))
            elif self.q_level == "C":
                self.register_buffer("min_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32))
                self.register_buffer("max_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32))
                self.register_buffer("running_min_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32))
                self.register_buffer("running_max_val", torch.zeros((out_channels, 1, 1, 1), dtype=torch.float32))
            elif self.q_level == "FC":
                self.register_buffer("min_val", torch.zeros((out_channels, 1), dtype=torch.float32))
                self.register_buffer("max_val", torch.zeros((out_channels, 1), dtype=torch.float32))
                self.register_buffer("running_min_val", torch.zeros((out_channels, 1), dtype=torch.float32))
                self.register_buffer("running_max_val", torch.zeros((out_channels, 1), dtype=torch.float32))

        def update_range(self, min_val_cur, max_val_cur):
            if self.q_level == "C":
                min_val_cur.resize_(self.min_val.shape)
                max_val_cur.resize_(self.max_val.shape)
            if self.num_flag == 0:
                self.num_flag += 1
                running_min_val = min_val_cur
                running_max_val = max_val_cur
            else:
                running_min_val = (1 - self.momentum) * self.running_min_val + self.momentum * min_val_cur
                running_max_val = (1 - self.momentum) * self.running_max_val + self.momentum * max_val_cur
            self.min_val.copy_(min_val_cur)
            self.max_val.copy_(max_val_cur)
            self.running_min_val.copy_(running_min_val)
            self.running_max_val.copy_(running_max_val)


class SymmetricQuantizer(Quantizer):

    def init_qminmax(self):
        if self.activation_weight_flag == 0:  # weight
            self.register_buffer("quant_min_val", tensor((-((1 << (self.bits - 1)) - 1)), dtype=torch.float32))
            self.register_buffer("quant_max_val", tensor(((1 << (self.bits - 1)) - 1), dtype=torch.float32))
        elif self.activation_weight_flag == 1:  # activation
            self.register_buffer("quant_min_val", tensor((-(1 << (self.bits - 1))), dtype=torch.float32))
            self.register_buffer("quant_max_val", tensor(((1 << (self.bits - 1)) - 1), dtype=torch.float32))
        else:
            print("activation_weight_flag error")

    def set_qminmax(self):
        if self.activation_weight_flag == 0:  # weight
            self.quant_min_val.copy_(tensor((-((1 << (self.bits - 1)) - 1)), dtype=torch.float32))
            self.quant_max_val.copy_(tensor(((1 << (self.bits - 1)) - 1), dtype=torch.float32))
        elif self.activation_weight_flag == 1:  # activation
            self.quant_min_val.copy_(tensor((-(1 << (self.bits - 1))), dtype=torch.float32))
            self.quant_max_val.copy_(tensor(((1 << (self.bits - 1)) - 1), dtype=torch.float32))
        else:
            print("activation_weight_flag error")

    def update_qparams(self):
        quant_range = (float(self.quant_max_val - self.quant_min_val) / 2)  # quantized_range
        float_range = torch.max(torch.abs(self.observer.min_val), torch.abs(self.observer.max_val))  # float_range
        scale = float_range / quant_range  # scale
        scale = torch.max(scale, self.eps)  # processing for very small scale
        zero_point = torch.zeros_like(scale)  # zero_point
        self.scale.copy_(scale)
        self.zero_point.copy_(zero_point)


class AsymmetricQuantizer(Quantizer):

    def init_qminmax(self):
        if self.uint:  # activation
            self.register_buffer("quant_min_val", tensor(0, dtype=torch.float32))
            self.register_buffer("quant_max_val", tensor(((1 << self.bits) - 1), dtype=torch.float32))
        else:  # pre-activation
            self.register_buffer("quant_min_val", tensor((-(1 << (self.bits - 1))), dtype=torch.float32))
            self.register_buffer("quant_max_val", tensor(((1 << (self.bits - 1)) - 1), dtype=torch.float32))

    def set_qminmax(self):
        if self.uint:  # activation
            self.quant_min_val.copy_(tensor(0, dtype=torch.float32))
            self.quant_max_val.copy_(tensor(((1 << self.bits) - 1), dtype=torch.float32))
        else:  # pre-activation
            self.quant_min_val.copy_(tensor((-(1 << (self.bits - 1))), dtype=torch.float32))
            self.quant_max_val.copy_(tensor(((1 << (self.bits - 1)) - 1), dtype=torch.float32))

    def update_qparams(self):
        quant_range = float(self.quant_max_val - self.quant_min_val)  # quantized_range
        float_range = self.observer.max_val - self.observer.min_val  # float_range
        scale = float_range / quant_range  # scale
        scale = torch.max(scale, self.eps)  # processing for very small scale
        zero_point = (self.quant_max_val - self.observer.max_val / scale) \
            .round().clamp(self.quant_min_val, self.quant_max_val).to(self.zero_point.dtype)
        self.scale.copy_(scale)
        self.zero_point.copy_(zero_point)


# ********************* 量化卷积（同时量化A/W，并做卷积） *********************
class QuantConv2d(WeightQuantizedOperator, nn.Conv2d):
    def __init__(self, conv_inst: nn.Conv2d, a_bits=8, w_bits=8, **kwargs):
        super().__init__(
            channels=conv_inst.out_channels,
            a_bits=a_bits,
            w_bits=w_bits,
            in_channels=conv_inst.in_channels,
            out_channels=conv_inst.out_channels,
            kernel_size=conv_inst.kernel_size[0],
            stride=conv_inst.stride[0],
            padding=conv_inst.padding,
            dilation=conv_inst.dilation[0],
            groups=conv_inst.groups,
            bias=conv_inst.bias is not None,
            padding_mode=conv_inst.padding_mode,
            **kwargs
        )
        self.weight.data = conv_inst.weight
        self.register_buffer('int_weight', torch.zeros_like(self.weight, dtype=torch.int8))
        self.register_buffer('bias_int32', torch.zeros(conv_inst.out_channels, dtype=torch.int32))
        self.register_buffer('m', torch.ones((1, conv_inst.out_channels, 1, 1), dtype=torch.int16))
        self.register_buffer('n', torch.zeros((1, conv_inst.out_channels, 1, 1), dtype=torch.int8))
        if self.bias is not None:
            self.bias = conv_inst.bias
        self.fp_out = self.output_quantizer.bits == 32

    def forward(self, x: IntQuantTensor):
        assert isinstance(x, IntQuantTensor)
        if self.trace:
            self.trace_int(x)
        if self.training:
            output = self.sim_forward(x)
        else:
            # output = self.sim_forward(x)
            output = self.int_forward(x)
        return output

    def sim_forward(self, quant_input: IntQuantTensor):
        quant_weight = self.weight_quantizer(self.weight)
        output = func.conv2d(
            quant_input.value, quant_weight.value, self.bias,
            self.stride, self.padding, self.dilation, self.groups
        )
        output_sim = self.output_quantizer(output, True).value
        # output_sim = self.output_quantizer(output).value
        return output_sim

    def int_forward(self, quant_input: IntQuantTensor, output_sim=None):
        q_in, s_in, zp_in = quant_input.q, quant_input.scale, quant_input.zero_point
        s_out, zp_out = self.output_quantizer.scale, self.output_quantizer.zero_point

        q_out = self.conv_int8(q_in, zp_in, self.int_weight, self.bias_int32, self.m, self.n, s_in)

        # quant_weight = self.weight_quantizer(self.weight)
        # int_weight = quant_weight.q
        # s_w = self.weight_quantizer.scale
        # bias_int32 = (
        #         ((0 if self.bias is None else self.bias.float()) + zp_out * s_out) / (s_in * s_w.flatten())
        # ).to(torch.int32)
        # m0 = s_in * s_w.transpose(0, 1) / s_out
        # m, n = self.rescale_multiplier(m0)
        # q_out_jit = self.conv_int8(q_in, zp_in, int_weight, bias_int32, m, n)

        output_int = IntQuantTensor(q_out, s_out, zp_out, self.output_quantizer.bits, self.training)

        """                         评估推理性能                          """
        # output_r = func.conv2d(
        #     quant_input.value, quant_weight.value, self.bias,
        #     self.stride, self.padding, self.dilation, self.groups
        # )
        # s_n_r = snr(output_r, output_int.value)
        # if s_n_r < 40:
        #     print('Low SNR! ' + self.__class__.__name__ + '        : %.2f' % s_n_r)

        return output_int.value

    @torch.inference_mode()
    def trace_int(self, quant_input: IntQuantTensor):
        q_in, s_in, zp_in = quant_input.q, quant_input.scale, quant_input.zero_point
        s_out, zp_out = self.output_quantizer.scale, self.output_quantizer.zero_point
        quant_weight = self.weight_quantizer(self.weight)
        int_weight = quant_weight.q
        s_w = self.weight_quantizer.scale
        bias_int32 = (
                ((0 if self.bias is None else self.bias.float()) + zp_out * s_out) / (s_in * s_w.flatten())
        ).to(torch.int32)
        m0 = s_in * s_w.transpose(0, 1) / s_out
        m, n = self.rescale_multiplier(m0)
        self.int_weight.copy_(int_weight)
        self.bias_int32.copy_(bias_int32)
        self.m.copy_(m)
        self.n.copy_(n)

    def conv_int8(self, q_in: torch.uint8, zp_in: torch.uint8,
                  q_w: torch.int8, bias_int32: torch.int32,
                  m: torch.int16, n: torch.int8, s_in) -> torch.int8:
        """
        Args:
            q_in: 卷积输入的量化值
            zp_in: 卷积输入的zero point
            q_w: 卷积权重的量化值
            bias_int32: 卷积的bias
            m: requantize需要的乘数（一定是正数，通常不超过1500）
            n: requantize需要的移位数量（通常位于[-27, -18]区间，实际会进行右移）

        Returns:
            int8卷积得到int32类型tensor，并requantize
        """

        # s_w, zp_w = self.weight_quantizer.scale, self.weight_quantizer.zero_point
        # s_out, zp_out = self.output_quantizer.scale, self.output_quantizer.zero_point
        # x_qtensor = torch._make_per_tensor_quantized_tensor(q_in, s_in.item(), zp_in.item())
        # w_qtensor = torch._make_per_channel_quantized_tensor(
        #     self.int_weight, s_w.double().flatten(), zp_w.long().flatten(), 0
        # )
        # q_out = torch.ao.nn.quantized.functional.conv2d(
        #     x_qtensor, w_qtensor, None,
        #     self.stride, self.padding, self.dilation, self.groups, 'zeros',
        #     s_out.item(), zp_out.item()
        # )
        # return q_out.int_repr()

        # int8卷积（float32模拟）
        q_conv = torch.conv2d(
            q_in.float() - zp_in.float(), q_w.float(), None,
            self.stride, self.padding, self.dilation, self.groups
        ).int()
        q_conv = q_conv + bias_int32.view(1, -1, 1, 1)
        assert not q_conv.isnan().any()
        assert not q_conv.isinf().any()

        # requantize
        q_min, q_max = self.output_quantizer.quant_min_val.to(torch.int8), self.output_quantizer.quant_max_val.to(torch.int8)
        q_conv_mul = q_conv.mul(m)
        q_conv_shifted_rounded = self.rsr(q_conv_mul, -n)  # 算术右移 -n 位，并且round取整（Right Shift & Round）
        q_conv_clamped = q_conv_shifted_rounded.clamp(q_min, q_max).char()
        return q_conv_clamped
        # q_conv_rescaled = (q_conv_mul.float() * (2.0 ** n)).round()
        # if not q_conv_rescaled.eq(q_conv_shifted_rounded).all().item():
        #     print('')
        # print('Low SNR! ' + self.__class__.__name__ + '        : %.2f' % snr(q_conv_rescaled, q_conv_shifted_rounded))
        # if q_conv_shifted_rounded.max().lt(q_max) or q_conv_shifted_rounded.min().gt(q_min):
        #     qq_max, qq_min = q_conv_shifted_rounded.max().item(), q_conv_shifted_rounded.min().item()
        #     c_max, c_min = q_max.item(), q_min.item()
        #     print('%3d --> %3d\t%3d --> %3d' % (qq_max, c_max, qq_min, c_min))
        # sim_q_min = (
        #         self.output_quantizer.observer.running_min_val / self.output_quantizer.scale +
        #         self.output_quantizer.zero_point
        # ).item()
        # sim_q_max = (
        #         self.output_quantizer.observer.running_max_val / self.output_quantizer.scale +
        #         self.output_quantizer.zero_point
        # ).item()
        # int_q_min, int_q_max = q_conv_shifted_rounded.min().item(), q_conv_shifted_rounded.max().item()
        # if (int_q_min > sim_q_min) or (int_q_max < sim_q_max):
        #     print('')
        # return q_conv_clamped

    @property
    def quant_weight(self):
        return self.weight_quantizer(self.weight).q

    @property
    def bias_value(self):
        return 0 if self.bias is None else self.bias.view(1, -1, 1, 1)


class QuantConv2dAndBN(QuantConv2d):
    def __init__(self, conv_inst: nn.Conv2d, bn_inst: nn.BatchNorm2d, a_bits=8, w_bits=8):
        super(QuantConv2dAndBN, self).__init__(
            conv_inst,
            a_bits=a_bits if a_bits>4 else a_bits+1,
            # a_bits=8,
            # a_bits=a_bits,
            w_bits=w_bits
        )
        self.num_flag = 0
        self.eps = bn_inst.eps
        self.momentum = bn_inst.momentum
        self.gamma = bn_inst.weight
        self.beta = bn_inst.bias
        self.register_buffer("running_mean", bn_inst.running_mean)
        self.register_buffer("running_var", bn_inst.running_var)

    @staticmethod
    def reshape_to_activation(x):
        return x.reshape(1, -1, 1, 1)

    @staticmethod
    def reshape_to_weight(x):
        return x.reshape(-1, 1, 1, 1)

    @staticmethod
    def reshape_to_bias(x):
        return x.reshape(-1)

    @property
    def std(self):
        return (self.running_var + self.eps).sqrt()

    def sim_forward(self, quant_input: IntQuantTensor) -> IntQuantTensor:
        quant_weight = self.weight_quantizer(self.weight)
        tensor_conv = func.conv2d(
            quant_input.value, quant_weight.value, self.bias,
            self.stride, self.padding, self.dilation, self.groups
        )
        tensor_bn = func.batch_norm(
            tensor_conv, self.running_mean, self.running_var, self.gamma, self.beta,
            self.training, self.momentum, self.eps
        )
        output_sim = self.output_quantizer(tensor_bn, True)
        return output_sim

    def int_forward(self, quant_input: IntQuantTensor, output_sim=None) -> IntQuantTensor:
        q_in, s_in, zp_in = quant_input.q, quant_input.scale, quant_input.zero_point
        s_out, zp_out = self.output_quantizer.scale, self.output_quantizer.zero_point

        q_out = self.conv_int8(q_in, zp_in, self.int_weight, self.bias_int32, self.m, self.n, s_in)

        # quant_weight = self.weight_quantizer(self.weight)
        # int_weight = quant_weight.q
        # bias_int32 = (
        #         (self.gamma * (self.bias_value - self.running_mean) + self.std * (self.beta + zp_out * s_out)).double() /
        #         (s_in * self.weight_quantizer.scale.flatten() * self.gamma)
        # ).to(torch.int32)
        # m0 = (s_in * self.weight_quantizer.scale.transpose(0, 1)) / s_out * (self.gamma / self.std).view(1, -1, 1, 1)
        # m, n = self.rescale_multiplier(m0)
        # q_out_jit = self.conv_int8(q_in, zp_in, int_weight, bias_int32, m, n)

        output_int = IntQuantTensor(q_out, s_out, zp_out, self.output_quantizer.bits, self.training)

        """                         评估推理性能                          """
        # q_min, q_max = self.output_quantizer.quant_min_val.to(torch.int8), self.output_quantizer.quant_max_val.to(torch.int8)
        # tensor_conv = func.conv2d(
        #     quant_input.value, quant_weight.value, self.bias, self.stride, self.padding, self.dilation, self.groups
        # )
        # tensor_bn = func.batch_norm(
        #     tensor_conv, training=self.training, momentum=self.momentum, eps=self.eps,
        #     running_mean=self.running_mean, running_var=self.running_var, weight=self.gamma, bias=self.beta
        # )
        # q_sim_f = tensor_bn / self.output_quantizer.scale.clone() + self.output_quantizer.zero_point.clone()
        # q_sim = q_sim_f.round().clamp(q_min, q_max).char()
        # # diff_view = torch.stack((q_sim[q_sim.ne(q_out)], q_out[q_sim.ne(q_out)], (q_sim-q_out)[q_sim.ne(q_out)]), dim=-1).cpu()
        # s_n_r = snr(q_sim, q_out)
        # if s_n_r < 40:
        #     print('Low SNR! ' + self.__class__.__name__ + '        : %.2f' % s_n_r)
        return output_int

    @torch.inference_mode()
    def trace_int(self, quant_input: IntQuantTensor):
        q_in, s_in, zp_in = quant_input.q, quant_input.scale, quant_input.zero_point
        s_out, zp_out = self.output_quantizer.scale, self.output_quantizer.zero_point
        quant_weight = self.weight_quantizer(self.weight)
        int_weight = quant_weight.q
        bias_int32 = (
                (self.gamma * (self.bias_value - self.running_mean) + self.std * (self.beta + zp_out * s_out)).double() /
                (s_in * self.weight_quantizer.scale.flatten() * self.gamma)
        ).to(torch.int32)
        m0 = (s_in * self.weight_quantizer.scale.transpose(0, 1)) / s_out * (self.gamma / self.std).view(1, -1, 1, 1)
        m, n = self.rescale_multiplier(m0)
        self.int_weight.copy_(int_weight)
        self.bias_int32.copy_(bias_int32)
        self.m.copy_(m)
        self.n.copy_(n)


class QuantBNFuseConv2d(QuantConv2d):
    def __init__(self, conv_inst: nn.Conv2d, bn_inst: nn.BatchNorm2d, a_bits=8, w_bits=8):
        super(QuantBNFuseConv2d, self).__init__(conv_inst, a_bits=a_bits, w_bits=w_bits)
        self.num_flag = 0
        self.eps = bn_inst.eps
        self.momentum = bn_inst.momentum
        self.gamma = bn_inst.weight
        self.beta = bn_inst.bias
        self.register_buffer("running_mean", bn_inst.running_mean)
        self.register_buffer("running_var", bn_inst.running_var)

    @staticmethod
    def reshape_to_activation(x):
        return x.reshape(1, -1, 1, 1)

    @staticmethod
    def reshape_to_weight(x):
        return x.reshape(-1, 1, 1, 1)

    @staticmethod
    def reshape_to_bias(x):
        return x.reshape(-1)

    @property
    def bias_tobe_fused(self):
        return 0 if self.bias is None else self.bias

    @property
    def std(self):
        return (self.running_var + self.eps).sqrt()

    # def sim_forward(self, quant_input: IntQuantTensor) -> IntQuantTensor:
    #     quant_weight = self.weight_quantizer(self.weight)
    #     tensor_conv = func.conv2d(
    #         quant_input.value, quant_weight.value, self.bias,
    #         self.stride, self.padding, self.dilation, self.groups
    #     )
    #     tensor_bn = func.batch_norm(
    #         tensor_conv, self.running_mean, self.running_var, self.gamma, self.beta,
    #         self.training, self.momentum, self.eps
    #     )
    #     output_sim = self.output_quantizer(tensor_bn)
    #     return output_sim

    def sim_forward(self, quant_input: IntQuantTensor) -> IntQuantTensor:
        # 先做普通卷积得到A，以取得并更新BN参数（batch和running）
        batch_var, batch_mean = torch.var_mean(
            func.conv2d(
                quant_input.value, self.weight, self.bias,
                self.stride, self.padding, self.dilation, self.groups
            ), dim=(0, 2, 3)
        )
        if self.training:
            self.update_running(batch_mean, batch_var)

        # bn融合
        batch_std = (batch_var + self.eps).sqrt()
        bias_fused = (self.beta + (self.bias_tobe_fused - batch_mean) * (self.gamma / batch_std)).flatten()  # b融batch
        weight_fused = self.weight * self.reshape_to_weight(self.gamma.double() / batch_std)  # w融batch
        assert not batch_std.isnan().any()
        assert not self.gamma.isnan().any()
        assert not weight_fused.isnan().any()
        assert not batch_std.isinf().any()
        assert not self.gamma.isinf().any()
        assert not weight_fused.isinf().any()
        quant_fused_weight = self.weight_quantizer(weight_fused)  # 量化bn融合后的W

        output = func.conv2d(
            quant_input.value, quant_fused_weight.value, bias_fused,
            self.stride, self.padding, self.dilation, self.groups,
        )
        return self.output_quantizer(output)

    def int_forward(self, quant_input: IntQuantTensor, output_sim=None) -> IntQuantTensor:
        q_in, s_in, zp_in = quant_input.q, quant_input.scale, quant_input.zero_point

        s_out, zp_out = self.output_quantizer.scale, self.output_quantizer.zero_point
        weight_fused = self.weight * self.reshape_to_weight(self.gamma / self.std)  # weight融moving average
        quant_weight = self.weight_quantizer(weight_fused)  # 量化bn融合后的W
        bias_int32 = (
                (self.gamma * (self.bias_tobe_fused - self.running_mean) + self.std * (self.beta + zp_out * s_out)).double() /
                (s_in * self.weight_quantizer.scale.flatten() * self.std)
        ).to(torch.int32)  # bias融moving average
        m0 = s_in * self.weight_quantizer.scale.transpose(0, 1) / s_out

        m, n = self.rescale_multiplier(m0)
        q_out = self.conv_int8(q_in, zp_in, quant_weight.q, bias_int32, m, n, s_in)
        output_int = IntQuantTensor(q_out, s_out, zp_out, self.output_quantizer.bits, self.training)

        # if output_sim is not None:
        #     """                         评估推理性能                          """
        #     s_n_r = snr(output_sim.q, output_int.q)
        #     if s_n_r < 40:
        #         print('Low SNR! ' + self.__class__.__name__ + '        : %.2f' % s_n_r)
        return output_int

    def update_running(self, batch_mean, batch_var):
        with torch.no_grad():
            running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
            running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var
            self.running_mean.copy_(running_mean)
            self.running_var.copy_(running_var)


class QuantSiLU(nn.SiLU, QuantizedOperator):
    def __init__(self, silu_inst: nn.SiLU, a_bits=4, use_lut=False):
        nn.SiLU.__init__(self, silu_inst.inplace)
        QuantizedOperator.__init__(self, a_bits=a_bits, uint=True)
        self.use_lut = use_lut
        self.register_buffer('lut_ready', torch.BoolTensor([False]))
        self.s_in, self.z_in = None, None
        self.n_levels = 2 ** a_bits
        # self.lut = nn.Parameter(torch.zeros(self.n_levels, self.n_levels).view(1, 1, self.n_levels, self.n_levels))
        # self.register_buffer('q_lut', torch.zeros_like(self.lut, dtype=torch.uint8))


    def forward(self, x: IntQuantTensor) -> IntQuantTensor:
        assert isinstance(x, IntQuantTensor)
        if not self.use_lut or not self.lut_ready:
            output = self.silu_forward(x)  # LUT SiLU的calibrate阶段 / 内置silu函数计算模式
        elif self.training:
            output = self.sim_forward(x)  # LUT SiLU的训练阶段
        else:
            output = self.int_forward(x)  # LUT SiLU的推理阶段
            # output = self.sim_forward(x)  # LUT SiLU的训练阶段
        return output

    @staticmethod
    def _get_neighbor(x):
        """
        拓扑策略：通道邻域交互 (Cyclic Shift)
        假设 layout 是 NHWC (batch, height, width, channel) - 移动端常见
        如果是 NCHW，修改 dims=1
        """
        # 将通道向左滚动一位：Channel i 的邻居是 Channel i+1
        return torch.roll(x, shifts=-1, dims=1)

    def _normalize_coords(self, x: torch.Tensor) -> torch.Tensor:
        """
        将原始浮点输入 x 归一化到 [-1, 1] 的网格坐标。
        F.grid_sample 需要这个范围。

        [-1] 对应 索引 0
        [+1] 对应 索引 15
        """
        x_min, x_max = -self.n_levels // 2, self.n_levels // 2 - 1

        coords = (x - x_min) / (x_max - x_min) * 2 - 1

        return coords

    def bake_lut(self):
        """
        将实数域浮点型的LUT值固定为它们各自的整数
        """
        with torch.inference_mode():
            q_grids = self.output_quantizer(self.lut).q.char()
        self.q_lut.copy_(q_grids)

    def sim_forward(self, x: IntQuantTensor) -> IntQuantTensor:
        """
        使用pre-activation和其neighbor值（邻近通道）的prequant值（缩放到整数范围，但还没有round和clamp前的值）
        根据LUT进行双线性插值
        """
        y_coords = self._normalize_coords(x.prequant if self.training else x.q)
        x_coords = self._get_neighbor(y_coords)
        y_coords = self._normalize_coords(x.q)

        grid = torch.stack([x_coords, y_coords], dim=-1).reshape(1, 1, -1, 2)

        value_out = func.grid_sample(
            self.lut, grid,
            mode='bilinear',
            padding_mode='border', # 'border'会clamp到边缘
            align_corners=True # 确保[-1, 1] 对应 [0, 15]
        ).reshape(*x.q.shape)

        quantized_output = self.output_quantizer(value_out, keep_prequant=True)
        if self.use_lut:
            self.bake_lut() # 由于output_quantizer中的scale和zero point被更新，因此同步更新q_lut的值

        return quantized_output

    def int_forward(self, x_in: IntQuantTensor) -> IntQuantTensor:
        """
        推理阶段：Integer Inference
        输入: IntQuantTensor (包含 int data)
        """
        s_out, z_out, bits = self.output_quantizer.scale, self.output_quantizer.zero_point, self.output_quantizer.bits
        u_int = x_in.q + self.n_levels // 2 # 或者是 x_in.q_indices，必须是整数类型
        u_idx = u_int.long()

        # 2. 拓扑获取副输入 v
        v_idx = self._get_neighbor(u_idx)

        # 3. 硬查找 (Hard Lookup)
        # 使用 PyTorch 的高级索引 (Advanced Indexing)
        # LUT: [16, 16] -> y:
        y_hard = self.q_lut[0, 0, u_idx, v_idx]

        # 4. 返回整数结果
        quantized_output = IntQuantTensor(y_hard, s_out, z_out, bits, False, uint=True)

        return quantized_output

    def silu_forward(self, x: IntQuantTensor) -> IntQuantTensor:
        """
        传统方法计算量化silu激活值
        """
        self.s_in, self.z_in = x.scale, x.zero_point
        output = func.silu(x.value, True)
        quantized_output = self.output_quantizer(output, keep_prequant=True)
        return quantized_output

    def init_lut(self):
        """
        当self.s_in, self.z_in准备好后的合适时机，初始化lut
        """
        s_in, z_in = self.s_in, self.z_in
        device = s_in.device
        true_tensor = torch.BoolTensor([True]).to(device)
        inp = torch.linspace(- self.n_levels / 2, self.n_levels / 2 - 1, self.n_levels, device=device)
        value_inp = s_in*(inp-z_in).repeat(self.n_levels, 1).transpose(1, 0).reshape(1, 1, self.n_levels, -1)
        self.lut.data = func.silu(value_inp)
        self.lut_ready.copy_(true_tensor)


class QuantMaxPool2d(nn.MaxPool2d, QuantizedOperator):
    def __init__(self, mpool_inst: nn.MaxPool2d, a_bits=8):
        nn.MaxPool2d.__init__(
            self,
            mpool_inst.kernel_size,
            mpool_inst.stride,
            mpool_inst.padding,
            mpool_inst.dilation,
            mpool_inst.return_indices,
            mpool_inst.ceil_mode
        )
        QuantizedOperator.__init__(self, a_bits=a_bits, uint=True)

    def forward(self, x: IntQuantTensor) -> IntQuantTensor:
        if self.output_quantizer.bits != x.bits:
            self.output_quantizer.set_bw(x.bits.item())
        q_in, s_in, z_in = x.q, x.scale, x.zero_point
        q_dtype = s_in.dtype
        uint = x.dtype == torch.uint8
        q_out = func.max_pool2d(
            input=q_in.to(q_dtype),
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            ceil_mode=self.ceil_mode,
            return_indices=False
        )
        output = IntQuantTensor(q_out, s_in, z_in, self.output_quantizer.bits, self.training, uint=uint)
        return output


class QuantUpsample(nn.Upsample, QuantizedOperator):
    def __init__(self, upsample_inst: nn.Upsample, a_bits=8):
        nn.Upsample.__init__(self, upsample_inst.size, upsample_inst.scale_factor, upsample_inst.mode)
        QuantizedOperator.__init__(self, a_bits=a_bits, uint=True)

    def forward(self, x: IntQuantTensor) -> IntQuantTensor:
        if self.output_quantizer.bits != x.bits:
            self.output_quantizer.set_bw(x.bits.item())
        q_in, s_in, z_in = x.q, x.scale, x.zero_point
        q_dtype = s_in.dtype
        uint = x.dtype == torch.uint8
        q_out = func.interpolate(q_in.to(q_dtype), self.size, self.scale_factor, self.mode)
        output = IntQuantTensor(q_out, s_in, z_in, self.output_quantizer.bits, self.training, uint=uint)
        return output


class QuantAdd(QuantizedOperator):
    def __init__(self, a_bits=8, num_in=2, uint=True):
        # QuantizedOperator.__init__(self, a_bits=a_bits, uint=uint)
        super().__init__(a_bits=a_bits, uint=uint)
        self.register_buffer('m', torch.ones(num_in, dtype=torch.int16))
        self.register_buffer('n_in', torch.zeros(num_in, dtype=torch.int8))
        self.register_buffer('n_out', torch.zeros(1, dtype=torch.int8))

    def forward(self, x: List[IntQuantTensor]) -> IntQuantTensor:
        # output = sum([x[i].value for i in range(len(x))])
        # output = self.output_quantizer(output)
        # return output
        if self.output_quantizer.bits != max([xi.bits.item() for xi in x]):
            self.output_quantizer.set_bw(max([xi.bits.item() for xi in x]))
        if self.training:
            output = sum([x[i].value for i in range(len(x))])
            output = self.output_quantizer(output)
            return output
        else:
            if self.trace:
                self.trace_int(x)
            out_dtype, uint = x[0].dtype, x[0].dtype == torch.uint8
            q_min, q_max = self.output_quantizer.quant_min_val.to(out_dtype), self.output_quantizer.quant_max_val.to(out_dtype)
            s_out, z_out = self.output_quantizer.scale, self.output_quantizer.zero_point
            # m = torch.cat([self.rescale_multiplier(xi.scale / s_out)[0] for xi in x])
            # n = torch.cat([self.rescale_multiplier(xi.scale / s_out)[1] for xi in x])
            # n = n - n.min()
            # q_out = self.rsr(torch.stack([
            #     torch.bitwise_left_shift((x[i].q.int() - x[i].zero_point.int()).mul(self.m[i]).int(), self.n_in[i]) for i in range(len(x))
            # ]).sum(dim=0), -self.n_out) + z_out.int()
            q_out = self.rsr(torch.stack([
                (x[i].q.int() - x[i].zero_point.int()).mul(self.m[i]).int() << self.n_in[i] for i in range(len(x))
            ]).sum(dim=0), -self.n_out) + z_out.int()
            q_out = q_out.clamp(q_min, q_max).to(out_dtype)

            # output_r = sum([x[i].value for i in range(len(x))])
            # q_sim_f = output_r / self.output_quantizer.scale.clone() + self.output_quantizer.zero_point.clone()
            #
            # grid_f = q_sim_f.flatten().cpu().numpy()
            # grid_q = q_out.flatten().cpu().numpy()
            # data = {'tensor_f': grid_f, 'tensor_q': grid_q}
            # plt.figure(figsize=(12, 12))
            # df = pd.DataFrame(data)
            # df.plot.hist(bins=200, density=True, histtype='barstacked')
            # plt.savefig('hists.png')
            # plt.close()

            # q_sim = q_sim_f.round().clamp(q_min, q_max).to(out_dtype)
            # s_n_r = snr(q_sim, q_out)
            # if s_n_r < 40:
            #     print('Low SNR! ' + self.__class__.__name__ + '        : %.2f' % s_n_r)

            output = IntQuantTensor(q_out, s_out, z_out, self.output_quantizer.bits, self.training, uint=uint)
            return output

    def trace_int(self, x: List[IntQuantTensor]):
        s_out, z_out = self.output_quantizer.scale, self.output_quantizer.zero_point
        m = torch.cat([self.rescale_multiplier(xi.scale / s_out)[0] for xi in x])
        n = torch.cat([self.rescale_multiplier(xi.scale / s_out)[1] for xi in x])
        n_out = n.min()
        n_in = n - n_out
        self.m.copy_(m)
        self.n_in.copy_(n_in)
        self.n_out.copy_(n_out)


class QuantConcat(QuantizedOperator):
    def __init__(self, dim=1, a_bits=8, num_in=2, uint=True):
        # QuantizedOperator.__init__(self, a_bits=a_bits, uint=uint)
        super().__init__(a_bits=a_bits, uint=uint)
        self.dim = dim
        self.register_buffer('m', torch.ones(num_in, dtype=torch.int16))
        self.register_buffer('n_in', torch.zeros(num_in, dtype=torch.int8))
        self.register_buffer('n_out', torch.zeros(1, dtype=torch.int8))

    def forward(self, x: List[IntQuantTensor]) -> IntQuantTensor:
        # output = torch.cat([xi.value for xi in x], dim=self.dim)
        # output = self.output_quantizer(output)
        # return output
        if self.output_quantizer.bits != max([xi.bits.item() for xi in x]):
            self.output_quantizer.set_bw(max([xi.bits.item() for xi in x]))
        if self.training:
            output = torch.cat([xi.value for xi in x], dim=self.dim)
            output = self.output_quantizer(output)
            return output
        else:
            if self.trace:
                self.trace_int(x)
            out_dtype, uint = x[0].dtype, x[0].dtype == torch.uint8
            q_min, q_max = self.output_quantizer.quant_min_val.to(out_dtype), self.output_quantizer.quant_max_val.to(out_dtype)
            s_out, z_out = self.output_quantizer.scale, self.output_quantizer.zero_point

            assert not self.m.isnan().any()
            assert not self.n_in.isnan().any()
            assert not self.n_out.isnan().any()
            assert not z_out.isnan().any()
            assert not self.m.isinf().any()
            assert not self.n_in.isinf().any()
            assert not self.n_out.isinf().any()
            assert not z_out.isinf().any()
            # m = torch.cat([self.rescale_multiplier(xi.scale / s_out)[0] for xi in x])
            # n = torch.cat([self.rescale_multiplier(xi.scale / s_out)[1] for xi in x])
            # n_out = n.min()
            # n_in = n - n.min()
            # q_out = self.rsr(torch.cat([
            #     torch.bitwise_left_shift((x[i].q.int() - x[i].zero_point.int()).mul(self.m[i]).int(), self.n_in[i]) for i in range(len(x))
            # ], dim=self.dim), -self.n_out) + z_out.int()
            q_out = self.rsr(torch.cat([
                (x[i].q.int() - x[i].zero_point.int()).mul(self.m[i]).int() << self.n_in[i] for i in range(len(x))
            ], dim=self.dim), -self.n_out) + z_out.int()
            q_out = q_out.clamp(q_min, q_max).to(out_dtype)

            # output_r = torch.cat([xi.value for xi in x], dim=self.dim)
            # q_sim_f = output_r / self.output_quantizer.scale.clone() + self.output_quantizer.zero_point.clone()
            #
            # grid_f = q_sim_f.flatten().cpu().numpy()
            # grid_q = q_out.flatten().cpu().numpy()
            # data = {'tensor_f': grid_f, 'tensor_q': grid_q}
            # plt.figure(figsize=(12, 12))
            # df = pd.DataFrame(data)
            # df.plot.hist(bins=200, density=True, histtype='barstacked')
            # plt.savefig('hists.png')
            # plt.close()

            # q_sim = q_sim_f.round().clamp(q_min, q_max).to(out_dtype)
            # s_n_r = snr(q_sim, q_out)
            # if s_n_r < 40:
            #     print('Low SNR! ' + self.__class__.__name__ + '        : %.2f' % s_n_r)

            output = IntQuantTensor(q_out, s_out, z_out, self.output_quantizer.bits, self.training, uint=uint)
            return output

    def trace_int(self, x: List[IntQuantTensor]):
        s_out, z_out = self.output_quantizer.scale, self.output_quantizer.zero_point
        m = torch.cat([self.rescale_multiplier(xi.scale / s_out)[0] for xi in x])
        n = torch.cat([self.rescale_multiplier(xi.scale / s_out)[1] for xi in x])
        n_out = n.min()
        n_in = n - n_out
        self.m.copy_(m)
        self.n_in.copy_(n_in)
        self.n_out.copy_(n_out)


class QuantPreprocess(QuantizedOperator):
    def __init__(self, a_bits=8):
        # QuantizedOperator.__init__(self, a_bits=a_bits)
        super().__init__(a_bits=a_bits)
        self.f, self.i = -1, 0
        self.register_buffer('scale_in', tensor(1/255))
        self.register_buffer('zp_in', tensor(0, dtype=torch.uint8))
        self.register_buffer('bits', tensor(a_bits, dtype=torch.int8))

    def forward(self, x: Tensor) -> IntQuantTensor:
        assert isinstance(x, Tensor)
        return IntQuantTensor(
            x, self.scale_in, self.zp_in,
            8, self.training, uint=True
        )


def snr(clean_map, noised_map):
    noise_power = torch.mean(func.mse_loss(clean_map.float(), noised_map.float(), reduction='none'))
    if noise_power == 0:
        return inf
    signal_power = torch.mean(func.mse_loss(clean_map.float(), torch.zeros_like(clean_map), reduction='none'))
    s_n_r = 10 * torch.log10(signal_power / noise_power)
    return s_n_r.item()
