from torch import nn

from models.common import Conv, Bottleneck, C3, SPPF
from models.modules.quant_ops import QuantConcat, QuantAdd, QuantConv2d, QuantConv2dAndBN, QuantBNFuseConv2d, QuantSiLU, \
    QuantMaxPool2d

__all__ = (
    "QuantSPPF",
    "QuantC3",
    "QuantConv",
    "QuantBottleneck",
    "QuantDetect"
)

from models.yolo import Detect


class QuantConv(Conv):

    conv: nn.Conv2d
    act: nn.SiLU

    def __init__(self, conv_inst: Conv, a_bits=8, w_bits=8, bn_fuse=False, use_lut=False):
        super().__init__(conv_inst.conv.in_channels, conv_inst.conv.out_channels)
        assert isinstance(conv_inst.conv, nn.Conv2d) and isinstance(conv_inst.bn, nn.BatchNorm2d) and isinstance(conv_inst.act, nn.SiLU)
        if bn_fuse:
            self.conv = QuantBNFuseConv2d(conv_inst.conv, conv_inst.bn, a_bits=a_bits, w_bits=w_bits)
        else:
            self.conv = QuantConv2dAndBN(conv_inst.conv, conv_inst.bn, a_bits=a_bits, w_bits=w_bits)
        self.bn = nn.Identity()
        assert isinstance(self.act, nn.SiLU)
        self.act = QuantSiLU(conv_inst.act, a_bits=a_bits, use_lut=use_lut)

    def set_bw(self, w_bits, a_bits):
        self.conv.weight_quantizer.set_bw(w_bits)
        self.conv.output_quantizer.set_bw(a_bits+1)
        self.act.output_quantizer.set_bw(a_bits)


class QuantBottleneck(Bottleneck):
    def __init__(self, bottleneck_inst: Bottleneck, a_bits=8, w_bits=8, bn_fuse=False, use_lut=False):
        super().__init__(1, 1)
        assert isinstance(bottleneck_inst.cv1, Conv) and isinstance(bottleneck_inst.cv2, Conv)
        self.cv1 = QuantConv(bottleneck_inst.cv1, a_bits, w_bits, bn_fuse=bn_fuse, use_lut=use_lut)
        self.cv2 = QuantConv(bottleneck_inst.cv2, a_bits, w_bits, bn_fuse=bn_fuse, use_lut=use_lut)
        self.add = bottleneck_inst.add
        self.adder = QuantAdd(a_bits=a_bits)

    def forward(self, x):
        x_conv = self.cv2(self.cv1(x))
        if self.add:
            x_add = self.adder([x, x_conv])
            return x_add
        else:
            return x_conv


class QuantC3(C3):
    def __init__(self, c3_inst: C3, a_bits=8, w_bits=8, bn_fuse=False, use_lut=False):
        super().__init__(1, 1)
        assert isinstance(c3_inst.cv1, Conv) and isinstance(c3_inst.cv2, Conv) and isinstance(c3_inst.cv3, Conv)
        self.cv1 = QuantConv(c3_inst.cv1, a_bits, w_bits, bn_fuse=bn_fuse, use_lut=use_lut)
        self.cv2 = QuantConv(c3_inst.cv2, a_bits, w_bits, bn_fuse=bn_fuse, use_lut=use_lut)
        self.cv3 = QuantConv(c3_inst.cv3, a_bits, w_bits, bn_fuse=bn_fuse, use_lut=use_lut)
        self.m = nn.Sequential(*[
            QuantBottleneck(m, a_bits, w_bits, bn_fuse=bn_fuse, use_lut=use_lut) for m in c3_inst.m.children()
        ])
        self.concat = QuantConcat(dim=1, a_bits=a_bits)

    def forward(self, x):
        t1 = self.m(self.cv1(x))
        t2 = self.cv2(x)
        t3 = self.concat([t1, t2])
        t4 = self.cv3(t3)
        return t4


class QuantSPPF(SPPF):
    def __init__(self, sppf_inst, a_bits=8, w_bits=8, bn_fuse=False, use_lut=False):
        super().__init__(1, 1)
        self.cv1 = QuantConv(sppf_inst.cv1, a_bits, w_bits, bn_fuse=bn_fuse, use_lut=use_lut)
        self.cv2 = QuantConv(sppf_inst.cv2, a_bits, w_bits, bn_fuse=bn_fuse, use_lut=use_lut)
        self.m = nn.ModuleList([QuantMaxPool2d(sppf_inst.m, a_bits=a_bits) for _ in range(3)])
        self.concat = QuantConcat(dim=1, a_bits=a_bits, num_in=4)

    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(self.concat(y))


class QuantDetect(Detect):
    def __init__(self, detect_inst: Detect, a_bits=8, w_bits=8):
        super().__init__(
            nc=detect_inst.nc,
            anchors=detect_inst.anchors.view(detect_inst.nl, -1).tolist(),
            ch=(1, 1),
            inplace=detect_inst.inplace
        )
        self.stride = detect_inst.stride
        self.m = nn.ModuleList(
            QuantConv2d(cv, a_bits, w_bits) for cv in detect_inst.m
        )
