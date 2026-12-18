from typing import NamedTuple

import torch
import torch.nn as nn

# OPTINAL larger than the PyTorch default (1e-5), keeps BN stable when a channel is almost always zero after ReLU
BN_EPS = 1e-3


class Stage(NamedTuple):
    blocks: int   # number of blocks
    width: int    # output channels
    expand: int   # expansion ratio
    kernel: int   # depthwise kernel size
    stride: int   # stride of the first block
    se: bool      # squeeze-and-excitation


class Tier(NamedTuple):
    stem: int         # stem channels
    stages: list      # stage 1-5
    head_conv: int    # 1x1 conv before pooling
    head_hidden: int  # linear layer after pooling


def block_string(s):
    # timms weird  block notation (?), should fix(?)
    text = f"ir_r{s.blocks}_k{s.kernel}_s{s.stride}_e{s.expand}_c{s.width}"
    if s.se:
        text += "_se0.25"
    return text


def arch_def(t):
    stages = [[f"ds_r1_k3_s1_e1_c{t.stem}"]]   # stage 0
    for s in t.stages:
        stages.append([block_string(s)])
    stages.append([f"cn_r1_k1_s1_c{t.head_conv}"])  # head conv
    return stages


def fold_bn(weight, bn):
    # BN in eval mode is a per-channel scale and shift, so it can go into the conv weight and bias
    # same as _fuse_bn_tensor in timm's RepVggBlock: https://github.com/huggingface/pytorch-image-models/blob/v1.0.29/timm/models/byobnet.py#L817-L848
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return weight * scale.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * scale


# Based on MobileOneBlock in timm: https://github.com/huggingface/pytorch-image-models/blob/v1.0.29/timm/models/byobnet.py#L849-L1054
# Paper code: https://github.com/apple/ml-mobileone/blob/main/mobileone.py
# training: BN(dw kxk) + BN(dw 1x1) + x, inference: one dw kxk conv
class RepDW(nn.Module):
    def __init__(self, channels, k):
        super().__init__()
        self.k = k
        self.conv_k = nn.Conv2d(channels, channels, k, 1, k // 2, groups=channels, bias=False)
        self.bn_k = nn.BatchNorm2d(channels, eps=BN_EPS)
        self.conv_1 = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        self.bn_1 = nn.BatchNorm2d(channels, eps=BN_EPS)
        self.fused = None

    def forward(self, x):
        if self.fused is not None:
            return self.fused(x)
        return self.bn_k(self.conv_k(x)) + self.bn_1(self.conv_1(x)) + x

    @torch.no_grad()
    def reparameterize(self):
        if self.fused is not None:
            return
        w, b = fold_bn(self.conv_k.weight, self.bn_k)
        w1, b1 = fold_bn(self.conv_1.weight, self.bn_1)
        c = self.k // 2
        w[:, :, c, c] += w1[:, :, 0, 0] + 1.0   # 1x1 branch and identity go in the kernel centre!!!! (apparently)
        n = w.shape[0]
        self.fused = nn.Conv2d(n, n, self.k, 1, c, groups=n, bias=True)
        self.fused.weight.copy_(w)
        self.fused.bias.copy_(b + b1)
        del self.conv_k, self.bn_k, self.conv_1, self.bn_1


# Based on RepVggBlock in timm: https://github.com/huggingface/pytorch-image-models/blob/v1.0.29/timm/models/byobnet.py#L667-L848
# Paper code: https://github.com/DingXiaoH/RepVGG/blob/main/repvgg.py
# training: BN(conv kxk) + BN(conv 1x1) + BN(x), inference: one kxk conv
class RepConv(nn.Module):
    def __init__(self, cin, cout, k, stride):
        super().__init__()
        self.k, self.stride = k, stride
        self.conv_k = nn.Conv2d(cin, cout, k, stride, k // 2, bias=False)
        self.bn_k = nn.BatchNorm2d(cout, eps=BN_EPS)
        self.conv_1 = nn.Conv2d(cin, cout, 1, stride, 0, bias=False)
        self.bn_1 = nn.BatchNorm2d(cout, eps=BN_EPS)
        # identity branch only if the shape stays the same
        self.bn_id = nn.BatchNorm2d(cout, eps=BN_EPS) if cin == cout and stride == 1 else None
        self.fused = None

    def forward(self, x):
        if self.fused is not None:
            return self.fused(x)
        out = self.bn_k(self.conv_k(x)) + self.bn_1(self.conv_1(x))
        if self.bn_id is not None:
            out = out + self.bn_id(x)
        return out

    @torch.no_grad()
    def reparameterize(self):
        if self.fused is not None:
            return
        c = self.k // 2
        w, b = fold_bn(self.conv_k.weight, self.bn_k)
        w1, b1 = fold_bn(self.conv_1.weight, self.bn_1)
        w[:, :, c, c] += w1[:, :, 0, 0]
        b = b + b1
        if self.bn_id is not None:
            n = w.shape[0]
            eye = torch.zeros(n, n, 1, 1, device=w.device, dtype=w.dtype)
            eye[torch.arange(n), torch.arange(n), 0, 0] = 1.0   # identity as a 1x1 conv
            wi, bi = fold_bn(eye, self.bn_id)
            w[:, :, c, c] += wi[:, :, 0, 0]
            b = b + bi
        self.fused = nn.Conv2d(w.shape[1], w.shape[0], self.k, self.stride, c, bias=True).to(w.device, w.dtype)
        self.fused.weight.copy_(w)
        self.fused.bias.copy_(b)
        del self.conv_k, self.bn_k, self.conv_1, self.bn_1, self.bn_id


# Based on BlurPool2d (filter size 3) in timm: https://github.com/huggingface/pytorch-image-models/blob/v1.0.29/timm/layers/blur_pool.py#L20-L88
# Paper code: https://github.com/adobe/antialiased-cnns/blob/master/antialiased_cnns/blurpool.py
# fixed [1,2,1] x [1,2,1] / 16 blur with stride 2, zero padding instead of reflect
class Blur(nn.Module):
    def __init__(self, channels):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0])
        kernel = (k[:, None] * k[None, :]) / 16
        self.register_buffer("weight", kernel.expand(channels, 1, 3, 3).contiguous())
        self.channels = channels

    def forward(self, x):
        return nn.functional.conv2d(x, self.weight.to(x.dtype), stride=2, padding=1, groups=self.channels)
