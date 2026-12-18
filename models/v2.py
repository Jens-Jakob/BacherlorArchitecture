from functools import partial

import torch.nn as nn
from timm.layers import BatchNormAct2d
from timm.models._efficientnet_blocks import InvertedResidual, SqueezeExcite
from timm.models._efficientnet_builder import decode_arch_def, round_channels
from timm.models.mobilenetv3 import MobileNetV3

from .layers import BN_EPS, RepDW, Stage, Tier, arch_def


class V2(MobileNetV3):
    def __init__(self, tier: Tier, num_classes: int = 1000, in_chans: int = 3):
        super().__init__(
            block_args=decode_arch_def(arch_def(tier)),
            num_classes=num_classes,
            in_chans=in_chans,
            stem_size=tier.stem,
            fix_stem=True,                       # keep the stem width as given
            num_features=tier.head_hidden,       # linear layer after pooling
            act_layer=nn.ReLU,
            norm_layer=partial(BatchNormAct2d, eps=BN_EPS),
            se_layer=partial(SqueezeExcite, gate_layer="hard_sigmoid", force_act_layer=nn.ReLU,
                             rd_round_fn=round_channels),
            round_chs_fn=partial(round_channels, divisor=16),
        )
        # swap every stride-1 depthwise conv in the MBConv blocks for a RepDW
        for block in self.modules():
            if isinstance(block, InvertedResidual) and block.conv_dw.stride == (1, 1):
                dw = block.conv_dw
                block.conv_dw = RepDW(dw.in_channels, dw.kernel_size[0])

    def reparameterize(self):
         # comment came from source code I think (?)
        """Fold the training branches into single convs. Call once after training, before ONNX export."""
        self.eval()
        for m in self.modules():
            if isinstance(m, RepDW):
                m.reparameterize()
        return self

# Small <= 3 ms, Medium <= 10 ms, Large <= 21 ms.
TIERS = {
    "small": Tier(stem=16, head_conv=512, head_hidden=1024, stages=[
        Stage(1,  16,  3, 3, 2, False),   # /4
        Stage(2,  32,  3, 5, 2, False),   # /8
        Stage(2,  64,  3, 3, 2, False),   # /16
        Stage(1,  80,  4, 3, 1, True),    # /16
        Stage(2,  96,  3, 5, 1, True),    # /16
    ]),
    "medium": Tier(stem=16, head_conv=1024, head_hidden=1280, stages=[
        Stage(2,  32,  3, 3, 2, False),   # /4
        Stage(3,  48,  3, 5, 2, False),   # /8
        Stage(5,  80,  3, 3, 2, False),   # /16
        Stage(3,  96,  4, 3, 1, True),    # /16
        Stage(3, 160,  4, 5, 1, True),    # /16
    ]),
    "large": Tier(stem=16, head_conv=1280, head_hidden=1280, stages=[
        Stage(2,  32,  4, 3, 2, False),   # /4
        Stage(3,  64,  4, 5, 2, False),   # /8
        Stage(6,  96,  4, 3, 2, False),   # /16
        Stage(4, 144,  4, 3, 1, True),    # /16
        Stage(4, 160,  6, 5, 1, True),    # /16
    ]),
}


def build_v2(size: str = "medium", num_classes: int = 1000) -> V2:
    return V2(TIERS[size], num_classes=num_classes)
