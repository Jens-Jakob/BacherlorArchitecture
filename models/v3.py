from functools import partial

import torch.nn as nn
from timm.layers import BatchNormAct2d
from timm.models._efficientnet_blocks import DepthwiseSeparableConv, InvertedResidual, SqueezeExcite
from timm.models._efficientnet_builder import decode_arch_def, round_channels
from timm.models.mobilenetv3 import MobileNetV3

from .layers import BN_EPS, Blur, RepConv, RepDW, Tier, arch_def
from .v2 import TIERS as V2_TIERS


class V3(MobileNetV3):
    # timm's MobileNetV3 class with the v2 layout plus the two v3 changes
    def __init__(self, tier: Tier, num_classes: int = 1000, in_chans: int = 3):
        super().__init__(
            block_args=decode_arch_def(arch_def(tier)),
            num_classes=num_classes,
            in_chans=in_chans,
            stem_size=tier.stem,
            fix_stem=True,
            num_features=tier.head_hidden,
            act_layer=nn.ReLU,
            norm_layer=partial(BatchNormAct2d, eps=BN_EPS),
            se_layer=partial(SqueezeExcite, gate_layer="hard_sigmoid", force_act_layer=nn.ReLU,
                             rd_round_fn=round_channels),
            round_chs_fn=partial(round_channels, divisor=16),
        )

        # Change 1: RepDW on every stride-1 depthwise conv (same as v2). This runs before the blur step below, so
        # the three depthwise convs that become stride 1 there stay plain convs.
        for block in self.modules():
            if isinstance(block, InvertedResidual) and block.conv_dw.stride == (1, 1):
                dw = block.conv_dw
                block.conv_dw = RepDW(dw.in_channels, dw.kernel_size[0])

        # Change 2: RepConv on the stem conv and on every 1x1 conv in the blocks
        stem = self.conv_stem
        self.conv_stem = RepConv(stem.in_channels, stem.out_channels, stem.kernel_size[0], stem.stride[0])
        for block in self.modules():
            if isinstance(block, InvertedResidual):
                names = ["conv_pw", "conv_pwl"]      # expansion and projection
            elif isinstance(block, DepthwiseSeparableConv):
                names = ["conv_pw"]                  # projection
            else:
                continue
            for name in names:
                conv = getattr(block, name)
                setattr(block, name, RepConv(conv.in_channels, conv.out_channels, 1, 1))

        # Change 3: stride-2 blur first, then the same conv at stride 1 standard stuff
        stem = self.conv_stem
        stem.stride = 1
        stem.conv_k.stride = (1, 1)
        stem.conv_1.stride = (1, 1)
        self.conv_stem = nn.Sequential(Blur(stem.conv_k.in_channels), stem)
        for stage in list(self.blocks)[1:4]:         # stages 1, 2 and 3
            dw = stage[0].conv_dw                    # depthwise conv of the first block
            dw.stride = (1, 1)
            stage[0].conv_dw = nn.Sequential(Blur(dw.in_channels), dw)

    def reparameterize(self):
        # comment came from source code I think (?)
        """Fold all training branches into single convs. Call once after training, before ONNX export."""
        self.eval()
        for m in self.modules():
            if isinstance(m, (RepDW, RepConv)):
                m.reparameterize()
        return self


# Same rows as v2, only smaller head conv.
HEAD_CONV = {"small": 128, "medium": 512, "large": 768}
TIERS = {size: V2_TIERS[size]._replace(head_conv=HEAD_CONV[size]) for size in V2_TIERS}


def build_v3(size: str = "medium", num_classes: int = 1000) -> V3:
    """size is 'small', 'medium' or 'large'."""
    return V3(TIERS[size], num_classes=num_classes)
