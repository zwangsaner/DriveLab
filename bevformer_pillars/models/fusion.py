# Adapted from the MMDetection3D v1.4.0 BEVFusion project. See bevformer_pillars/NOTICE.
# modify from https://github.com/mit-han-lab/bevfusion
from collections.abc import Sequence

import torch
from mmengine.registry import MODELS
from torch import Tensor, nn


@MODELS.register_module()
class ConvFuser(nn.Sequential):
    """Project concatenated camera and LiDAR BEV features."""

    def __init__(self, in_channels: Sequence[int], out_channels: int) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        super().__init__(
            nn.Conv2d(sum(in_channels), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, inputs: Sequence[Tensor]) -> Tensor:
        return super().forward(torch.cat(inputs, dim=1))
