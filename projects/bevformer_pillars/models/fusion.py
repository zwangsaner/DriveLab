# Adapted from the MMDetection3D v1.4.0 BEVFusion project. See projects/bevformer_pillars/NOTICE.
# modify from https://github.com/mit-han-lab/bevfusion
from collections.abc import Sequence

import torch
from mmengine.registry import MODELS
from torch import Tensor, nn

from .encoders.bev import BEVResidualBlock


class SqueezeExcitation(nn.Module):
    """Gate fused channels using their spatial averages."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gate = nn.Conv2d(channels, channels, 1)

    def forward(self, features: Tensor) -> Tensor:
        pooled = features.mean(dim=(-2, -1), keepdim=True)
        return features * self.gate(pooled).sigmoid()


@MODELS.register_module()
class ConvFuser(nn.Sequential):
    """Fuse both modalities, then optionally refine the shared BEV before the heads."""

    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int,
        with_se: bool = False,
        residual_channels: int | None = None,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        super().__init__(
            nn.Conv2d(sum(in_channels), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )
        if with_se:
            self.append(SqueezeExcitation(out_channels))
        if residual_channels is not None:
            self.add_module("residual", BEVResidualBlock(out_channels, residual_channels))

    def forward(self, inputs: Sequence[Tensor]) -> Tensor:
        return super().forward(torch.cat(inputs, dim=1))
