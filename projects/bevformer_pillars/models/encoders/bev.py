# Copyright (c) OpenMMLab. All rights reserved.
from torch import Tensor, nn


class BEVResidualBlock(nn.Module):
    """Mix neighboring BEV cells without changing the grid or channel count."""

    def __init__(self, channels: int, hidden_channels: int) -> None:
        super().__init__()
        if hidden_channels < 1:
            raise ValueError("hidden_channels must be positive.")
        self.context = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=False),
        )
        # Preserve the input when loading weights from a model without this block.
        nn.init.zeros_(self.context[-1].weight)

    def forward(self, bev: Tensor) -> Tensor:
        return bev + self.context(bev)
