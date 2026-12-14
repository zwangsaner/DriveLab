# Adapted from the MMDetection3D v1.4.0 BEVFusion project. See projects/bevformer_pillars/NOTICE.
# modify from https://github.com/mit-han-lab/bevfusion
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from mmengine.registry import MODELS


@MODELS.register_module()
class GeneralizedLSSFPN(BaseModule):

    def __init__(
            self,
            in_channels,
            out_channels,
            num_outs,
            start_level=0,
            end_level=-1,
            no_norm_on_lateral=False,
            conv_cfg=None,
            norm_cfg=dict(type='BN2d'),
            act_cfg=dict(type='ReLU'),
            upsample_cfg=dict(mode='bilinear', align_corners=True),
    ) -> None:
        super().__init__()
        assert isinstance(in_channels, list)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.no_norm_on_lateral = no_norm_on_lateral
        self.fp16_enabled = False
        self.upsample_cfg = upsample_cfg.copy()

        self.backbone_end_level = self.num_ins - 1 if end_level == -1 else end_level
        if not 0 <= start_level < self.backbone_end_level < self.num_ins:
            raise ValueError("The FPN needs at least two consecutive backbone levels within in_channels.")
        if end_level != -1 and num_outs != end_level - start_level:
            raise ValueError("num_outs must match the number of selected top-down fusion stages.")
        self.start_level = start_level
        self.end_level = end_level

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for i in range(self.start_level, self.backbone_end_level):
            l_conv = ConvModule(
                in_channels[i] +
                (in_channels[i + 1] if i == self.backbone_end_level -
                 1 else out_channels),
                out_channels,
                1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg if not self.no_norm_on_lateral else None,
                act_cfg=act_cfg,
                inplace=False,
            )
            fpn_conv = ConvModule(
                out_channels,
                out_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False,
            )

            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

    def _merge_lateral(self, fine, coarse, lateral):
        size = fine.shape[-2:]
        conv = lateral.conv
        if type(conv) is not nn.Conv2d:
            coarse = F.interpolate(coarse, size=size, **self.upsample_cfg)
            return lateral(torch.cat([fine, coarse], dim=1))

        # Split the existing pointwise weights so the coarse projection runs
        # on its native grid. Apply normalization and activation to the sum.
        fine_weight, coarse_weight = conv.weight.split(
            (fine.size(1), coarse.size(1)), dim=1
        )
        fine = F.conv2d(fine, fine_weight, conv.bias)
        coarse = F.conv2d(coarse, coarse_weight)
        merged = fine + F.interpolate(coarse, size=size, **self.upsample_cfg)
        if lateral.with_norm:
            merged = lateral.norm(merged)
        if lateral.with_activation:
            merged = lateral.activate(merged)
        return merged

    def forward(self, inputs):
        """Forward function."""
        assert len(inputs) == len(self.in_channels)

        # build laterals
        laterals = list(inputs[self.start_level:self.backbone_end_level + 1])

        # build top-down path
        used_backbone_levels = len(laterals) - 1
        for i in range(used_backbone_levels - 1, -1, -1):
            merged = self._merge_lateral(
                laterals[i], laterals[i + 1], self.lateral_convs[i]
            )
            laterals[i] = self.fpn_convs[i](merged)

        # build outputs
        outs = [laterals[i] for i in range(used_backbone_levels)]
        return tuple(outs)
