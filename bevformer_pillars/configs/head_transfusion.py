# Copyright (c) OpenMMLab. All rights reserved.
from mmdet.models.losses import FocalLoss, GaussianFocalLoss, L1Loss
from mmdet.models.task_modules.assigners import FocalLossCost
from mmengine.config import read_base
from projects.bevformer_pillars.models.heads.detection_head import (
    AlignedTransFusionBBoxCoder,
    AlignedTransFusionHead,
)
from projects.BEVFusion.bevfusion.transformer import TransformerDecoderLayer
from projects.BEVFusion.bevfusion.utils import (
    BBoxBEVL1Cost,
    IoU3DCost,
)
from torch.nn import LayerNorm, ReLU

from mmdet3d.structures.ops import BboxOverlaps3D

with read_base():
    from ._base_.bevformer_pillars import *  # noqa: F401,F403

transfusion_head = dict(
    type=AlignedTransFusionHead,
    num_proposals=200,
    auxiliary=True,
    in_channels=512,
    hidden_channel=128,
    num_classes=len(class_names),
    nms_kernel_size=3,
    num_decoder_layers=1,
    decoder_layer=dict(
        type=TransformerDecoderLayer,
        self_attn_cfg=dict(embed_dims=128, num_heads=8, dropout=0.1),
        cross_attn_cfg=dict(embed_dims=128, num_heads=8, dropout=0.1),
        ffn_cfg=dict(
            embed_dims=128,
            feedforward_channels=256,
            num_fcs=2,
            ffn_drop=0.1,
            act_cfg=dict(type=ReLU, inplace=True),
        ),
        norm_cfg=dict(type=LayerNorm),
        pos_encoding_cfg=dict(input_channel=2, num_pos_feats=128),
    ),
    common_heads=dict(center=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)),
    train_cfg=dict(
        dataset="nuScenes",
        point_cloud_range=point_cloud_range,
        # TransFusion allocates its target as [grid[1], grid[0]] and
        # draws at row=x, col=y. Its actual target shape must be (nx, ny).
        grid_size=[bev_shape[1], bev_shape[0], 1],
        voxel_size=bbox_voxel_size,
        out_size_factor=out_size_factor,
        gaussian_overlap=0.1,
        min_radius=2,
        pos_weight=-1,
        code_weights=[1.0] * 8 + [0.2, 0.2],
        assigner=dict(
            # TransFusionHead selects its loss path by the class name.
            type="HungarianAssigner3D",
            iou_calculator=dict(type=BboxOverlaps3D, coordinate="lidar"),
            cls_cost=dict(type=FocalLossCost, gamma=2.0, alpha=0.25, weight=0.15),
            reg_cost=dict(type=BBoxBEVL1Cost, weight=0.25),
            iou_cost=dict(type=IoU3DCost, weight=0.25),
        ),
    ),
    test_cfg=dict(
        dataset="nuScenes",
        grid_size=[*bev_shape, 1],
        out_size_factor=out_size_factor,
        voxel_size=bbox_voxel_size[:2],
        pc_range=point_cloud_range[:2],
        nms_type=None,
    ),
    bbox_coder=dict(
        type=AlignedTransFusionBBoxCoder,
        pc_range=point_cloud_range[:2],
        post_center_range=point_cloud_range,
        out_size_factor=out_size_factor,
        voxel_size=bbox_voxel_size[:2],
        score_threshold=0.0,
        code_size=10,
    ),
    loss_cls=dict(
        type=FocalLoss,
        use_sigmoid=True,
        gamma=2.0,
        alpha=0.25,
        reduction="mean",
        loss_weight=1.0,
    ),
    loss_heatmap=dict(type=GaussianFocalLoss, reduction="mean", loss_weight=1.0),
    loss_bbox=dict(type=L1Loss, reduction="mean", loss_weight=0.25),
)

model = dict(model, bbox_head=transfusion_head)  # noqa: F405
work_dir = "./work_dirs/bevformer_pillars_r50_nuscenes_detection"
