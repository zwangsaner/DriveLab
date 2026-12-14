# Copyright (c) OpenMMLab. All rights reserved.
from mmdet.models.losses import FocalLoss, GaussianFocalLoss, L1Loss
from mmdet.models.task_modules.assigners import FocalLossCost
from mmengine.config import read_base
from torch.nn import LayerNorm, ReLU

from mmdet3d.structures.ops import BboxOverlaps3D
from projects.bevformer_pillars.models.heads.detection_head import (
    AlignedTransFusionBBoxCoder,
    AlignedTransFusionHead,
)
from projects.bevformer_pillars.models.heads.transfusion_boxes import BBoxBEVL1Cost, HungarianAssigner3D, IoU3DCost
from projects.bevformer_pillars.models.heads.transfusion_decoder import TransformerDecoderLayer

with read_base():
    from ._base_.bevformer_pillars import model, pretrained_checkpoints
    from ._base_.nuscenes_data import (
        bbox_evaluator,
        detection_transforms,
        pack_detection_inputs,
        test_dataloader,
        test_pipeline,
        train_dataloader,
        val_dataloader,
    )
    from ._base_.runtime import (
        default_hooks,
        default_scope,
        env_cfg,
        load_from,
        log_level,
        log_processor,
        optim_wrapper,
        param_scheduler,
        resume,
        runner_type,
        test_cfg,
        train_cfg,
        val_cfg,
        visualizer,
    )
    from .bev_grid import (
        bbox_voxel_size,
        bev_grid_range,
        bev_resolution,
        bev_shape,
        class_names,
        grid_size,
        out_size_factor,
        pillar_grid_range,
        pillar_size,
        point_cloud_range,
        resolved_bev_grid_inputs,
        validate_bev_grid,
        voxel_size,
    )

transfusion_head = dict(
    type=AlignedTransFusionHead,
    num_proposals=200,
    auxiliary=True,
    in_channels=model["fusion_layer"]["out_channels"],
    hidden_channel=128,
    num_classes=len(class_names),
    nms_kernel_size=3,
    num_decoder_layers=1,
    decoder_layer=dict(
        _scope_="mmengine",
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
            _scope_="mmengine",
            type=HungarianAssigner3D,
            iou_calculator=dict(_scope_="mmdet3d", type=BboxOverlaps3D, coordinate="lidar"),
            cls_cost=dict(_scope_="mmdet", type=FocalLossCost, gamma=2.0, alpha=0.25, weight=0.15),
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
        _scope_="mmdet",
        type=FocalLoss,
        use_sigmoid=True,
        gamma=2.0,
        alpha=0.25,
        reduction="mean",
        loss_weight=1.0,
    ),
    loss_heatmap=dict(_scope_="mmdet", type=GaussianFocalLoss, reduction="mean", loss_weight=1.0),
    loss_bbox=dict(_scope_="mmdet", type=L1Loss, reduction="mean", loss_weight=0.25),
)

model = dict(model, bbox_head=transfusion_head)
train_pipeline = [*detection_transforms, pack_detection_inputs]
train_dataloader = dict(
    train_dataloader,
    dataset=dict(
        train_dataloader["dataset"],
        dataset=dict(train_dataloader["dataset"]["dataset"], filter_empty_gt=True, pipeline=train_pipeline),
    ),
)
val_evaluator = [bbox_evaluator]
test_evaluator = val_evaluator

work_dir = "./work_dirs/bevformerv2_pillars_r50_nuscenes_detection"
