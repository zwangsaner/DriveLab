# Copyright (c) OpenMMLab. All rights reserved.
# Fused BEV uses (nx, ny); PointPillarsScatter and map masks use (ny, nx).
from mmcv.cnn.bricks.wrappers import ConvTranspose2d
from mmdet.models.backbones import ResNet
from mmengine.config import read_base
from mmengine.model import PretrainedInit
from torch.nn import BatchNorm2d, Conv2d

from mmdet3d.models.backbones import SECOND
from mmdet3d.models.data_preprocessors import Det3DDataPreprocessor
from mmdet3d.models.middle_encoders import PointPillarsScatter
from mmdet3d.models.necks import SECONDFPN
from mmdet3d.models.voxel_encoders import HardVFE
from projects.bevformer_pillars.models.detector import BEVFormerPillarFusion
from projects.bevformer_pillars.models.encoders.image_fpn import GeneralizedLSSFPN
from projects.bevformer_pillars.models.encoders.pillar import PointToPillars
from projects.bevformer_pillars.models.encoders.view_transform import (
    SingleFrameBEVFormer,
)
from projects.bevformer_pillars.models.fusion import ConvFuser
from projects.bevformer_pillars.models.heads.perspective_head import Perspective3DHead

with read_base():
    from ..bev_grid import (
        bev_grid_range,
        bev_shape,
        cameras,
        class_names,
        grid_size,
        pillar_grid_range,
        pillar_size,
        point_cloud_range,
        voxel_size,
    )

pretrained_checkpoints = dict(
    camera=dict(
        imagenet="torchvision://resnet50",
        bevformer_tiny="https://github.com/zhiqi-li/storage/releases/download/v1.0/bevformer_tiny_epoch_24.pth",
    ),
    # Official nuScenes CenterPoint-Pillar (0.2 m, Circle NMS).
    lidar=(
        "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/"
        "centerpoint/centerpoint_02pillar_second_secfpn_circlenms_4x8_"
        "cyclic_20e_nus/centerpoint_02pillar_second_secfpn_circlenms_"
        "4x8_cyclic_20e_nus_20220811_031844-191a3822.pth"
    ),
)

camera_embed_dims = 256
bev_channels = 256

model = dict(
    type=BEVFormerPillarFusion,
    data_preprocessor=dict(
        _scope_="mmdet3d",
        type=Det3DDataPreprocessor,
        voxel=False,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=False,
        pad_size_divisor=1,
    ),
    pillar_layer=dict(
        type=PointToPillars,
        pillar_size=pillar_size,
        point_cloud_range=pillar_grid_range,
        valid_range=point_cloud_range,
        max_points_per_pillar=32,
        max_pillars=(60000, 80000),
    ),
    img_backbone=dict(
        _scope_="mmdet",
        type=ResNet,
        depth=50,
        out_indices=(1, 2, 3),  # C3, C4, C5 at strides 8, 16, 32
        frozen_stages=-1,
        norm_eval=False,
        init_cfg=dict(type=PretrainedInit, checkpoint=pretrained_checkpoints["camera"]["imagenet"]),
    ),
    img_neck=dict(
        _scope_="mmengine",
        type=GeneralizedLSSFPN,
        in_channels=[512, 1024, 2048],
        out_channels=camera_embed_dims,
        num_outs=2,
        upsample_cfg=dict(mode="bilinear", align_corners=False),
    ),
    view_transform=dict(
        type=SingleFrameBEVFormer,
        point_cloud_range=bev_grid_range,
        bev_shape=bev_shape,
        num_cameras=len(cameras),
        embed_dims=camera_embed_dims,
        num_heights=4,
        num_layers=2,
        num_heads=8,
        num_points=8,  # Total per head across the selected image feature levels.
        num_image_levels=1,
        ffn_channels=512,
        dropout=0.1,
    ),
    perspective_head=dict(
        type=Perspective3DHead,
        in_channels=camera_embed_dims,
        num_classes=len(class_names),
        num_proposals=50,
    ),
    pts_voxel_encoder=dict(
        _scope_="mmdet3d",
        type=HardVFE,
        in_channels=5,
        feat_channels=(64, 64),
        voxel_size=voxel_size,
        point_cloud_range=pillar_grid_range,
        with_cluster_center=True,
        with_voxel_center=True,
    ),
    pts_middle_encoder=dict(
        _scope_="mmdet3d",
        type=PointPillarsScatter,
        in_channels=64,
        output_shape=grid_size[1::-1],
    ),
    # The grid-aligned pillar projection supplies the first convolution of stage one.
    lidar_backbone=dict(
        _scope_="mmdet3d",
        type=SECOND,
        in_channels=64,
        out_channels=[64, 128, 256],
        layer_nums=[2, 5, 5],
        layer_strides=[1, 2, 2],
        norm_cfg=dict(type=BatchNorm2d, eps=0.001, momentum=0.01),
        conv_cfg=dict(type=Conv2d, bias=False),
    ),
    lidar_neck=dict(
        _scope_="mmdet3d",
        type=SECONDFPN,
        in_channels=[64, 128, 256],
        out_channels=[128, 128, 128],
        upsample_strides=[1, 2, 4],
        use_conv_for_no_stride=True,
        norm_cfg=dict(type=BatchNorm2d, eps=0.001, momentum=0.01),
        upsample_cfg=dict(type=ConvTranspose2d, bias=False),
    ),
    fusion_layer=dict(
        _scope_="mmengine",
        type=ConvFuser,
        in_channels=[camera_embed_dims, 384],
        out_channels=bev_channels,
        with_se=True,
        residual_channels=64,
    ),
)
