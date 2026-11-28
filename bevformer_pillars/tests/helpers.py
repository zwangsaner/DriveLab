# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy
from pathlib import Path

import numpy as np

from mmdet3d.registry import MODELS
from mmdet3d.structures import LiDARInstance3DBoxes

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
BASE_CONFIG = CONFIG_DIR / "bevformer_pillars_r50_nuscenes.py"
OCC_CONFIG = CONFIG_DIR / "bevformer_pillars_r50_nuscenes_flashocc.py"
SINGLE_SCALE_CONFIG = CONFIG_DIR / "bevformer_pillars_r50_nuscenes_single_scale.py"

ROI = [-30.0, -30.0, -5.0, 30.0, 80.0, 3.0]
BEV_RANGE = [-30.0, -30.0, -5.0, 30.0, 80.4, 3.0]


def build_small_model(cfg, nx, ny, backbone_init=None, pillar_stride=None):
    model = deepcopy(cfg.model)
    resolution = cfg.bev_resolution
    bounds = [0.0, 0.0, -5.0, nx * resolution, ny * resolution, 3.0]
    pillar_size = (
        cfg.pillar_size if pillar_stride is None else [resolution / pillar_stride] * 2
    )
    grid = [int(np.ceil(round(bounds[i + 3] / pillar_size[i], 10))) for i in range(2)]
    pillar_bounds = [
        *bounds[:3],
        grid[0] * pillar_size[0],
        grid[1] * pillar_size[1],
        bounds[5],
    ]
    voxel_size = [*pillar_size, bounds[5] - bounds[2]]
    model.img_backbone.init_cfg = backbone_init
    model.pillar_layer.update(
        pillar_size=pillar_size,
        point_cloud_range=pillar_bounds,
        valid_range=bounds,
        max_pillars=(256, 256),
    )
    model.pts_voxel_encoder.update(
        point_cloud_range=pillar_bounds, voxel_size=voxel_size
    )
    model.pts_middle_encoder.output_shape = grid[::-1]
    model.view_transform.update(
        point_cloud_range=bounds,
        bev_shape=(nx, ny),
        num_cameras=2,
        num_layers=1,
        dropout=0.0,
    )
    if model.get("bbox_head") is not None:
        model.bbox_head.num_proposals = 8
        model.bbox_head.train_cfg.update(
            point_cloud_range=bounds, grid_size=[ny, nx, 1]
        )
        model.bbox_head.test_cfg.update(grid_size=[nx, ny, 1], pc_range=bounds[:2])
        model.bbox_head.bbox_coder.update(pc_range=bounds[:2], post_center_range=bounds)
    if model.get("map_head") is not None:
        model.map_head.update(
            point_cloud_range=bounds,
            bev_grid_range=bounds,
            num_points=4,
            num_one2one=4,
            num_one2many=8,
            embed_dims=32,
            num_heads=4,
            num_layers=2,
            max_per_img=4,
            dropout=0.0,
        )
    return MODELS.build(model)


def image_meta(projections, height, width):
    n = len(projections)
    return dict(
        lidar2img=np.stack(projections),
        lidar_aug_matrix=np.eye(4),
        img_aug_matrix=np.tile(np.eye(4), (n, 1, 1)),
        view_shapes=np.tile([height, width], (n, 1)),
        box_type_3d=LiDARInstance3DBoxes,
    )
