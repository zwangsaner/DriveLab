# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base

with read_base():
    from ._base_.bevformer_pillars import model, pretrained, pretrained_checkpoints
    from ._base_.nuscenes_data import (
        data_prefix,
        occ_evaluator,
        occ_target,
        test_dataloader,
        test_evaluator,
        test_pipeline,
        to_key_ego,
        train_dataloader,
        train_pipeline,
        val_dataloader,
        val_evaluator,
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
        cameras,
        grid_size,
        pillar_grid_range,
        pillar_size,
        point_cloud_range,
        resolved_bev_grid_inputs,
        validate_bev_grid,
        voxel_size,
    )
    from .head_flashocc import flashocc_head
    from .head_maptrv2 import maptr_head
    from .head_transfusion import transfusion_head

model = dict(model, bbox_head=transfusion_head, map_head=maptr_head, occ_head=None)
enable_occ = None
work_dir = "./work_dirs/bevformerv2_pillars_dla34_nuscenes"
