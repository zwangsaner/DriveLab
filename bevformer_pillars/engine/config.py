# Copyright (c) OpenMMLab. All rights reserved.
"""Compose config dictionaries during loading and runner setup."""


def with_pretrained_checkpoints(model, camera, lidar):
    model = model.copy()
    backbone = model["img_backbone"].copy()
    backbone["init_cfg"] = None
    model["img_backbone"] = backbone
    for name, checkpoint in (("camera_pretrained", camera), ("lidar_pretrained", lidar)):
        branch = model.get(name)
        options = branch.copy() if isinstance(branch, dict) else {}
        options["checkpoint"] = checkpoint
        model[name] = options
    return model


def with_cbgs_dataset(loader, **updates):
    cbgs = loader["dataset"]
    dataset = dict(cbgs["dataset"], **updates)
    return dict(loader, dataset=dict(cbgs, dataset=dataset))


def task_heads_with_channels(model, channels):
    return {
        name: dict(model[name], in_channels=channels)
        for name in ("bbox_head", "map_head", "occ_head")
        if model.get(name) is not None
    }


def occ_target_from_head(target, head, view_transform):
    # ConfigDict.copy() preserves lazy component types for config dumps.
    target = target.copy()
    target.update(
        num_z=head.get("num_z", 16),
        roi_xy=head.get("roi_xy"),
        output_resolution=head.get("output_resolution"),
        bev_shape=view_transform["bev_shape"],
        bev_grid_range=view_transform["point_cloud_range"],
    )
    return target
