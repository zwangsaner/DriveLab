# Copyright (c) OpenMMLab. All rights reserved.
"""Prepare config dictionaries for the runner."""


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
    if "z_range" in head or "z_range" in target:
        target["z_range"] = head.get("z_range")
    return target
