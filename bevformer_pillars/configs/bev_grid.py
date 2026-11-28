# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.config import read_base

with read_base():
    from ..geometry.grid import derive_bev_grid

# LIDAR_TOP keyframe ego axes: +x forward, +y left, +z up.
point_cloud_range = [-30.0, -30.0, -1.0, 80.0, 30.0, 5.4]
bev_resolution = 0.6  # metres per camera, fusion and detection cell
pillar_size = [0.30, 0.30]  # metres per input LiDAR pillar

# Keep the grid available to callers that directly build from Config.fromfile.
resolved_bev_grid_inputs = (tuple(point_cloud_range), bev_resolution, tuple(pillar_size))
_grid = derive_bev_grid(*resolved_bev_grid_inputs)
bev_shape = _grid["bev_shape"]
bev_grid_range = _grid["bev_grid_range"]
grid_size = _grid["grid_size"]
pillar_grid_range = _grid["pillar_grid_range"]
voxel_size = _grid["voxel_size"]
bbox_voxel_size = _grid["bbox_voxel_size"]
del _grid, derive_bev_grid

# TransFusion receives the resampled BEV in fused cells.
out_size_factor = 1
cameras = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
)
class_names = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)
map_classes = ("divider", "ped_crossing", "boundary")
map_num_points = 20
