# Copyright (c) OpenMMLab. All rights reserved.
# LIDAR_TOP keyframe ego axes: +x forward, +y left, +z up.
# The physical ROI and the padded grids used by the model and data pipelines.
point_cloud_range = [-30.0, -30.0, -1.0, 80.0, 30.0, 5.4]
bev_resolution = 0.6  # metres per camera, fusion and detection cell
pillar_size = [0.30, 0.30]  # metres per input LiDAR pillar

# The second scale needs an even number of BEV cells along X and Y.
bev_shape = [184, 100]  # X, Y
bev_grid_range = [-30.0, -30.0, -1.0, 80.4, 30.0, 5.4]
grid_size = [368, 200, 1]  # LiDAR pillars in X, Y, Z order
pillar_grid_range = bev_grid_range
voxel_size = [0.30, 0.30, 6.4]
bbox_voxel_size = [0.6, 0.6, 6.4]

# Check source declarations and recompute after explicit input overrides.
validate_bev_grid = True
resolved_bev_grid_inputs = (tuple(point_cloud_range), bev_resolution, tuple(pillar_size))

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
