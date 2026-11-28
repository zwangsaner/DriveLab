# Copyright (c) OpenMMLab. All rights reserved.
from math import ceil

# LIDAR_TOP keyframe ego axes: +x forward, +y left, +z up.
point_cloud_range = [-30.0, -30.0, -1.0, 80.0, 30.0, 5.4]
bev_resolution = 0.6  # metres per camera, fusion and detection cell
pillar_size = [0.30, 0.30]  # metres per input LiDAR pillar
voxel_size = [*pillar_size, point_cloud_range[5] - point_cloud_range[2]]
# Both variants use the same grid. The two-scale SECOND needs even dimensions
# so its stride-2 stage upsamples back to exactly this shape.
bev_shape = [
    2 * ceil((point_cloud_range[i + 3] - point_cloud_range[i]) / (2 * bev_resolution))
    for i in range(2)
]
bev_grid_range = (
    point_cloud_range[:3]
    + [round(point_cloud_range[i] + bev_shape[i] * bev_resolution, 6) for i in range(2)]
    + point_cloud_range[5:]
)
# Cover the full BEV canvas with input pillars, including its last partial
# row. Rounding prevents a floating-point residual adding a spurious pillar.
grid_size = [
    ceil(round(n * bev_resolution / size, 9)) for n, size in zip(bev_shape, pillar_size)
] + [1]
pillar_grid_range = (
    point_cloud_range[:3]
    + [round(point_cloud_range[i] + grid_size[i] * pillar_size[i], 6) for i in range(2)]
    + point_cloud_range[5:]
)
# TransFusion receives the already resampled BEV. Its coordinates are in
# fused cells, independent of the pillar-to-BEV ratio.
out_size_factor = 1
bbox_voxel_size = [bev_resolution, bev_resolution, voxel_size[2]]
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
