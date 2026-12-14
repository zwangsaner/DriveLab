"""LIDAR_TOP keyframe ego axes are X forward, Y left and Z up. Ranges are in metres."""

point_cloud_range = [-30.0, -30.0, -1.0, 80.0, 30.0, 5.4]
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

# Each tuple lists original PanoBench-nuScenes semantic IDs for one output class.
occ_class_groups = (
    ("free", (0,)),
    ("motor_vehicle", (4, 3, 5, 9, 10)),
    ("pedestrian", (7,)),
    ("two_wheeler", (2, 6)),
    ("traffic_obstacle", (1, 8)),
    ("drivable_surface", (11,)),
    ("sidewalk", (13,)),
    ("other_ground", (12, 14)),
    ("static_obstacle", (15, 16)),
)


occ_geometry = dict(
    roi_xy=(-10.2, -10.2, 30.0, 10.2),
    output_resolution=0.2,
    z_range=(-2.0, 4.4),
    num_z=32,
)
