"""nuScenes camera streams, vector labels and aligned PanoBench supervision."""

from os import getenv

from mmengine.config import read_base
from mmengine.dataset import DefaultSampler

from mmdet3d.datasets.transforms import LoadAnnotations3D, LoadPointsFromFile
from projects.sparse_camera.datasets.map_data import LoadNuScenesMapVectors, PackMapDetInputs
from projects.sparse_camera.datasets.nuscenes import SceneSequentialSampler, TemporalNuScenesDataset
from projects.sparse_camera.datasets.occ_data import LoadPanoBenchNuScenes
from projects.sparse_camera.datasets.transforms import LoadCroppedMultiViewImages, ToKeyEgo
from projects.sparse_camera.evaluation.detection_metric import EgoNuScenesMetric
from projects.sparse_camera.evaluation.map_metric import VectorMapMetric
from projects.sparse_camera.evaluation.occ_metric import Occ3DMetric

with read_base():
    from ..task_ranges import cameras, class_names, map_num_points, occ_class_groups, occ_geometry, point_cloud_range

data_root = getenv("NUSCENES_ROOT", "data/nuscenes")
nuscenes_version = getenv("NUSCENES_VERSION", "v1.0-trainval")
image_size = (256, 704)
data_prefix = dict(
    pts="samples/LIDAR_TOP",
    # MMDetection3D resolves sweep metadata even when depth uses only the keyframe.
    sweeps="sweeps/LIDAR_TOP",
    **{cam: "samples/" + cam for cam in cameras},
)
meta_keys = (
    "box_type_3d",
    "sample_idx",
    "lidar_path",
    "img_path",
    "img_shape",
    "num_views",
    "view_shapes",
    "lidar2img",
    "img_aug_matrix",
    "lidar_aug_matrix",
    "token",
    "timestamp",
    "ego2global",
    "lidar2ego",
    "bev_frame",
    "bev_reference_sensor",
    "bev2ego",
    "ego2img",
    "map_location",
    "scene_name",
    "scene_token",
)

load_images = dict(
    type=LoadCroppedMultiViewImages,
    cameras=cameras,
    resize_size=(704, 396),
    crop_size=image_size[::-1],
    keep_bottom=True,
)
load_train_images = dict(load_images, flip_prob=0.5, color_jitter=(0.15, 0.15, 0.10))
load_points = dict(_scope_="mmdet3d", type=LoadPointsFromFile, coord_type="LIDAR", load_dim=5, use_dim=5)
load_boxes = dict(_scope_="mmdet3d", type=LoadAnnotations3D, with_bbox_3d=True, with_label_3d=True)
to_key_ego = dict(type=ToKeyEgo)
map_target = dict(
    type=LoadNuScenesMapVectors,
    data_root=data_root,
    version=nuscenes_version,
    point_cloud_range=point_cloud_range,
    num_points=map_num_points,
)
occ_target = dict(
    type=LoadPanoBenchNuScenes,
    class_groups=occ_class_groups,
    occ_root=getenv("PANOBENCH_OCC_ROOT", "data/canonical_occ/panobench_nuscenes/vs_0.2"),
    **occ_geometry,
)
pack_camera = dict(type=PackMapDetInputs, keys=["img"], meta_keys=meta_keys)
pack_training = dict(pack_camera, keys=["points", "img", "gt_bboxes_3d", "gt_labels_3d"])
train_pipeline = [load_train_images, load_points, load_boxes, to_key_ego, map_target, occ_target, pack_training]
history_pipeline = [load_train_images, to_key_ego, pack_camera]
test_pipeline = [load_images, to_key_ego, pack_camera]
dataset = dict(
    type=TemporalNuScenesDataset,
    _scope_="mmengine",
    data_root=data_root,
    data_prefix=data_prefix,
    metainfo=dict(classes=class_names),
    box_type_3d="LiDAR",
    metadata_version=nuscenes_version,
    history_stride=1,
    filter_empty_gt=False,
    modality=dict(use_lidar=False, use_camera=True),
)
train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type=DefaultSampler, shuffle=True),
    dataset=dict(
        dataset,
        ann_file="nuscenes_infos_train.pkl",
        use_valid_flag=True,
        modality=dict(use_lidar=True, use_camera=True),
        pipeline=train_pipeline,
        history_pipeline=history_pipeline,
    ),
)
val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type=SceneSequentialSampler),
    dataset=dict(
        dataset, ann_file="nuscenes_infos_val.pkl", test_mode=True, load_eval_anns=False, pipeline=test_pipeline
    ),
)
test_dataloader = val_dataloader
bbox_evaluator = dict(
    type=EgoNuScenesMetric,
    data_root=data_root,
    ann_file=data_root + "/nuscenes_infos_val.pkl",
    metric="bbox",
    modality=dict(use_camera=True, use_lidar=False, use_radar=False, use_map=False, use_external=False),
)
map_evaluator = dict(
    type=VectorMapMetric,
    data_root=data_root,
    version=nuscenes_version,
    point_cloud_range=point_cloud_range,
    num_points=map_num_points,
)
occ_evaluator = dict(type=Occ3DMetric, target=occ_target, num_classes=len(occ_class_groups), free_class=0)
val_evaluator = [bbox_evaluator, map_evaluator, occ_evaluator]
test_evaluator = val_evaluator
