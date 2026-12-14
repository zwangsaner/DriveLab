# Copyright (c) OpenMMLab. All rights reserved.
from os import getenv

from mmengine.config import read_base
from mmengine.dataset import DefaultSampler

from mmdet3d.datasets import CBGSDataset, NuScenesDataset
from mmdet3d.datasets.transforms import (
    LoadAnnotations3D,
    LoadPointsFromFile,
    ObjectNameFilter,
    Pack3DDetInputs,
    PointShuffle,
)
from projects.bevformer_pillars.datasets.map_data import (
    LoadNuScenesMapVectors,
    PackMapDetInputs,
)
from projects.bevformer_pillars.datasets.nuscenes import NuScenesSensorDataset
from projects.bevformer_pillars.datasets.occ_data import LoadOcc3D
from projects.bevformer_pillars.datasets.transforms import (
    BEVFusionGlobalRotScaleTrans,
    CropMultiViewImages,
    FilterLidarRange,
    FormatMultiViewImages,
    LoadAlignedLidarSweeps,
    LoadMultiViewImages,
    MultiViewColorJitter,
    RandomImageFlip,
    RandomLateralFlip,
    RandomPointThinning,
    ResizeMultiViewImages,
    ToKeyEgo,
)
from projects.bevformer_pillars.evaluation.detection_metric import EgoNuScenesMetric
from projects.bevformer_pillars.evaluation.map_metric import VectorMapMetric
from projects.bevformer_pillars.evaluation.occ_metric import Occ3DMetric

with read_base():
    from ..bev_grid import (
        bev_grid_range,
        bev_shape,
        cameras,
        class_names,
        map_num_points,
        point_cloud_range,
    )

data_root = getenv("NUSCENES_ROOT", "data/nuscenes")
nuscenes_version = getenv("NUSCENES_VERSION", "v1.0-trainval")
occ_target = dict(
    type=LoadOcc3D,
    data_root=data_root,
    occ_root=getenv("OCC3D_ROOT"),
    bev_grid_range=bev_grid_range,
    bev_shape=bev_shape,
    point_cloud_range=point_cloud_range,
    mask_key="mask_camera",
)
occ_evaluator = dict(type=Occ3DMetric, target=occ_target)
data_prefix = dict(
    pts="samples/LIDAR_TOP",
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
    "occ_path",
    "occ_gt_path",
    "scene_name",
)
image_transforms = [
    dict(type=LoadMultiViewImages, cameras=cameras),
    dict(type=ResizeMultiViewImages, size=(800, 450)),  # width, height
    dict(type=CropMultiViewImages, size=(768, 448), keep_bottom=True),
]
train_image_transforms = [
    *image_transforms,
    dict(type=MultiViewColorJitter, brightness=0.15, contrast=0.15, saturation=0.10),
    dict(type=RandomImageFlip, prob=0.5),
    dict(type=FormatMultiViewImages),
]
load_points = [
    dict(_scope_="mmdet3d", type=LoadPointsFromFile, coord_type="LIDAR", load_dim=5, use_dim=5),
    dict(
        type=LoadAlignedLidarSweeps,
        sweeps_num=9,
        load_dim=5,
        use_dim=5,
        pad_empty_sweeps=True,
        remove_close=True,
    ),
]
to_key_ego = dict(type=ToKeyEgo)
load_boxes = dict(_scope_="mmdet3d", type=LoadAnnotations3D, with_bbox_3d=True, with_label_3d=True)
bev_transforms = [
    to_key_ego,
    dict(
        _scope_="mmengine",
        type=BEVFusionGlobalRotScaleTrans,
        rot_range=[-0.7854, 0.7854],
        scale_ratio_range=[0.9, 1.1],
        translation_std=[0.5, 0.5, 0.0],
    ),
    dict(type=RandomLateralFlip, prob=0.5),
    dict(type=FilterLidarRange, point_cloud_range=point_cloud_range),
]
point_transforms = [
    dict(type=RandomPointThinning, max_drop=0.10),
    dict(_scope_="mmdet3d", type=PointShuffle),
]
map_target = dict(
    type=LoadNuScenesMapVectors,
    data_root=data_root,
    version=nuscenes_version,
    point_cloud_range=point_cloud_range,
    bev_grid_range=bev_grid_range,
    bev_shape=bev_shape,
    num_points=map_num_points,
)
pack_sensor_inputs = dict(type=PackMapDetInputs, keys=["points", "img"], meta_keys=meta_keys)
pack_detection_inputs = dict(pack_sensor_inputs, keys=["points", "img", "gt_bboxes_3d", "gt_labels_3d"])
sensor_transforms = [*train_image_transforms, *load_points, *bev_transforms, *point_transforms]
detection_transforms = [
    *train_image_transforms,
    *load_points,
    load_boxes,
    *bev_transforms,
    dict(_scope_="mmdet3d", type=ObjectNameFilter, classes=class_names),
    *point_transforms,
]
train_pipeline = [*detection_transforms, map_target, pack_detection_inputs]
test_pipeline = [
    *image_transforms,
    dict(type=FormatMultiViewImages),
    load_points[0],
    dict(load_points[1], test_mode=True),
    to_key_ego,
    dict(type=FilterLidarRange, point_cloud_range=point_cloud_range),
    dict(pack_sensor_inputs, _scope_="mmdet3d", type=Pack3DDetInputs),
]

dataset = dict(
    _scope_="mmdet3d",
    type=NuScenesDataset,
    data_root=data_root,
    data_prefix=data_prefix,
    metainfo=dict(classes=class_names),
    box_type_3d="LiDAR",
    modality=dict(use_lidar=True, use_camera=True),
)
train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type=DefaultSampler, shuffle=True),
    dataset=dict(
        _scope_="mmdet3d",
        type=CBGSDataset,
        dataset=dict(
            **dataset,
            ann_file="nuscenes_infos_train.pkl",
            use_valid_flag=True,
            filter_empty_gt=False,
            pipeline=train_pipeline,
        ),
    ),
)
val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type=DefaultSampler, shuffle=False),
    dataset=dict(
        **dataset,
        ann_file="nuscenes_infos_val.pkl",
        test_mode=True,
        load_eval_anns=False,
        pipeline=test_pipeline,
    ),
)
test_dataloader = val_dataloader
sensor_dataset = dict(
    dataset,
    _scope_="mmengine",
    type=NuScenesSensorDataset,
    filter_empty_gt=False,
    load_eval_anns=False,
)
sensor_train_dataloader = dict(
    train_dataloader,
    dataset=dict(
        train_dataloader["dataset"]["dataset"],
        **sensor_dataset,
        pipeline=[*sensor_transforms, pack_sensor_inputs],
    ),
)
sensor_val_dataloader = dict(
    val_dataloader,
    dataset=dict(val_dataloader["dataset"], filter_empty_gt=False, load_eval_anns=False),
)
bbox_evaluator = dict(
    type=EgoNuScenesMetric,
    data_root=data_root,
    ann_file=data_root + "/nuscenes_infos_val.pkl",
    metric="bbox",
)
map_evaluator = dict(
    type=VectorMapMetric,
    data_root=data_root,
    version=nuscenes_version,
    point_cloud_range=point_cloud_range,
    num_points=map_num_points,
)
val_evaluator = [bbox_evaluator, map_evaluator]
test_evaluator = val_evaluator
