"""Six cameras at inference. LiDAR is used only for the optional depth loss."""

from os import getenv
from os.path import isfile

from mmengine.config import read_base

from projects.sparse_camera.datasets.nuscenes import TemporalDet3DDataPreprocessor
from projects.sparse_camera.models.heads.sparse_depth_head import SparseCameraDepthHead
from projects.sparse_camera.models.sparse_camera import SparseCameraDetector

with read_base():
    from ._base_.nuscenes_data import *
    from ._base_.runtime import *
    from .task_ranges import map_classes

work_dir = "./work_dirs/sparse_camera_mdc"
# The local prior is reproducible from train annotations. Checkpoints retain the selected indices.
prior_file = work_dir + "/occ_train_counts.npy"
model = dict(
    type=SparseCameraDetector,
    data_preprocessor=dict(
        type=TemporalDet3DDataPreprocessor,
        voxel=False,
        bgr_to_rgb=False,
        pad_size_divisor=1,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
    ),
    image_size=image_size,
    backbone_depth=50,
    backbone_weights="IMAGENET1K_V1",
    bbox_head=dict(
        point_cloud_range=point_cloud_range,
        num_classes=len(class_names),
        num_queries=900,
        focus_queries=132,
        focus_xy=(-25.0, -15.0, 40.0, 15.0),
        max_per_img=300,
        prior_path=getenv("SPARSE_BOX_PRIOR"),
    ),
    map_head=dict(
        point_cloud_range=point_cloud_range, num_classes=len(map_classes), num_queries=64, num_points=map_num_points
    ),
    occ_head=dict(
        num_queries=3200,
        num_classes=len(occ_class_groups),
        **occ_geometry,
        prior_path=getenv(
            "SPARSE_OCC_PRIOR", prior_file if nuscenes_version == "v1.0-trainval" and isfile(prior_file) else None
        ),
    ),
    sparse_depth_head=dict(type=SparseCameraDepthHead, in_channels=128, loss_weight=0.2),
)

optim_wrapper = dict(
    optim_wrapper,
    accumulative_counts=4,
    paramwise_cfg=dict(custom_keys={"encoder.stem": dict(lr_mult=0.1), "encoder.layer": dict(lr_mult=0.1)}),
)
