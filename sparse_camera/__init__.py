"""Compatibility for snapshots and commands created before the projects/ migration."""

from projects._compat import expose_legacy_package

expose_legacy_package(
    __name__,
    "engine.task_runner",
    "engine.trackio_hook",
    "datasets.nuscenes",
    "datasets.occ_data",
    "datasets.map_data",
    "evaluation.detection_metric",
    "evaluation.map_metric",
    "evaluation.occ_metric",
    "models.heads.sparse_depth_head",
)
