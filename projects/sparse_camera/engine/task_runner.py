"""Select camera supervision and evaluation from the enabled sparse heads."""

from copy import deepcopy

from mmengine.registry import RUNNERS

from drivelab.engine.runner import ExperimentRunner, remove_disabled_hooks
from drivelab.engine.runner import component_name as _component_name


def configure_task_data(cfg):
    """Apply head overrides to the pipelines, including configs reloaded from a run."""
    cfg = deepcopy(cfg)
    remove_disabled_hooks(cfg)
    model = cfg.model
    if cfg.get("enable_occ") is False:
        model.occ_head = None
    boxes = model.get("bbox_head") is not None
    vectors = model.get("map_head") is not None
    occ = model.get("occ_head")
    depth = model.get("sparse_depth_head") is not None
    skip, keys = set(), set()
    if not boxes:
        skip.update(("LoadAnnotations3D", "EgoNuScenesMetric"))
        keys.update(("gt_bboxes_3d", "gt_labels_3d"))
    if not vectors:
        skip.update(("LoadNuScenesMapVectors", "VectorMapMetric"))
    if not depth:
        skip.add("LoadPointsFromFile")
        keys.add("points")
    if occ is None:
        skip.update(("LoadPanoBenchNuScenes", "Occ3DMetric"))
    else:
        for key in ("roi_xy", "output_resolution", "z_range", "num_z"):
            cfg.occ_target[key] = occ[key]
        cfg.occ_evaluator.update(target=cfg.occ_target, num_classes=occ.num_classes)

    for split in ("train", "val", "test"):
        loader = cfg.get(f"{split}_dataloader")
        if loader is None:
            continue
        dataset = loader.dataset
        dataset.modality.use_lidar = split == "train" and depth
        if not boxes:
            dataset.update(with_det_annotations=False, filter_empty_gt=False, load_eval_anns=False)
        pipeline = []
        for step in dataset.pipeline:
            name = _component_name(step)
            if name in skip:
                continue
            if name == "PackMapDetInputs":
                step["keys"] = [key for key in step["keys"] if key not in keys]
            elif name == "LoadPanoBenchNuScenes":
                step = cfg.occ_target
            elif name == "LoadNuScenesMapVectors":
                step.update(point_cloud_range=model.map_head.point_cloud_range, num_points=model.map_head.num_points)
            pipeline.append(step)
        dataset.pipeline = pipeline
        if split != "val":
            cfg[f"{split}_pipeline"] = pipeline
        if split == "train":
            continue
        evaluation = f"{split}_evaluator"
        metrics = []
        for metric in cfg.get(evaluation, []):
            name = _component_name(metric)
            if name in skip:
                continue
            if name == "Occ3DMetric":
                metric.update(target=cfg.occ_target, num_classes=occ.num_classes)
            elif name == "VectorMapMetric":
                metric.update(point_cloud_range=model.map_head.point_cloud_range, num_points=model.map_head.num_points)
            metrics.append(metric)
        cfg[evaluation] = metrics
    return cfg


@RUNNERS.register_module()
class SparseTaskRunner(ExperimentRunner):
    @classmethod
    def from_cfg(cls, cfg):
        return super().from_cfg(configure_task_data(cfg))
