# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy

from mmengine.registry import RUNNERS
from mmengine.runner import Runner

from ..datasets.nuscenes import NuScenesSensorDataset


def _component_name(config):
    component = config["type"]
    return (
        component.rsplit(".", 1)[-1]
        if isinstance(component, str)
        else component.__name__
    )


def _training_pipeline(pipeline, *, boxes, occ_target):
    if occ_target is not None:
        pipeline = [step for step in pipeline if _component_name(step) != "LoadOcc3D"]
        pack_index = next(
            i
            for i, step in enumerate(pipeline)
            if _component_name(step) == "PackMapDetInputs"
        )
        pipeline.insert(pack_index, occ_target)
    if not boxes:
        for step in pipeline:
            if _component_name(step) == "PackMapDetInputs":
                step["keys"] = [
                    key
                    for key in step["keys"]
                    if key not in ("gt_bboxes_3d", "gt_labels_3d")
                ]
    return pipeline


def configure_task_data(cfg):
    """Resolve supervision and evaluators after inheritance and CLI overrides."""
    cfg = deepcopy(cfg)
    boxes = cfg.model.get("bbox_head") is not None
    vectors = cfg.model.get("map_head") is not None
    occ = cfg.model.get("occ_head")
    disabled = set()
    if not boxes:
        disabled.update(
            (
                "LoadAnnotations3D",
                "ObjectRangeFilter",
                "ObjectNameFilter",
                "NuScenesMetric",
                "EgoNuScenesMetric",
            )
        )
    if not vectors:
        disabled.update(("LoadNuScenesMapVectors", "VectorMapMetric"))
    occ_target = None
    if occ is None:
        disabled.update(("LoadOcc3D", "Occ3DMetric"))
    else:
        occ_target = deepcopy(cfg.occ_target)
        occ_target.update(
            num_z=occ.get("num_z", 16),
            roi_xy=occ.get("roi_xy"),
            output_resolution=occ.get("output_resolution"),
            bev_shape=cfg.model.view_transform.bev_shape,
            bev_grid_range=cfg.model.view_transform.point_cloud_range,
        )
        cfg.occ_target = occ_target
        if cfg.get("occ_evaluator") is not None:
            cfg.occ_evaluator["target"] = occ_target
            cfg.occ_evaluator["num_classes"] = occ.get("num_classes", 18)

    for split in ("train", "val", "test"):
        loader = cfg.get(f"{split}_dataloader")
        if loader is None:
            continue
        dataset = loader.dataset
        if _component_name(dataset) == "CBGSDataset":
            dataset = dataset.dataset
            if not boxes:
                loader.dataset = dataset  # CBGS requires object category labels.
        dataset_type = _component_name(dataset)
        if (
            split == "train"
            and boxes
            and (vectors or occ is not None)
            and dataset_type in ("NuScenesDataset", "TemporalNuScenesDataset")
        ):
            # A sampled frame can still supervise map/occupancy after its last
            # box leaves the augmented ROI. Respect an explicit dataset policy.
            dataset.setdefault("filter_empty_gt", False)
        if not boxes and dataset_type in ("NuScenesDataset", "NuScenesSensorDataset"):
            dataset.update(
                type=NuScenesSensorDataset.__name__,
                filter_empty_gt=False,
                load_eval_anns=False,
            )
        if not boxes and dataset_type == "TemporalNuScenesDataset":
            dataset.update(
                with_det_annotations=False, filter_empty_gt=False, load_eval_anns=False
            )
        pipeline = [
            step for step in dataset.pipeline if _component_name(step) not in disabled
        ]
        if split == "train":
            pipeline = _training_pipeline(pipeline, boxes=boxes, occ_target=occ_target)
            cfg.train_pipeline = pipeline
        dataset.pipeline = pipeline
        if split != "train" and cfg.get(f"{split}_evaluator") is not None:
            metrics = cfg[f"{split}_evaluator"]
            if isinstance(metrics, dict):
                metrics = [metrics]
            # The occupancy evaluator uses the final head ROI and class count.
            excluded_metrics = disabled | {"Occ3DMetric"}
            metrics = [m for m in metrics if _component_name(m) not in excluded_metrics]
            if occ is not None:
                metrics.append(deepcopy(cfg.occ_evaluator))
            cfg[f"{split}_evaluator"] = metrics
    return cfg


@RUNNERS.register_module()
class BEVTaskRunner(Runner):
    @classmethod
    def from_cfg(cls, cfg):
        return super().from_cfg(configure_task_data(cfg))

    def train(self):
        if all(
            self.cfg.model.get(k) is None for k in ("bbox_head", "map_head", "occ_head")
        ):
            self.logger.info("No task heads enabled. Skipping training.")
            return self.model
        return super().train()
