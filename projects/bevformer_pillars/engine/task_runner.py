# Copyright (c) OpenMMLab. All rights reserved.
from copy import deepcopy
from pathlib import Path

from mmengine.dist import master_only
from mmengine.registry import RUNNERS
from mmengine.runner import Runner

from ..datasets.nuscenes import NuScenesSensorDataset
from ..geometry.grid import derive_bev_grid
from .config import occ_target_from_head, with_pretrained_checkpoints

_OCC_TARGET_TYPES = {"LoadOcc3D", "LoadPanoBenchNuScenes"}


def _component_name(config):
    component = config["type"]
    return component.rsplit(".", 1)[-1] if isinstance(component, str) else component.__name__


def _apply_experiment_options(cfg):
    # Snapshots store the resulting model so later overrides can use its fields.
    pretrained = cfg.pop("pretrained", None)
    if pretrained is not None:
        checkpoints = cfg.pretrained_checkpoints
        if not isinstance(pretrained, str) or pretrained not in checkpoints.camera:
            choices = ", ".join(checkpoints.camera)
            raise ValueError(f"Unknown pretrained preset {pretrained!r}. Choose {choices}.")
        cfg.model = with_pretrained_checkpoints(cfg.model, checkpoints.camera[pretrained], checkpoints.lidar)

    enable_occ = cfg.pop("enable_occ", None)
    if enable_occ is not None and not isinstance(enable_occ, bool):
        raise ValueError("Set enable_occ to True or False.")
    if enable_occ is False:
        cfg.model.occ_head = None
    elif enable_occ is True and cfg.model.get("occ_head") is None:
        cfg.model.occ_head = cfg.flashocc_head.copy()


def _update_pipeline_grid(pipeline, cfg):
    for step in pipeline:
        name = _component_name(step)
        if name == "LoadNuScenesMapVectors" or name in _OCC_TARGET_TYPES:
            step.update(
                point_cloud_range=cfg.point_cloud_range,
                bev_grid_range=cfg.bev_grid_range,
                bev_shape=cfg.bev_shape,
            )
        elif name in ("FilterLidarRange", "ObjectRangeFilter"):
            step["point_cloud_range"] = cfg.point_cloud_range


def _update_head_grids(cfg):
    bounds = cfg.point_cloud_range
    nx, ny = cfg.bev_shape
    cell_size = cfg.bbox_voxel_size
    for head in (cfg.get("transfusion_head"), cfg.model.get("bbox_head")):
        if head is None or _component_name(head) != "AlignedTransFusionHead":
            continue
        if head.get("train_cfg") is not None:
            # TransFusion reverses the first two axes when allocating targets.
            head.train_cfg.update(point_cloud_range=bounds, grid_size=[ny, nx, 1], voxel_size=cell_size)
        head.test_cfg.update(grid_size=[nx, ny, 1], pc_range=bounds[:2], voxel_size=cell_size[:2])
        head.bbox_coder.update(pc_range=bounds[:2], post_center_range=bounds, voxel_size=cell_size[:2])
    for head in (cfg.get("maptr_head"), cfg.model.get("map_head")):
        if head is not None and _component_name(head) == "MapTRv2Head":
            head.update(point_cloud_range=bounds, bev_grid_range=cfg.bev_grid_range)
    for head in (cfg.get("flashocc_head"), cfg.model.get("occ_head")):
        if head is not None and _component_name(head) == "FlashOCCHead2D":
            head.update(bev_grid_range=cfg.bev_grid_range, bev_shape=cfg.bev_shape)


def _resolve_bev_grid(cfg):
    previous = cfg.get("resolved_bev_grid_inputs")
    if previous is None:
        return False  # Older snapshots already carry their resolved geometry.
    current = (tuple(cfg.point_cloud_range), cfg.bev_resolution, tuple(cfg.pillar_size))
    grid = derive_bev_grid(*current)
    if current == previous:
        mismatches = [
            f"{name}={cfg.get(name)!r}, expected {value!r}" for name, value in grid.items() if cfg.get(name) != value
        ]
        if not mismatches:
            return False  # Preserve explicit overrides of individual model or data fields.
        if cfg.get("validate_bev_grid", False):
            raise ValueError(
                "The declared BEV grid does not match the configured range and cell sizes. "
                "Update the grid fields together in bev_grid.py or override the inputs with --cfg-options. "
                + ". ".join(mismatches)
            )

    for name, value in grid.items():
        cfg[name] = value
    cfg.resolved_bev_grid_inputs = current

    model = cfg.model
    model.view_transform.update(point_cloud_range=cfg.bev_grid_range, bev_shape=cfg.bev_shape)
    model.pillar_layer.update(
        pillar_size=cfg.pillar_size,
        point_cloud_range=cfg.pillar_grid_range,
        valid_range=cfg.point_cloud_range,
    )
    model.pts_voxel_encoder.update(point_cloud_range=cfg.pillar_grid_range, voxel_size=cfg.voxel_size)
    model.pts_middle_encoder["output_shape"] = cfg.grid_size[1::-1]
    _update_head_grids(cfg)

    for name in ("train_pipeline", "test_pipeline"):
        _update_pipeline_grid(cfg.get(name, ()), cfg)
    if cfg.get("occ_target") is not None:
        _update_pipeline_grid([cfg.occ_target], cfg)
        if cfg.get("occ_evaluator") is not None:
            cfg.occ_evaluator["target"] = cfg.occ_target
    return True


def _resolve_sensor_height(cfg):
    """Extend the sensor input height while keeping the task ranges independent."""
    zmin, zmax = cfg.sensor_z_range
    zmin = min(zmin, cfg.point_cloud_range[2])
    zmax = max(zmax, cfg.point_cloud_range[5])
    model = cfg.model
    for component in (model.view_transform, model.pillar_layer, model.pts_voxel_encoder):
        bounds = list(component.point_cloud_range)
        bounds[2], bounds[5] = zmin, zmax
        component.point_cloud_range = bounds
    valid = list(model.pillar_layer.valid_range)
    valid[2], valid[5] = zmin, zmax
    model.pillar_layer.valid_range = valid
    model.pts_voxel_encoder.voxel_size = [*model.pillar_layer.pillar_size, round(zmax - zmin, 12)]
    cfg.sensor_range = valid
    cfg.sensor_grid_range = model.view_transform.point_cloud_range
    for head in (cfg.get("flashocc_head"), model.get("occ_head")):
        if head is not None and _component_name(head) == "FlashOCCHead2D":
            head.bev_grid_range = cfg.sensor_grid_range


def _training_pipeline(pipeline, *, boxes, occ_target):
    if occ_target is not None:
        pipeline = [step for step in pipeline if _component_name(step) not in _OCC_TARGET_TYPES]
        pack_index = next(i for i, step in enumerate(pipeline) if _component_name(step) == "PackMapDetInputs")
        pipeline.insert(pack_index, occ_target)
    if not boxes:
        for step in pipeline:
            if _component_name(step) == "PackMapDetInputs":
                step["keys"] = [key for key in step["keys"] if key not in ("gt_bboxes_3d", "gt_labels_3d")]
    return pipeline


def _resolve_eval_targets(pipeline, occ_target):
    """Keep preloaded validation/test labels consistent with their evaluator."""
    preloaded = False
    for index, step in enumerate(pipeline):
        name = _component_name(step)
        if name in _OCC_TARGET_TYPES:
            # A split can store its labels separately while sharing the head's
            # grid and class mapping. The fallback evaluator uses the same root.
            if name == _component_name(occ_target):
                occ_target = occ_target.copy()
                occ_target.update({key: step[key] for key in ("data_root", "occ_root") if key in step})
            pipeline[index] = occ_target
            preloaded = True
        elif name == "LoadNuScenesMapVectors":
            preloaded = True
        elif preloaded and name == "Pack3DDetInputs":
            pipeline[index] = dict(
                step, type="projects.bevformer_pillars.datasets.map_data.PackMapDetInputs", _scope_="mmengine"
            )
    return occ_target

def configure_task_data(cfg):
    """Resolve shared geometry, supervision and evaluators for the final config."""
    cfg = deepcopy(cfg)
    _apply_experiment_options(cfg)
    grid_changed = _resolve_bev_grid(cfg)
    extended_sensor_height = cfg.get("sensor_z_range") is not None
    if extended_sensor_height:
        _resolve_sensor_height(cfg)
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
        disabled.update(_OCC_TARGET_TYPES | {"Occ3DMetric"})
    else:
        occ_target = occ_target_from_head(cfg.occ_target, occ, cfg.model.view_transform)
        if extended_sensor_height:
            occ_target["point_cloud_range"] = cfg.sensor_range
        cfg.occ_target = occ_target
        if cfg.get("occ_evaluator") is not None:
            cfg.occ_evaluator["target"] = occ_target
            cfg.occ_evaluator["num_classes"] = occ.get("num_classes", 18)

    hooks = cfg.get("default_hooks")
    if isinstance(hooks, dict):
        builtin_hooks = {"runtime_info", "timer", "sampler_seed", "logger", "param_scheduler", "checkpoint"}
        for name in [key for key, value in hooks.items() if value is None and key not in builtin_hooks]:
            hooks.pop(name)
    visualization = (hooks or {}).get("visualization") or {}
    draw_gt_boxes = boxes and visualization.get("draw", False) and visualization.get("draw_gt", False)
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
            dataset.update(filter_empty_gt=False, load_eval_anns=False)
            if dataset_type == "NuScenesDataset" and not dataset.get("test_mode", False):
                dataset["type"] = NuScenesSensorDataset.__name__
        if not boxes and dataset_type == "TemporalNuScenesDataset":
            dataset.update(with_det_annotations=False, filter_empty_gt=False, load_eval_anns=False)
        pipeline = [step for step in dataset.pipeline if _component_name(step) not in disabled]
        if grid_changed:
            _update_pipeline_grid(pipeline, cfg)
        if extended_sensor_height:
            for step in pipeline:
                if _component_name(step) == "FilterLidarRange":
                    step["point_cloud_range"] = cfg.sensor_range
                    if boxes:
                        step["box_point_cloud_range"] = cfg.model.bbox_head.bbox_coder.post_center_range
        if split == "train":
            pipeline = _training_pipeline(pipeline, boxes=boxes, occ_target=occ_target)
            cfg.train_pipeline = pipeline
        else:
            eval_target = _resolve_eval_targets(pipeline, occ_target)
            # A saved TTA run carries its augmented pipeline on the loader
            # and the ordinary pipeline in test_pipeline.
            if split == "test" and dataset.pipeline != cfg.get("tta_pipeline"):
                cfg.test_pipeline = pipeline
        dataset.pipeline = pipeline
        if split != "train" and cfg.get(f"{split}_evaluator") is not None:
            metrics = cfg[f"{split}_evaluator"]
            if isinstance(metrics, dict):
                metrics = [metrics]
            # The occupancy evaluator uses the final head ROI and class count.
            excluded_metrics = disabled | {"Occ3DMetric"}
            metrics = [m for m in metrics if _component_name(m) not in excluded_metrics]
            if grid_changed:
                for metric in metrics:
                    if _component_name(metric) == "VectorMapMetric":
                        metric["point_cloud_range"] = cfg.point_cloud_range
            if occ is not None:
                metric = deepcopy(cfg.occ_evaluator)
                metric["target"] = eval_target
                metrics.append(metric)
            cfg[f"{split}_evaluator"] = metrics
            if dataset_type in ("NuScenesDataset", "TemporalNuScenesDataset") and dataset.get("test_mode", False):
                if draw_gt_boxes:
                    dataset.load_eval_anns = True
                elif all(
                    _component_name(metric) in ("EgoNuScenesMetric", "NuScenesMetric", "VectorMapMetric", "Occ3DMetric")
                    for metric in metrics
                ):
                    # Older snapshots may omit this setting. These evaluators load their own ground truth.
                    dataset.setdefault("load_eval_anns", False)
    return cfg


@RUNNERS.register_module()
class BEVTaskRunner(Runner):
    @master_only
    def dump_config(self):
        if self.cfg.filename is not None:
            source = Path(self.cfg.filename)
            destination = Path(self.work_dir) / source.name
            if destination.resolve() == source.resolve():
                # Config.dump sorts mappings, which can change module registration order.
                self.cfg.dump(Path(self.log_dir) / source.name)
                return
        super().dump_config()

    @classmethod
    def from_cfg(cls, cfg, *, tta=False):
        tta_model = cfg.get("tta_model")
        if tta_model is not None and "module" in cfg.model and _component_name(cfg.model) == _component_name(tta_model):
            # A config saved by the test runner already includes the wrapper.
            cfg = deepcopy(cfg)
            cfg.model = cfg.model.module
            tta = True
        cfg = configure_task_data(cfg)
        if tta:
            if cfg.get("tta_model") is None or cfg.get("tta_pipeline") is None:
                raise ValueError("--tta requires tta_model and tta_pipeline in the config.")
            cfg.test_dataloader = deepcopy(cfg.test_dataloader)
            dataset = cfg.test_dataloader.dataset
            if _component_name(dataset) == "CBGSDataset":
                dataset = dataset.dataset
            dataset.pipeline = cfg.tta_pipeline
            cfg.model = dict(cfg.tta_model, module=cfg.model)
        return super().from_cfg(cfg)

    def train(self):
        if all(self.cfg.model.get(k) is None for k in ("bbox_head", "map_head", "occ_head")):
            self.logger.info("No task heads enabled. Skipping training.")
            return self.model
        return super().train()
