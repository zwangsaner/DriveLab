"""Prepare matched PanoBench training configs for a wider detection window."""

import argparse
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import torch
from mmengine.config import Config

from projects.bevformer_pillars.engine.task_runner import configure_task_data
from projects.bevformer_pillars.geometry.grid import derive_bev_grid
from projects.bevformer_pillars.tools.finetune_panobench import TASK_HEADS, configure_finetuning


def _cell_offset(source, target, resolution):
    offset = (Fraction(str(target)) - Fraction(str(source))) / Fraction(str(resolution))
    if offset.denominator != 1:
        raise ValueError("BEV windows must align to the shared cell boundaries.")
    return int(offset)


def _window(shared_range, bounds, shape, resolution):
    starts = [_cell_offset(shared_range[i], bounds[i], resolution) for i in range(2)]
    return tuple((start, start + n) for start, n in zip(starts, shape, strict=True))


def _kind(config):
    component = config["type"]
    return component.rsplit(".", 1)[-1] if isinstance(component, str) else component.__name__


def _sensor_dataset(cfg, split):
    dataset = cfg[f"{split}_dataloader"].dataset
    return dataset.dataset if _kind(dataset) == "CBGSDataset" else dataset


def configure_detection_window(cfg, det_range):
    """Extend the shared canvas and give detection and map their own crops."""
    original = configure_task_data(cfg)
    cfg = deepcopy(original)
    base = cfg.point_cloud_range
    if list(det_range[2::3]) != list(base[2::3]):
        raise ValueError("The box and shared grids must have the same Z bounds.")
    cfg.point_cloud_range = [
        *(min(a, b) for a, b in zip(base[:3], det_range[:3], strict=True)),
        *(max(a, b) for a, b in zip(base[3:], det_range[3:], strict=True)),
    ]
    cfg.validate_bev_grid = False
    cfg = configure_task_data(cfg)
    cfg.validate_bev_grid = original.get("validate_bev_grid", False)

    resolution = cfg.bev_resolution
    det_grid = derive_bev_grid(det_range, resolution, cfg.pillar_size)
    nx, ny = det_grid["bev_shape"]
    bbox = cfg.model.bbox_head
    bbox.train_cfg.update(point_cloud_range=list(det_range), grid_size=[ny, nx, 1])
    bbox.test_cfg.update(grid_size=[nx, ny, 1], pc_range=list(det_range[:2]))
    bbox.bbox_coder.update(pc_range=list(det_range[:2]), post_center_range=list(det_range))
    cfg.model.head_bev_windows = {
        "bbox_head": _window(cfg.bev_grid_range, det_range, (nx, ny), resolution),
        "map_head": _window(cfg.bev_grid_range, base, original.bev_shape, resolution),
    }
    cfg.model.map_head = original.model.map_head
    for name in ("transfusion_head", "maptr_head", "map_target", "map_evaluator"):
        if name in original:
            cfg[name] = deepcopy(bbox) if name == "transfusion_head" else original[name]

    for split in ("train", "val", "test"):
        data = _sensor_dataset(cfg, split)
        old_steps = {_kind(step): step for step in _sensor_dataset(original, split).pipeline}
        for index, step in enumerate(data.pipeline):
            name = _kind(step)
            if name == "LoadNuScenesMapVectors":
                data.pipeline[index] = deepcopy(old_steps[name])
            elif split == "train" and name == "FilterLidarRange":
                step["box_point_cloud_range"] = list(det_range)
            elif split == "train" and name == "ObjectRangeFilter":
                step["point_cloud_range"] = list(det_range)
        if split != "train":
            for index, metric in enumerate(cfg[f"{split}_evaluator"]):
                if _kind(metric) == "VectorMapMetric":
                    old = original[f"{split}_evaluator"]
                    original_map = next(m for m in old if _kind(m) == "VectorMapMetric")
                    cfg[f"{split}_evaluator"][index] = deepcopy(original_map)
    cfg.train_pipeline = _sensor_dataset(cfg, "train").pipeline
    cfg.test_pipeline = _sensor_dataset(cfg, "test").pipeline
    return cfg


def regrid_view_weights(state, source, target, resolution):
    """Copy the physical overlap and extend the remaining embeddings at the edges."""
    source_nx, source_ny = source["bev_shape"]
    target_nx, target_ny = target["bev_shape"]
    dx, dy = [
        _cell_offset(source["point_cloud_range"][i], target["point_cloud_range"][i], resolution) for i in range(2)
    ]
    xs = (torch.arange(target_nx) + dx).clamp(0, source_nx - 1)
    ys = (torch.arange(target_ny) + dy).clamp(0, source_ny - 1)
    query = "view_transform.query.weight"
    cols, rows = "view_transform.col_pos.weight", "view_transform.row_pos.weight"
    weights = state.copy()
    weights[query] = state[query].reshape(source_ny, source_nx, -1)[ys[:, None], xs].flatten(0, 1)
    weights[cols] = state[cols][xs]
    weights[rows] = state[rows][ys]
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iters", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    source = Config.fromfile(args.config)
    checkpoint = args.checkpoint.resolve(strict=True)
    trial = args.output.resolve()
    trial.mkdir(parents=True, exist_ok=True)
    det_range = [-50.4, -32.4, source.point_cloud_range[2], 50.4, 32.4, source.point_cloud_range[5]]
    for name in ("current", "symmetric"):
        if (trial / name / "console.log").exists():
            raise FileExistsError(f"The {name} trial already has a training log.")

    for name in ("current", "symmetric"):
        run = trial / name
        run.mkdir(exist_ok=True)
        cfg = deepcopy(source) if name == "current" else configure_detection_window(source, det_range)
        init = checkpoint
        if name == "symmetric":
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
            state = regrid_view_weights(
                state, source.model.view_transform, cfg.model.view_transform, cfg.bev_resolution
            )
            init = run / "init.pth"
            torch.save({"state_dict": state, "meta": {"source_checkpoint": str(checkpoint)}}, init)
        cfg = configure_finetuning(
            cfg,
            init,
            run,
            stage="joint",
            max_iters=args.iters,
            predictor_rms=source.model.occ_head.get("predictor_rms"),
            seed=args.seed,
        )
        lidar_modules = ("lidar_backbone", "lidar_neck", "pillar_downsample")
        if cfg.model.get("lidar_backbone") is None:
            lidar_modules = ("pts_backbone",)
        bev_modules = ("view_transform", "fusion_layer", *lidar_modules)
        cfg.model.trainable_modules = (*bev_modules, *TASK_HEADS)
        cfg.optim_wrapper.paramwise_cfg = dict(
            custom_keys={name: dict(lr_mult=0.25) for name in (*bev_modules, "occ_head")}
        )
        for metric in cfg.val_evaluator:
            if _kind(metric) == "EgoNuScenesMetric":
                metric.jsonfile_prefix = str(run / "detections")
        accumulation = cfg.optim_wrapper.accumulative_counts
        midpoint = args.iters // (2 * accumulation) * accumulation
        cfg.default_hooks.checkpoint.interval = midpoint or args.iters
        cfg.dump(trial / f"{name}.py")
        print(f"{name}: shared BEV {cfg.bev_shape}, detection {cfg.model.bbox_head.test_cfg.grid_size[:2]}")


if __name__ == "__main__":
    main()
