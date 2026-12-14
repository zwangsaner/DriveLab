"""Native MMEngine TrackioHook with structured metrics and per-task BEV visualizations."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import math
import os
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from mmengine.dataset import pseudo_collate
from mmengine.dist import get_dist_info, is_main_process
from mmengine.hooks import Hook
from mmengine.registry import HOOKS, TRANSFORMS

from ..datasets.transforms import ToKeyEgo
from ..geometry.frames import keyframe_lidar2ego
from .bev_vis import (
    DETECTION_CLASSES,
    MAP_CLASSES,
    render_detection_bev,
    render_multitask_bev,
    render_occupancy_bev,
    render_vector_map_bev,
    resolve_occ_palette,
)
from .vis_3d_cam import (
    extract_multiview_images,
    render_camera_projections,
    write_multitask_glb,
)

DEFAULT_PLOT_ORDER = "train/*,val/*,aux/*,val_det/*,val_map/*,val_occ/*,optim/*,perf/*"

VALIDATION_HEADLINE_METRICS = {
    "NuScenes metric/pred_instances_3d_NuScenes/NDS": "val/det_NDS",
    "map/mAP": "val/map_mAP",
    "occ/mIoU": "val/occ_mIoU",
}
VALIDATION_DETAILED_METRICS = {
    "NuScenes metric/pred_instances_3d_NuScenes/mAP": "val/det_mAP",
    "NuScenes metric/pred_instances_3d_NuScenes/mATE": "val_det/mATE",
    "NuScenes metric/pred_instances_3d_NuScenes/mASE": "val_det/mASE",
    "NuScenes metric/pred_instances_3d_NuScenes/mAOE": "val_det/mAOE",
    "NuScenes metric/pred_instances_3d_NuScenes/mAVE": "val_det/mAVE",
    "NuScenes metric/pred_instances_3d_NuScenes/mAAE": "val_det/mAAE",
    "map/divider/AP": "val_map/divider_AP",
    "map/ped_crossing/AP": "val_map/ped_crossing_AP",
    "map/boundary/AP": "val_map/boundary_AP",
    "occ/foreground_recall": "val/occ_fg_recall",
}
AUXILIARY_TRAINING_METRICS = {
    "loss_lidar_depth": "aux/lidar_depth_loss",
    "occ.loss_coarse_geometry": "aux/occ_coarse_geometry_loss",
}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def select_trackio_metrics(row, batch_size, *, detailed=False, occ_class_names=None):
    """Map an MMEngine scalar dict into grouped Trackio metric namespaces."""
    scalars = {key.removeprefix("train/").removeprefix("val/"): value for key, value in row.items()}
    is_val = any(
        key in scalars or key.startswith(("NuScenes metric/", "map/", "occ/"))
        for key in (*VALIDATION_HEADLINE_METRICS, *VALIDATION_DETAILED_METRICS)
    ) and not any("loss" in key for key in scalars)
    if any(key in scalars for key in VALIDATION_HEADLINE_METRICS) or is_val:
        metrics = {
            name: float(scalars[key])
            for key, name in VALIDATION_HEADLINE_METRICS.items()
            if _finite(scalars.get(key))
        }
        if detailed:
            metrics.update(
                {
                    name: float(scalars[key])
                    for key, name in VALIDATION_DETAILED_METRICS.items()
                    if _finite(scalars.get(key))
                }
            )
            for key, value in scalars.items():
                if key.startswith("occ/IoU/") and _finite(value):
                    suffix = key.removeprefix("occ/IoU/")
                    if suffix.isdigit():
                        idx = int(suffix)
                        if occ_class_names and 0 <= idx < len(occ_class_names):
                            label = _slug(occ_class_names[idx])
                        else:
                            label = f"class_{idx}"
                        metrics[f"val_occ/{label}_IoU"] = float(value)
        return metrics, True

    losses = {"det": [], "map": [], "occ": []}
    for key, value in scalars.items():
        if key in ("loss", "loss_lidar_depth") or "loss" not in key:
            continue
        namespace = key.partition(".")[0]
        losses[namespace if namespace in ("map", "occ") else "det"].append(value)
    metrics = {
        f"train/{task}_loss": math.fsum(values)
        for task, values in losses.items()
        if values and all(map(_finite, values))
    }
    if detailed and _finite(scalars.get("loss")):
        metrics["train/total_loss"] = float(scalars["loss"])
    metrics.update(
        {name: float(scalars[key]) for key, name in AUXILIARY_TRAINING_METRICS.items() if _finite(scalars.get(key))}
    )
    for key in ("lr", "grad_norm"):
        if _finite(scalars.get(key)):
            metrics[f"optim/{key}"] = float(scalars[key])
    seconds = scalars.get("time")
    if _finite(seconds) and seconds > 0:
        metrics["perf/samples_per_s"] = float(batch_size / seconds)
        if detailed:
            metrics["perf/iter_time_s"] = float(seconds)
    if detailed and _finite(scalars.get("data_time")):
        metrics["perf/data_time_s"] = float(scalars["data_time"])
    memory = scalars.get("memory")
    if _finite(memory):
        metrics["perf/gpu_peak_gib"] = float(memory / 1024)
    return metrics, False


def configure_local_trackio(store_dir: Path, plot_order: str = DEFAULT_PLOT_ORDER):
    """Configure Trackio for local SQLite storage and synchronize cached module paths."""
    store = Path(store_dir).resolve()
    store.mkdir(parents=True, exist_ok=True)
    os.environ["TRACKIO_DIR"] = str(store)
    os.environ["TRACKIO_STORAGE_MODE"] = "sqlite"
    os.environ.setdefault("TRACKIO_PLOT_ORDER", plot_order)
    for setting in ("SPACE_ID", "SERVER_URL", "DATASET_ID", "BUCKET_ID", "WEBHOOK_URL"):
        os.environ.pop(f"TRACKIO_{setting}", None)
    import trackio

    media_dir = store / "media"
    artifacts_dir = store / "artifacts"
    for module in list(sys.modules.values()):
        name = getattr(module, "__name__", "")
        if not name.startswith("trackio"):
            continue
        if hasattr(module, "TRACKIO_DIR"):
            module.TRACKIO_DIR = store
        if hasattr(module, "MEDIA_DIR"):
            module.MEDIA_DIR = media_dir
        if hasattr(module, "ARTIFACTS_DIR"):
            module.ARTIFACTS_DIR = artifacts_dir
    return trackio


def _unwrap_model(model):
    while hasattr(model, "module"):
        model = model.module
    return model


def _unwrap_dataset(dataset):
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    return dataset


def _extract_sample_points(data_batch, index_in_batch):
    if not isinstance(data_batch, dict):
        return None
    inputs = data_batch.get("inputs")
    if not isinstance(inputs, dict) or "points" not in inputs:
        return None
    pts = inputs["points"]
    item = None
    if isinstance(pts, (list, tuple)):
        if index_in_batch < len(pts):
            item = pts[index_in_batch]
    elif isinstance(pts, torch.Tensor):
        item = pts[index_in_batch] if pts.ndim == 3 and index_in_batch < len(pts) else pts
    if item is None:
        return None
    if hasattr(item, "tensor"):
        item = item.tensor
    return item[:, :3].detach().cpu().numpy() if isinstance(item, torch.Tensor) else np.asarray(item)[:, :3]


def _detach_sample_to_cpu(sample):
    return sample.cpu() if hasattr(sample, "cpu") else copy.deepcopy(sample)


@HOOKS.register_module()
class TrackioHook(Hook):
    """Stream training/validation scalars and per-task BEV GT-vs-Pred comparisons to Trackio."""

    priority = "VERY_LOW"

    def __init__(
        self,
        enable=True,
        project="bevformer-pillars",
        run_name=None,
        group=None,
        store_dir=None,
        interval=None,
        detailed_metrics=True,
        vis_validation=True,
        vis_bev=True,
        vis_camera_proj=True,
        vis_3d=True,
        vis_interval=1,
        preview_indices=(0,),
        score_thr=0.25,
        save_previews=True,
        log_val_only=False,
        strict=False,
        plot_order=DEFAULT_PLOT_ORDER,
    ):
        self.enable = enable
        self.project = project
        self.run_name = run_name
        self.group = group
        self.store_dir = Path(store_dir) if store_dir is not None else None
        self.interval = interval
        self.detailed_metrics = detailed_metrics
        self.vis_validation = vis_validation
        self.vis_bev = vis_bev
        self.vis_camera_proj = vis_camera_proj
        self.vis_3d = vis_3d
        self.vis_interval = max(1, int(vis_interval))
        if isinstance(preview_indices, int):
            preview_indices = (preview_indices,)
        self.preview_indices = tuple(int(i) for i in preview_indices)
        self.score_thr = float(score_thr)
        self.save_previews = save_previews
        self.log_val_only = log_val_only
        self.strict = strict
        self.plot_order = plot_order

        self._trackio = None
        self._run = None
        self._lock_handle = None
        self._val_epochs_seen = 0
        self._capturing_val = False
        self._captured_val = {}
        self._fallback_val_sample = None

    def _resolve_store_dir(self, runner) -> Path:
        if self.store_dir is not None:
            return self.store_dir.resolve()
        env_dir = os.environ.get("TRACKIO_DIR")
        if env_dir:
            return Path(env_dir).resolve()
        return (Path(runner.work_dir).resolve().parent / "trackio").resolve()

    def _resolve_interval(self, runner) -> int:
        if self.interval is not None:
            return max(1, int(self.interval))
        for hook in runner.hooks:
            if type(hook).__name__ == "LoggerHook" and getattr(hook, "interval", None):
                return max(1, int(hook.interval))
        return 50

    def _global_batch_size(self, runner) -> int:
        _, world_size = get_dist_info()
        loader = getattr(runner, "_train_dataloader", None)
        per_rank = None
        if isinstance(loader, dict):
            per_rank = loader.get("batch_size", 1)
        elif loader is not None:
            per_rank = getattr(loader, "batch_size", 1)
        return max(1, int(per_rank or 1) * max(1, int(world_size)))

    def _accumulation(self, runner) -> int:
        wrapper = getattr(runner, "optim_wrapper", None)
        if isinstance(wrapper, dict):
            return max(1, int(wrapper.get("accumulative_counts", 1)))
        return max(1, int(getattr(wrapper, "_accumulative_counts", getattr(wrapper, "accumulative_counts", 1)) or 1))

    def _start_session(self, runner):
        if not self.enable or not is_main_process() or self._run is not None:
            return
        store = self._resolve_store_dir(runner)
        try:
            trackio = configure_local_trackio(store, self.plot_order)
        except ImportError as exc:
            if self.strict:
                raise
            runner.logger.warning("Trackio is not installed; disabling TrackioHook (%s).", exc)
            self.enable = False
            return

        work_name = Path(runner.work_dir).name
        name = self.run_name or f"{work_name}-{runner.timestamp}"
        lock_key = hashlib.sha256(f"{self.project}/{name}".encode()).hexdigest()
        lock_path = store / f".{lock_key}.lock"
        lock_file = lock_path.open("a")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock_file.close()
            if self.strict:
                raise
            runner.logger.warning("Trackio run %s/%s is already locked by another process; skipping.", self.project, name)
            return

        model = _unwrap_model(runner.model)
        enabled_heads = [
            task
            for task, attr in (("det", "bbox_head"), ("map", "map_head"), ("occ", "occ_head"))
            if getattr(model, attr, None) is not None
        ]
        batch_size = self._global_batch_size(runner)
        accum = self._accumulation(runner)
        run_cfg = {
            "work_dir": str(runner.work_dir),
            "config": getattr(runner.cfg, "filename", None) or work_name,
            "enabled_heads": ",".join(enabled_heads) or "none",
            "batch_size": batch_size,
            "gradient_accumulation": accum,
            "effective_batch_size": batch_size * accum,
            "score_thr": self.score_thr,
        }
        try:
            self._run = trackio.init(
                project=self.project,
                name=name,
                group=self.group,
                config=run_cfg,
                resume="allow",
                embed=False,
                auto_log_cpu=False,
                auto_log_gpu=False,
                capture_console=False,
            )
            self._trackio = trackio
            self._lock_handle = lock_file
            runner.logger.info("TrackioHook active: project=%s, run=%s, store=%s", self.project, name, store)
        except Exception as exc:
            lock_file.close()
            if self.strict:
                raise
            runner.logger.warning("Failed to initialize TrackioHook (%s); continuing without Trackio.", exc)

    def _close_session(self):
        if self._trackio is not None and self._run is not None:
            try:
                self._trackio.finish()
            except Exception:
                pass
        self._run = None
        self._trackio = None
        if self._lock_handle is not None:
            try:
                fcntl.flock(self._lock_handle, fcntl.LOCK_UN)
                self._lock_handle.close()
            except Exception:
                pass
            self._lock_handle = None

    def before_train(self, runner) -> None:
        self._start_session(runner)

    def after_train(self, runner) -> None:
        self._close_session()

    def before_val(self, runner) -> None:
        if self.log_val_only and self._run is None:
            self._start_session(runner)

    def after_val(self, runner) -> None:
        is_standalone_val = isinstance(runner._train_loop, dict) or runner._train_loop is None
        if self.log_val_only and is_standalone_val:
            self._close_session()

    def after_train_iter(self, runner, batch_idx: int, data_batch=None, outputs=None) -> None:
        if self._run is None or not is_main_process():
            return
        interval = self._resolve_interval(runner)
        should_log = self.every_n_inner_iters(batch_idx, interval) or (
            self.end_of_epoch(runner.train_dataloader, batch_idx)
        )
        if not should_log:
            return
        tag, _ = runner.log_processor.get_log_after_iter(runner, batch_idx, "train")
        metrics, _ = select_trackio_metrics(
            tag,
            self._global_batch_size(runner),
            detailed=self.detailed_metrics,
        )
        if metrics:
            self._run.log(metrics, step=runner.iter + 1)

    def before_val_epoch(self, runner) -> None:
        self._captured_val = {}
        self._fallback_val_sample = None
        self._capturing_val = (
            self._run is not None
            and is_main_process()
            and self.vis_validation
            and bool(self.preview_indices)
            and (self._val_epochs_seen % self.vis_interval == 0)
        )

    def after_val_iter(self, runner, batch_idx: int, data_batch=None, outputs=None) -> None:
        if not self._capturing_val or not outputs:
            return
        wanted = set(self.preview_indices)
        for idx, sample in enumerate(outputs):
            sample_idx = sample.get("sample_idx")
            if self._fallback_val_sample is None:
                self._fallback_val_sample = (
                    sample_idx if sample_idx is not None else 0,
                    _detach_sample_to_cpu(sample),
                    _extract_sample_points(data_batch, idx),
                    extract_multiview_images(data_batch, idx),
                )
            if sample_idx in wanted and sample_idx not in self._captured_val:
                self._captured_val[sample_idx] = (
                    _detach_sample_to_cpu(sample),
                    _extract_sample_points(data_batch, idx),
                    extract_multiview_images(data_batch, idx),
                )

    def _validation_step(self, runner) -> int:
        if isinstance(runner._train_loop, dict) or runner._train_loop is None:
            return 0
        return int(runner.iter)

    def _find_evaluator_metrics(self, runner):
        map_metric = None
        occ_metric = None
        evaluator = getattr(runner, "val_evaluator", None)
        for metric in getattr(evaluator, "metrics", ()) or ():
            name = type(metric).__name__
            if name.endswith("VectorMapMetric") or hasattr(metric, "targets"):
                map_metric = metric
            elif name.endswith("Occ3DMetric") or hasattr(metric, "loader"):
                occ_metric = metric
        return map_metric, occ_metric

    def _occ_class_names(self, runner, occ_metric):
        loader = getattr(occ_metric, "loader", None)
        class_groups = getattr(loader, "class_groups", None)
        if class_groups is None and runner.cfg.get("occ_target") is not None:
            class_groups = runner.cfg.occ_target.get("class_groups")
        num_classes = getattr(occ_metric, "num_classes", 18)
        free_class = getattr(occ_metric, "free_class", 0 if class_groups is not None else 17)
        names, _, _ = resolve_occ_palette(class_groups, num_classes=num_classes, free_class=free_class)
        return names[:-1]  # Exclude trailing 'Unobserved'

    def _fetch_missing_preview(self, runner, sample_idx: int):
        dataset = _unwrap_dataset(runner.val_dataloader.dataset)
        if not 0 <= sample_idx < len(dataset):
            return None
        frame = dataset[sample_idx]
        if frame is None:
            return None
        frame_batch = {"inputs": frame.get("inputs", {})}
        points = _extract_sample_points(frame_batch, 0)
        images_rgb = extract_multiview_images(frame_batch, 0)
        model = _unwrap_model(runner.model)
        was_training = model.training
        try:
            model.eval()
            with torch.inference_mode():
                pred = model.test_step(pseudo_collate([frame]))[0]
        finally:
            if was_training:
                model.train()
        return _detach_sample_to_cpu(pred), points, images_rgb

    def _resolve_det_bounds_and_classes(self, runner, model):
        head = model.bbox_head
        bounds = getattr(head, "bounds", None)
        if bounds is None:
            coder = getattr(head, "bbox_coder", None)
            bounds = getattr(coder, "post_center_range", None)
        if bounds is None:
            bounds = runner.cfg.get("point_cloud_range", (-30.0, -30.0, -1.0, 80.0, 30.0, 5.4))
        bounds = [float(v) for v in (bounds.tolist() if hasattr(bounds, "tolist") else bounds)]
        dataset = _unwrap_dataset(runner.val_dataloader.dataset)
        classes = tuple(dataset.metainfo.get("classes", DETECTION_CLASSES))
        return (bounds[0], bounds[1], bounds[3], bounds[4]), classes

    def _resolve_det_gt(self, runner, sample):
        gt_inst = getattr(sample, "gt_instances_3d", None)
        if gt_inst is not None and hasattr(gt_inst, "bboxes_3d") and len(gt_inst.bboxes_3d) >= 0:
            labels = getattr(gt_inst, "labels_3d", None)
            return gt_inst.bboxes_3d, labels
        eval_ann = sample.get("eval_ann_info")
        if isinstance(eval_ann, dict) and "gt_bboxes_3d" in eval_ann:
            return eval_ann["gt_bboxes_3d"], eval_ann.get("gt_labels_3d")

        dataset = _unwrap_dataset(runner.val_dataloader.dataset)
        sample_idx = sample.get("sample_idx")
        if sample_idx is None or not hasattr(dataset, "get_data_info") or not hasattr(dataset, "parse_ann_info"):
            return None, None
        info = copy.deepcopy(dataset.get_data_info(int(sample_idx)))
        ann = dataset.parse_ann_info(info)
        if not ann or "gt_bboxes_3d" not in ann:
            return None, None
        boxes = ann["gt_bboxes_3d"]
        labels = ann.get("gt_labels_3d")
        if len(boxes):
            lidar2ego = keyframe_lidar2ego(info)
            ego2global = np.asarray(info["ego2global"], dtype=np.float64)
            boxes = ToKeyEgo._boxes(boxes, lidar2ego, ego2global)
        return boxes, labels

    def _resolve_map_bounds_and_gt(self, runner, model, map_metric, sample):
        targets = getattr(map_metric, "targets", None)
        if targets is not None and hasattr(targets, "patch"):
            b = targets.patch.bounds  # (minx, miny, maxx, maxy)
            bounds_xy = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        else:
            pcr = getattr(model.map_head, "point_cloud_range", None)
            if pcr is None:
                pcr = runner.cfg.get("point_cloud_range", (-30.0, -30.0, -1.0, 80.0, 30.0, 5.4))
            pcr = [float(v) for v in (pcr.tolist() if hasattr(pcr, "tolist") else pcr)]
            bounds_xy = (pcr[0], pcr[1], pcr[3], pcr[4])

        gt = sample.get("gt_map_vectors")
        if gt is None and targets is not None:
            res = targets.annotations(sample.metainfo)
            gt = res[0] if isinstance(res, tuple) else res
        return bounds_xy, gt

    def _resolve_occ_payload(self, runner, model, occ_metric, sample):
        loader = getattr(occ_metric, "loader", None)
        if loader is None and runner.cfg.get("occ_target") is not None:
            loader = TRANSFORMS.build(runner.cfg.occ_target)
        gt = sample.get("gt_occ_semantics")
        if gt is None and loader is not None:
            gt = loader.annotations(sample.metainfo)
        pred = getattr(sample, "pred_occ_semantics", sample.get("pred_occ_semantics"))
        if gt is None or pred is None:
            return None
        grid_range = sample.get("occ_grid_range")
        if grid_range is None and loader is not None:
            grid_range = getattr(loader, "output_grid_range", None)
        if grid_range is None:
            grid_range = getattr(model.occ_head, "grid_range", (-10.2, -10.2, -2.0, 30.0, 10.2, 4.4))
        class_groups = getattr(loader, "class_groups", None)
        num_classes = getattr(occ_metric, "num_classes", getattr(model.occ_head, "num_classes", 18))
        free_class = getattr(
            occ_metric, "free_class", getattr(model.occ_head, "free_class", 0 if class_groups is not None else 17)
        )
        return dict(
            occ_gt=gt,
            occ_pred=pred,
            grid_range=grid_range,
            class_groups=class_groups,
            num_classes=num_classes,
            free_class=free_class,
        )

    def _render_and_log_visuals(self, runner, step: int, map_metric, occ_metric):
        model = _unwrap_model(runner.model)
        has_det = getattr(model, "bbox_head", None) is not None
        has_map = getattr(model, "map_head", None) is not None
        has_occ = getattr(model, "occ_head", None) is not None
        if not (has_det or has_map or has_occ):
            return

        is_standalone_val = isinstance(runner._train_loop, dict) or runner._train_loop is None
        stage_label = "Val" if is_standalone_val else f"Epoch {runner.epoch} (iter {step})"
        stage_slug = "val" if is_standalone_val else f"epoch_{runner.epoch}_iter_{step}"
        preview_root = Path(runner.work_dir) / "trackio_previews" / stage_slug if self.save_previews else None

        entries = []
        for idx in self.preview_indices:
            item = self._captured_val.get(idx)
            if item is None:
                try:
                    item = self._fetch_missing_preview(runner, idx)
                except Exception as exc:
                    runner.logger.warning("Could not fetch preview sample %d: %s", idx, exc)
            if item is not None:
                entries.append((idx, *item))
        if not entries and self._fallback_val_sample is not None:
            entries.append(self._fallback_val_sample)

        media_to_log = {}
        with ExitStack() as stack:
            glb_dir = preview_root
            if glb_dir is None and self.vis_3d:
                glb_dir = Path(stack.enter_context(TemporaryDirectory(prefix="drivetasklab-trackio-3d-")))

            for pos, (sample_idx, sample, points, images_rgb) in enumerate(entries):
                suffix = "" if pos == 0 else f"_idx{sample_idx}"
                token = str(sample.get("token", f"idx{sample_idx}"))[:8]
                header_meta = f"{stage_label} · sample #{sample_idx} ({token})"

                occ_payload = self._resolve_occ_payload(runner, model, occ_metric, sample) if has_occ else None
                occ_roi_xy = None
                if occ_payload is not None:
                    gr = occ_payload["grid_range"]
                    occ_roi_xy = (float(gr[0]), float(gr[1]), float(gr[3]), float(gr[4]))

                det_payload = None
                if has_det and hasattr(sample, "pred_instances_3d"):
                    det_bounds, class_names = self._resolve_det_bounds_and_classes(runner, model)
                    gt_boxes, gt_labels = self._resolve_det_gt(runner, sample)
                    pred_inst = sample.pred_instances_3d
                    det_payload = dict(
                        gt_boxes=gt_boxes,
                        gt_labels=gt_labels,
                        pred_boxes=pred_inst.bboxes_3d,
                        pred_labels=getattr(pred_inst, "labels_3d", None),
                        pred_scores=getattr(pred_inst, "scores_3d", None),
                        bounds_xy=det_bounds,
                        class_names=class_names,
                    )
                    if self.vis_bev:
                        out_path = (preview_root / f"detection_bev{suffix}.png") if preview_root else None
                        img = render_detection_bev(
                            **det_payload,
                            points=points,
                            score_thr=self.score_thr,
                            occ_roi_xy=occ_roi_xy,
                            header_meta=header_meta,
                            output_path=out_path,
                        )
                        media_to_log[f"visuals/detection_bev{suffix}"] = self._trackio.Image(
                            img, caption=f"{header_meta} · 3D Detection"
                        )

                map_payload = None
                if has_map and hasattr(sample, "pred_map_vectors"):
                    map_bounds, gt_vectors = self._resolve_map_bounds_and_gt(runner, model, map_metric, sample)
                    map_payload = dict(
                        gt_vectors=gt_vectors,
                        pred_vectors=sample.pred_map_vectors,
                        bounds_xy=map_bounds,
                        map_classes=MAP_CLASSES,
                    )
                    if self.vis_bev:
                        out_path = (preview_root / f"vector_map_bev{suffix}.png") if preview_root else None
                        img = render_vector_map_bev(
                            **map_payload,
                            score_thr=self.score_thr,
                            occ_roi_xy=occ_roi_xy,
                            header_meta=header_meta,
                            output_path=out_path,
                        )
                        media_to_log[f"visuals/vector_map_bev{suffix}"] = self._trackio.Image(
                            img, caption=f"{header_meta} · Vector Map"
                        )

                if self.vis_bev and occ_payload is not None:
                    out_path = (preview_root / f"occupancy_bev{suffix}.png") if preview_root else None
                    img = render_occupancy_bev(
                        **occ_payload,
                        header_meta=header_meta,
                        output_path=out_path,
                    )
                    media_to_log[f"visuals/occupancy_bev{suffix}"] = self._trackio.Image(
                        img, caption=f"{header_meta} · Semantic Occupancy"
                    )

                active_count = sum(p is not None for p in (det_payload, map_payload, occ_payload))
                if self.vis_bev and active_count >= 2:
                    out_path = (preview_root / f"multitask_bev{suffix}.png") if preview_root else None
                    img = render_multitask_bev(
                        detection=det_payload,
                        vector_map=map_payload,
                        occupancy=occ_payload,
                        points=points,
                        score_thr=self.score_thr,
                        header_meta=header_meta,
                        output_path=out_path,
                    )
                    media_to_log[f"visuals/multitask_bev{suffix}"] = self._trackio.Image(
                        img, caption=f"{header_meta} · Multi-Task Overview"
                    )

                if self.vis_camera_proj and images_rgb is not None:
                    cam_out = (preview_root / f"camera_projection{suffix}.png") if preview_root else None
                    cam_img = render_camera_projections(
                        images_rgb=images_rgb,
                        metainfo=sample.metainfo,
                        detection=det_payload,
                        vector_map=map_payload,
                        occupancy=occ_payload,
                        score_thr=self.score_thr,
                        header_meta=header_meta,
                        output_path=cam_out,
                    )
                    if cam_img is not None:
                        media_to_log[f"visuals/camera_projection{suffix}"] = self._trackio.Image(
                            cam_img, caption=f"{header_meta} · 6-Camera 3D Projection"
                        )

                if self.vis_3d and glb_dir is not None:
                    occ_names_3d, occ_colors_3d, free_cls = None, None, 0
                    occ_gt_arr, occ_pr_arr, occ_valid, occ_bounds = None, None, None, None
                    if occ_payload is not None:
                        c_groups = occ_payload.get("class_groups")
                        n_cls = len(c_groups) if c_groups is not None else (occ_payload.get("num_classes") or 18)
                        occ_names_3d, occ_colors_3d, free_cls = resolve_occ_palette(
                            c_groups, num_classes=n_cls, free_class=occ_payload.get("free_class", 0)
                        )
                        occ_gt_arr = np.asarray(
                            occ_payload["occ_gt"].cpu() if hasattr(occ_payload["occ_gt"], "cpu") else occ_payload["occ_gt"]
                        )
                        occ_pr_arr = np.asarray(
                            occ_payload["occ_pred"].cpu() if hasattr(occ_payload["occ_pred"], "cpu") else occ_payload["occ_pred"]
                        )
                        occ_valid = occ_gt_arr != 255
                        occ_bounds = occ_payload["grid_range"]

                    pred_boxes_3d, pred_labels_3d = None, None
                    if det_payload is not None and det_payload["pred_boxes"] is not None:
                        pb = det_payload["pred_boxes"]
                        pl = det_payload["pred_labels"]
                        ps = det_payload["pred_scores"]
                        if ps is not None:
                            keep = (ps.cpu().numpy() if hasattr(ps, "cpu") else np.asarray(ps)) >= self.score_thr
                            pred_boxes_3d = pb[torch.from_numpy(keep).to(pb.tensor.device)]
                            pred_labels_3d = (pl.cpu().numpy() if hasattr(pl, "cpu") else np.asarray(pl))[keep] if pl is not None else None
                        else:
                            pred_boxes_3d, pred_labels_3d = pb, pl

                    pred_vec_3d = None
                    if map_payload is not None and map_payload["pred_vectors"] is not None:
                        pv = map_payload["pred_vectors"]
                        pred_vec_3d = pv[pv.scores >= self.score_thr] if hasattr(pv, "scores") else pv

                    gt_glb = write_multitask_glb(
                        glb_dir / f"ground_truth{suffix}.glb",
                        points=points,
                        boxes=det_payload["gt_boxes"] if det_payload else None,
                        box_labels=det_payload["gt_labels"] if det_payload else None,
                        class_names=det_payload["class_names"] if det_payload else DETECTION_CLASSES,
                        det_bounds_xy=det_payload["bounds_xy"] if det_payload else None,
                        vectors=map_payload["gt_vectors"] if map_payload else None,
                        map_bounds_xy=map_payload["bounds_xy"] if map_payload else None,
                        occ_labels=occ_gt_arr,
                        occ_valid=occ_valid,
                        occ_bounds=occ_bounds,
                        occ_colors=occ_colors_3d,
                        occ_names=occ_names_3d,
                        free_class=free_cls,
                        images_rgb=images_rgb,
                        metainfo=sample.metainfo,
                        sample_token=token,
                    )
                    pr_glb = write_multitask_glb(
                        glb_dir / f"prediction{suffix}.glb",
                        points=points,
                        boxes=pred_boxes_3d,
                        box_labels=pred_labels_3d,
                        class_names=det_payload["class_names"] if det_payload else DETECTION_CLASSES,
                        det_bounds_xy=det_payload["bounds_xy"] if det_payload else None,
                        vectors=pred_vec_3d,
                        map_bounds_xy=map_payload["bounds_xy"] if map_payload else None,
                        occ_labels=occ_pr_arr,
                        occ_valid=occ_valid,
                        occ_bounds=occ_bounds,
                        occ_colors=occ_colors_3d,
                        occ_names=occ_names_3d,
                        free_class=free_cls,
                        images_rgb=images_rgb,
                        metainfo=sample.metainfo,
                        sample_token=token,
                    )
                    media_to_log[f"visuals/ground_truth_3d{suffix}"] = self._trackio.Object3D(
                        gt_glb, caption=f"{header_meta} · Ground Truth 3D + Cameras"
                    )
                    media_to_log[f"visuals/prediction_3d{suffix}"] = self._trackio.Object3D(
                        pr_glb, caption=f"{header_meta} · Prediction 3D + Cameras"
                    )

            if media_to_log:
                self._run.log(media_to_log, step=step)

    def after_val_epoch(self, runner, metrics=None) -> None:
        self._val_epochs_seen += 1
        if self._run is None or not is_main_process():
            self._capturing_val = False
            self._captured_val.clear()
            self._fallback_val_sample = None
            return

        step = self._validation_step(runner)
        map_metric, occ_metric = self._find_evaluator_metrics(runner)
        occ_names = self._occ_class_names(runner, occ_metric) if (occ_metric or runner.cfg.get("occ_target")) else None

        if metrics:
            selected, _ = select_trackio_metrics(
                metrics,
                self._global_batch_size(runner),
                detailed=self.detailed_metrics,
                occ_class_names=occ_names,
            )
            if selected:
                self._run.log(selected, step=step)

        if self._capturing_val:
            try:
                self._render_and_log_visuals(runner, step, map_metric, occ_metric)
            except Exception as exc:
                if self.strict:
                    raise
                runner.logger.warning("TrackioHook visualization skipped due to error: %s", exc)
            finally:
                self._capturing_val = False
                self._captured_val.clear()
                self._fallback_val_sample = None
