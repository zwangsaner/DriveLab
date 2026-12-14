"""Native MMEngine TrackioHook with structured metrics and per-task BEV visualizations."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from mmengine.dist import all_gather_object, broadcast_object_list, get_dist_info, is_main_process
from mmengine.fileio import get, join_path
from mmengine.hooks import Hook
from mmengine.registry import TRANSFORMS

from drivelab.engine.tracking import DEFAULT_PLOT_ORDER, configure_local_trackio, select_trackio_metrics
from drivelab.geometry.frames import boxes_to_ego, keyframe_lidar2ego
from drivelab.visualization.bev_vis import (
    DETECTION_CLASSES,
    MAP_CLASSES,
    render_detection_bev,
    render_multitask_bev,
    render_occupancy_bev,
    render_vector_map_bev,
    resolve_occ_palette,
)
from drivelab.visualization.vis_3d_cam import (
    extract_multiview_images,
    render_camera_projections,
    write_preview_scenes,
)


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
    # BaseDataElement.cpu() skips non-tensor fields such as LiDARInstance3DBoxes.
    return sample.to("cpu") if hasattr(sample, "to") else copy.deepcopy(sample)


def _load_preview_points(dataset, sample):
    """Load a nuScenes keyframe for the viewer only, in the same frame as the results."""
    info = dataset.get_data_info(int(sample.get("sample_idx"))) if hasattr(dataset, "get_data_info") else {}
    if sample.get("token") and info.get("token") and sample.token != info["token"]:
        raise ValueError("LiDAR keyframe and preview tokens differ")
    lidar = info.get("lidar_points") or sample.get("lidar_points") or {}
    path = info.get("lidar_path") or sample.get("lidar_path")
    if not path:
        # Camera-only MMDetection3D datasets leave the raw basename in lidar_points.
        path = lidar.get("lidar_path")
        if not path:
            return None
        path = join_path(getattr(dataset, "data_prefix", {}).get("pts", ""), path)
    width = int(lidar.get("num_pts_feats", 5))
    if width < 3:
        raise ValueError(f"Invalid LiDAR feature count {width}")
    raw = get(path, backend_args=getattr(dataset, "backend_args", None))
    xyz = np.frombuffer(raw, dtype="<f4").reshape(-1, width)[:, :3]
    meta = sample.metainfo
    pose = np.eye(4)
    if meta.get("bev_frame") == "ego" or "bev2ego" in meta:
        lidar2ego = keyframe_lidar2ego(meta if "lidar2ego" in meta else info)
        pose = np.linalg.solve(meta.get("bev2ego", np.eye(4)), lidar2ego)
    pose = (np.asarray(meta.get("lidar_aug_matrix", np.eye(4))) @ pose).astype(np.float32)
    return xyz @ pose[:3, :3].T + pose[:3, 3]


def _gather_previews(captured):
    """Send one copy of each selected validation output to rank zero."""
    rank, world_size = get_dist_info()
    if world_size == 1:
        return

    # Only exchange indices collectively. A full camera/point-cloud batch can
    # be large, and distributed samplers may pad with duplicate samples.
    owners = {}
    for source, indices in enumerate(all_gather_object(tuple(captured))):
        for index in indices:
            owners.setdefault(index, source)
    for index, source in owners.items():
        if source == 0:
            continue
        if rank == source:
            torch.distributed.send_object_list([captured.pop(index)], dst=0)
        elif rank == 0:
            item = [None]
            torch.distributed.recv_object_list(item, src=source)
            captured[index] = item[0]


class TrackioHook(Hook):
    """Log scalars and fixed validation samples using the current validation pass.

    By default, preview_count samples span the validation dataset. Explicit
    preview_indices override the count and determine the display order.
    """

    priority = "VERY_LOW"
    default_project = "drivelab"
    default_occ_classes = 18
    default_free_class = 17
    show_lidar = False

    def __init__(
        self,
        enable=True,
        project=None,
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
        preview_indices=None,
        score_thr=0.25,
        save_previews=True,
        log_val_only=False,
        strict=False,
        plot_order=DEFAULT_PLOT_ORDER,
        preview_count=10,
        vis_det_map_3d=True,
    ):
        self.enable = enable
        self.project = self.default_project if project is None else project
        self.run_name = run_name
        self.group = group
        self.store_dir = Path(store_dir) if store_dir is not None else None
        self.interval = interval
        self.detailed_metrics = detailed_metrics
        self.vis_validation = vis_validation
        self.vis_bev = vis_bev
        self.vis_camera_proj = vis_camera_proj
        self.vis_3d = vis_3d
        self.vis_det_map_3d = vis_det_map_3d
        self.vis_interval = max(1, int(vis_interval))
        self.preview_count = int(preview_count)
        if self.preview_count < 0:
            raise ValueError("preview_count must be non-negative.")
        if isinstance(preview_indices, int):
            preview_indices = (preview_indices,)
        self.preview_indices = None if preview_indices is None else tuple(dict.fromkeys(map(int, preview_indices)))
        self.score_thr = float(score_thr)
        self.save_previews = save_previews
        self.log_val_only = log_val_only
        self.strict = strict
        self.plot_order = plot_order

        self._trackio = None
        self._run = None
        self._lock_handle = None
        self._val_epochs_seen = 0
        self._val_indices = ()
        self._captured_val = {}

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
            runner.logger.warning(
                "Trackio run %s/%s is already locked by another process; skipping.", self.project, name
            )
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

    def _select_val_indices(self, runner):
        if self.vis_camera_proj and not (self.vis_bev or self.vis_3d):
            model = _unwrap_model(runner.model)
            if all(getattr(model, name, None) is None for name in ("bbox_head", "map_head")):
                return ()
        if self.preview_indices is not None:
            return self.preview_indices
        if not self.preview_count:
            return ()
        size = len(runner.val_dataloader.dataset)
        return tuple(np.linspace(0, size - 1, min(size, self.preview_count), dtype=int).tolist())

    def before_val_epoch(self, runner) -> None:
        self._captured_val.clear()
        # Only the main process owns a Trackio session. Share its decision even
        # when the run could not start so all ranks enter the same collectives.
        selection = [()]
        if (
            self.enable
            and self._run is not None
            and self.vis_validation
            and (self.vis_bev or self.vis_camera_proj or self.vis_3d)
            and self._val_epochs_seen % self.vis_interval == 0
        ):
            selection[0] = self._select_val_indices(runner)
        broadcast_object_list(selection)
        self._val_indices = selection[0]

    def after_val_iter(self, runner, batch_idx: int, data_batch=None, outputs=None) -> None:
        if not self._val_indices or not outputs:
            return
        capture_points = (self.show_lidar and (self.vis_bev or self.vis_3d)) or (self.vis_3d and self.vis_det_map_3d)
        for idx, sample in enumerate(outputs):
            sample_idx = sample.get("sample_idx")
            if sample_idx is None:
                continue
            try:
                sample_idx = int(sample_idx)
                if sample_idx not in self._val_indices or sample_idx in self._captured_val:
                    continue
                has_scene = hasattr(sample, "pred_instances_3d") or hasattr(sample, "pred_map_vectors")
                self._captured_val[sample_idx] = (
                    _detach_sample_to_cpu(sample),
                    _extract_sample_points(data_batch, idx) if has_scene and capture_points else None,
                    extract_multiview_images(data_batch, idx)
                    if has_scene and (self.vis_camera_proj or self.vis_3d)
                    else None,
                )
            except Exception as exc:
                if self.strict:
                    raise
                runner.logger.warning("TrackioHook could not capture sample %s: %s", sample_idx, exc)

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
        num_classes = getattr(occ_metric, "num_classes", self.default_occ_classes)
        free_class = getattr(occ_metric, "free_class", 0 if class_groups is not None else self.default_free_class)
        names, _, _ = resolve_occ_palette(class_groups, num_classes=num_classes, free_class=free_class)
        return names[:-1]  # Exclude trailing 'Unobserved'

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
        if gt_inst is not None and hasattr(gt_inst, "bboxes_3d"):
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
            boxes = boxes_to_ego(boxes, lidar2ego, ego2global)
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
        num_classes = getattr(
            occ_metric, "num_classes", getattr(model.occ_head, "num_classes", self.default_occ_classes)
        )
        free_class = getattr(
            occ_metric,
            "free_class",
            getattr(model.occ_head, "free_class", 0 if class_groups is not None else self.default_free_class),
        )
        return dict(
            occ_gt=gt,
            occ_pred=pred,
            grid_range=grid_range,
            class_groups=class_groups,
            num_classes=num_classes,
            free_class=free_class,
        )

    def occupancy_caption(self, model, sample):
        return ""

    def _render_preview(self, runner, capture, map_metric, occ_metric, preview_root, suffix, stage_label):
        model = _unwrap_model(runner.model)
        has_det = getattr(model, "bbox_head", None) is not None
        has_map = getattr(model, "map_head", None) is not None
        has_occ = (self.vis_bev or self.vis_3d) and getattr(model, "occ_head", None) is not None
        if not (has_det or has_map or has_occ):
            return {}

        sample, points, images_rgb = capture
        sample_idx = sample.get("sample_idx")
        media_to_log = {}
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
                out_path = preview_root / f"detection_bev{suffix}.png"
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
                out_path = preview_root / f"vector_map_bev{suffix}.png"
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
            out_path = preview_root / f"occupancy_bev{suffix}.png"
            img = render_occupancy_bev(
                **occ_payload,
                active_blocks_info=self.occupancy_caption(model, sample),
                header_meta=header_meta,
                output_path=out_path,
            )
            media_to_log[f"visuals/occupancy_bev{suffix}"] = self._trackio.Image(
                img, caption=f"{header_meta} · Semantic Occupancy"
            )

        if self.vis_bev and det_payload is not None and map_payload is not None:
            out_path = preview_root / f"multitask_bev{suffix}.png"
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
                img, caption=f"{header_meta} · 3D detection + vector map"
            )

        if self.vis_camera_proj and images_rgb is not None and (det_payload is not None or map_payload is not None):
            cam_out = preview_root / f"camera_projection{suffix}.png"
            cam_img = render_camera_projections(
                images_rgb=images_rgb,
                metainfo=sample.metainfo,
                detection=det_payload,
                vector_map=map_payload,
                score_thr=self.score_thr,
                header_meta=header_meta,
                output_path=cam_out,
            )
            if cam_img is not None:
                media_to_log[f"visuals/camera_projection{suffix}"] = self._trackio.Image(
                    cam_img, caption=f"{header_meta} · 6-Camera 3D Projection"
                )

        if self.vis_3d:
            scene_points = points
            if self.vis_det_map_3d and scene_points is None and (det_payload is not None or map_payload is not None):
                try:
                    scene_points = _load_preview_points(_unwrap_dataset(runner.val_dataloader.dataset), sample)
                except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
                    runner.logger.warning("TrackioHook preview %s has no LiDAR cloud: %s", sample_idx, exc)
            paths = write_preview_scenes(
                preview_root,
                detection=det_payload,
                vector_map=map_payload,
                occupancy=occ_payload,
                points=points,
                det_map_points=scene_points,
                vis_det_map_3d=self.vis_det_map_3d,
                images_rgb=images_rgb,
                metainfo=sample.metainfo,
                sample_token=token,
                score_thr=self.score_thr,
                suffix=suffix,
                header_meta=header_meta,
            )
            voxels = paths.pop("occupancy_voxels", None)
            if voxels is not None:
                media_to_log[f"visuals/occupancy_voxels{suffix}"] = self._trackio.Image(
                    voxels, caption=f"{header_meta} · Semantic occupancy in 3D"
                )
            for name, path in paths.items():
                title = name.replace("_", " ").title()
                if name.startswith("det_map_"):
                    title = name.removeprefix("det_map_").replace("_", " ").title()
                    tasks = []
                    if det_payload is not None:
                        tasks.append("3D detection")
                    if map_payload is not None:
                        tasks.append("vector map")
                    if scene_points is not None and len(scene_points):
                        tasks.append("LiDAR")
                    title += " · " + " + ".join(tasks)
                media_to_log[f"visuals/{name}_3d{suffix}"] = self._trackio.Object3D(
                    path, caption=f"{header_meta} · {title}"
                )

        return media_to_log

    def _render_and_log_visuals(self, runner, step: int, map_metric, occ_metric):
        standalone = isinstance(runner._train_loop, dict) or runner._train_loop is None
        stage_label = "Val" if standalone else f"Epoch {runner.epoch} (iter {step})"
        stage_slug = "val" if standalone else f"epoch_{runner.epoch}_iter_{step}"
        preview_root = Path(runner.work_dir) / "trackio_previews" / stage_slug
        # Stage media on disk until Trackio copies it, even when previews are
        # disabled, so a ten-sample log does not hold 50 decoded images in RAM.
        directory = nullcontext(preview_root) if self.save_previews else TemporaryDirectory(prefix="drivelab-trackio-")
        with directory as root:
            media = {}
            for pos, sample_idx in enumerate(self._val_indices):
                capture = self._captured_val.pop(sample_idx, None)
                if capture is None:
                    runner.logger.warning("TrackioHook did not receive validation sample %d", sample_idx)
                    continue
                # Keep the same key for each sample even if an earlier one failed.
                suffix = "" if pos == 0 else f"_idx{sample_idx}"
                try:
                    media.update(
                        self._render_preview(runner, capture, map_metric, occ_metric, Path(root), suffix, stage_label)
                    )
                except Exception as exc:
                    if self.strict:
                        raise
                    runner.logger.warning("TrackioHook could not render sample %d: %s", sample_idx, exc)
            if media:
                self._run.log(media, step=step)

    def after_val_epoch(self, runner, metrics=None) -> None:
        self._val_epochs_seen += 1
        try:
            if self._val_indices:
                _gather_previews(self._captured_val)
            if self._run is None or not is_main_process():
                return

            step = self._validation_step(runner)
            map_metric, occ_metric = self._find_evaluator_metrics(runner)
            occ_names = (
                self._occ_class_names(runner, occ_metric) if (occ_metric or runner.cfg.get("occ_target")) else None
            )

            if metrics:
                selected, _ = select_trackio_metrics(
                    metrics,
                    self._global_batch_size(runner),
                    detailed=self.detailed_metrics,
                    occ_class_names=occ_names,
                )
                if selected:
                    self._run.log(selected, step=step)

            if self._val_indices:
                try:
                    self._render_and_log_visuals(runner, step, map_metric, occ_metric)
                except Exception as exc:
                    if self.strict:
                        raise
                    runner.logger.warning("TrackioHook could not log validation previews: %s", exc)
        finally:
            self._val_indices = ()
            self._captured_val.clear()
