"""Metric names and local Trackio storage shared by hooks and offline importers."""

import math
import os
import re
import sys
from pathlib import Path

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
        key in VALIDATION_DETAILED_METRICS or key.startswith(("NuScenes metric/", "map/", "occ/"))
        for key in scalars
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
