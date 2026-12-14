# /// script
# requires-python = ">=3.12"
# dependencies = ["trackio==0.45.1"]
# ///
"""Launch the local Trackio dashboard or mirror MMEngine's scalar log to a Trackio run."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_PLOT_ORDER = "train/*,val/*,aux/*,val_det/*,val_map/*,val_occ/*,optim/*,perf/*"

VALIDATION_METRICS = {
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
BEV_IMAGE_FILES = {
    "visuals/camera_projection": "camera_projection.png",
    "visuals/detection_bev": "detection_bev.png",
    "visuals/vector_map_bev": "vector_map_bev.png",
    "visuals/occupancy_bev": "occupancy_bev.png",
    "visuals/multitask_bev": "multitask_bev.png",
}
SCENE_FILES = {
    "visuals/ground_truth_3d": "ground_truth.glb",
    "visuals/prediction_3d": "prediction.glb",
}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def select_metrics(row, batch_size, *, detailed=False, occ_class_names=None):
    scalars = {key.removeprefix("train/").removeprefix("val/"): value for key, value in row.items()}
    if any(key in scalars for key in (*VALIDATION_METRICS, *VALIDATION_DETAILED_METRICS)):
        metrics = {name: scalars[key] for key, name in VALIDATION_METRICS.items() if _finite(scalars.get(key))}
        if detailed:
            metrics.update(
                {name: scalars[key] for key, name in VALIDATION_DETAILED_METRICS.items() if _finite(scalars.get(key))}
            )
            for key, value in scalars.items():
                if key.startswith("occ/IoU/") and _finite(value):
                    suffix = key.removeprefix("occ/IoU/")
                    if suffix.isdigit():
                        idx = int(suffix)
                        label = (
                            _slug(occ_class_names[idx])
                            if occ_class_names and 0 <= idx < len(occ_class_names)
                            else f"class_{idx}"
                        )
                        metrics[f"val_occ/{label}_IoU"] = value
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
        metrics["train/total_loss"] = scalars["loss"]
    metrics.update(
        {name: scalars[key] for key, name in AUXILIARY_TRAINING_METRICS.items() if _finite(scalars.get(key))}
    )
    for key in ("lr", "grad_norm"):
        if _finite(scalars.get(key)):
            metrics[f"optim/{key}"] = scalars[key]
    seconds = scalars.get("time")
    if _finite(seconds) and seconds > 0:
        metrics["perf/samples_per_s"] = batch_size / seconds
        if detailed:
            metrics["perf/iter_time_s"] = seconds
    if detailed and _finite(scalars.get("data_time")):
        metrics["perf/data_time_s"] = scalars["data_time"]
    memory = scalars.get("memory")
    if _finite(memory):
        metrics["perf/gpu_peak_gib"] = memory / 1024
    return metrics, False


def _read_rows(path, follow):
    with path.open(encoding="utf-8") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line or (follow and not line.endswith("\n")):
                if not follow:
                    return
                stream.seek(position)
                time.sleep(2)
                continue
            if line.strip():
                yield json.loads(line)


def _preview(args, index):
    config = args.preview_config
    name = f"{args.preview_unit}_{index}"
    checkpoint = config.parent / f"{name}.pth"
    if not checkpoint.is_file():
        return None
    output = config.parent / "3d_previews" / name
    if any(not (output / filename).is_file() for filename in SCENE_FILES.values()):
        model_python = args.model_python
        if model_python.parent != Path("."):
            model_python = model_python.absolute()
        subprocess.run(
            [
                model_python,
                "-m",
                "projects.bevformer_pillars.tools.render_panobench",
                config.absolute(),
                checkpoint.absolute(),
                output.absolute(),
                "--object3d",
                "--index",
                str(args.preview_index),
            ],
            cwd=Path(__file__).resolve().parents[3],
            check=True,
        )
    return output


def _scene_media(trackio, directory, caption, keys):
    media = {}
    for key in keys:
        if key in BEV_IMAGE_FILES:
            path = directory / BEV_IMAGE_FILES[key]
            if path.is_file():
                media[key] = trackio.Image(str(path), caption=f"{caption} · {path.stem}")
        elif key in SCENE_FILES:
            path = directory / SCENE_FILES[key]
            if path.is_file():
                media[key] = trackio.Object3D(path, caption=f"{caption} · {path.stem}")
    return media


def _start_run(trackio, args, config=None):
    return trackio.init(
        project=args.project,
        name=args.name,
        config=config,
        resume="allow",
        embed=False,
        auto_log_cpu=False,
        auto_log_gpu=False,
        capture_console=False,
    )


def _mirror(trackio, args):
    from trackio.sqlite_storage import SQLiteStorage

    # One reader per run. The committed SQLite metrics are the resume cursor.
    lock_key = hashlib.sha256(f"{args.project}/{args.name}".encode()).hexdigest()
    with (args.store / f".{lock_key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = _start_run(
            trackio,
            args,
            config={
                "batch_size": args.batch_size,
                "gradient_accumulation": args.accumulation,
                "effective_batch_size": args.batch_size * args.accumulation,
            },
        )
        try:
            logged = {
                (row["step"], key)
                for row in SQLiteStorage.get_logs(args.project, run_id=run.id)
                for key in row
                if "/" in key
            }
            all_media_keys = (*BEV_IMAGE_FILES, *SCENE_FILES)
            train_step = 0
            for row in _read_rows(args.scalars, args.follow):
                metrics, validation = select_metrics(row, args.batch_size, detailed=args.detailed)
                step = row["step"]
                validation_index = step
                if validation:
                    if args.iters_per_epoch:
                        step *= args.iters_per_epoch
                    step = max(step, train_step)
                else:
                    train_step = max(step, train_step)
                pending = {key: value for key, value in metrics.items() if (step, key) not in logged}
                if pending:
                    run.log(pending, step=step)
                    logged.update((step, key) for key in pending)
                media_keys = [key for key in all_media_keys if (step, key) not in logged]
                if validation and args.preview_config and media_keys:
                    caption = f"{args.preview_unit.title()} {validation_index}"
                    try:
                        directory = _preview(args, validation_index)
                        media = _scene_media(trackio, directory, caption, media_keys) if directory else {}
                    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                        print(f"Could not render the {caption} preview: {exc}", file=sys.stderr)
                    else:
                        if media:
                            run.log(media, step=step)
                            logged.update((step, key) for key in media)
        finally:
            trackio.finish()


def _interrupt(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path("work_dirs/trackio"))
    parser.add_argument("--project", default="panobench-nuscenes-02m")
    commands = parser.add_subparsers(dest="command", required=True)
    mirror = commands.add_parser("metrics", help="Import or follow an MMEngine scalars.json file")
    mirror.add_argument("scalars", type=Path)
    mirror.add_argument("--name", required=True)
    mirror.add_argument("--batch-size", type=int, required=True, help="Global batch size per dataloader iteration")
    mirror.add_argument("--accumulation", type=int, default=1)
    mirror.add_argument("--iters-per-epoch", type=int, help="Align epoch-numbered validation rows to training steps")
    mirror.add_argument("--follow", action="store_true")
    mirror.add_argument("--detailed", action="store_true", help="Include detailed per-task and per-class metrics")
    mirror.add_argument("--preview-config", type=Path, help="Saved training config beside the checkpoints")
    mirror.add_argument(
        "--preview-unit",
        choices=("epoch", "iter"),
        default="epoch",
        help="Checkpoint interval unit used by the training loop",
    )
    mirror.add_argument("--model-python", type=Path, default=Path(".venv/bin/python"))
    mirror.add_argument("--preview-index", type=int, default=0)
    show = commands.add_parser("show", help="Launch the dashboard on localhost")
    show.add_argument("--port", type=int, default=7864)
    media = commands.add_parser("image", help="Add a BEV preview to a named run")
    media.add_argument("image", type=Path)
    media.add_argument("--name", required=True)
    media.add_argument("--caption", required=True)
    scene = commands.add_parser("scene", help="Add reference/prediction GLBs and BEV previews to a named run")
    scene.add_argument("directory", type=Path)
    scene.add_argument("--name", required=True)
    scene.add_argument("--caption", required=True)
    args = parser.parse_args()

    args.store = args.store.resolve()
    args.store.mkdir(parents=True, exist_ok=True)
    os.environ["TRACKIO_DIR"] = str(args.store)
    os.environ["TRACKIO_STORAGE_MODE"] = "sqlite"
    for setting in ("SPACE_ID", "SERVER_URL", "DATASET_ID", "BUCKET_ID", "WEBHOOK_URL"):
        os.environ.pop(f"TRACKIO_{setting}", None)
    import trackio

    signal.signal(signal.SIGTERM, _interrupt)
    if args.command == "show":
        os.environ.setdefault("TRACKIO_PLOT_ORDER", DEFAULT_PLOT_ORDER)
        trackio.show(
            project=args.project,
            host="127.0.0.1",
            server_port=args.port,
            share=False,
            open_browser=False,
            block_thread=True,
        )
    elif args.command in ("image", "scene"):
        run = _start_run(trackio, args)
        try:
            if args.command == "scene":
                media = _scene_media(trackio, args.directory, args.caption, (*BEV_IMAGE_FILES, *SCENE_FILES))
            else:
                media = {"visuals/BEV": trackio.Image(str(args.image), caption=args.caption)}
            run.log(media, step=0)
        finally:
            trackio.finish()
    else:
        if min(args.batch_size, args.accumulation, args.iters_per_epoch or 1) < 1:
            parser.error("Batch size, accumulation, and iterations per epoch must be positive.")
        try:
            _mirror(trackio, args)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
