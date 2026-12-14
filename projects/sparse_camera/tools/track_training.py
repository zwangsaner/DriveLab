# /// script
# requires-python = ">=3.12"
# dependencies = ["trackio==0.45.1"]
# ///
"""Launch the local Trackio dashboard or import an MMEngine scalars.json file for Sparse Camera."""

import argparse
import fcntl
import hashlib
import json
import signal
import time
from pathlib import Path

from drivelab.engine.tracking import (
    DEFAULT_PLOT_ORDER,
    configure_local_trackio,
    select_trackio_metrics,
)

BEV_IMAGE_FILES = {
    "visuals/camera_projection": "camera_projection.png",
    "visuals/detection_bev": "detection_bev.png",
    "visuals/vector_map_bev": "vector_map_bev.png",
    "visuals/occupancy_bev": "occupancy_bev.png",
    "visuals/occupancy_voxels": "occupancy_voxels.png",
    "visuals/multitask_bev": "multitask_bev.png",
}
SCENE_FILES = {
    "visuals/det_map_ground_truth_3d": "det_map_ground_truth.glb",
    "visuals/det_map_prediction_3d": "det_map_prediction.glb",
    "visuals/ground_truth_3d": "ground_truth.glb",
    "visuals/prediction_3d": "prediction.glb",
    "visuals/occupancy_ground_truth_3d": "occupancy_ground_truth.glb",
    "visuals/occupancy_prediction_3d": "occupancy_prediction.glb",
}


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
            train_step = 0
            for row in _read_rows(args.scalars, args.follow):
                metrics, validation = select_trackio_metrics(row, args.batch_size, detailed=args.detailed)
                step = row["step"]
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
        finally:
            trackio.finish()


def _interrupt(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=Path("work_dirs/trackio"))
    parser.add_argument("--project", default="sparse-camera")
    commands = parser.add_subparsers(dest="command", required=True)
    mirror = commands.add_parser("metrics", help="Import or follow an MMEngine scalars.json file")
    mirror.add_argument("scalars", type=Path)
    mirror.add_argument("--name", required=True)
    mirror.add_argument("--batch-size", type=int, required=True)
    mirror.add_argument("--accumulation", type=int, default=1)
    mirror.add_argument("--iters-per-epoch", type=int)
    mirror.add_argument("--follow", action="store_true")
    mirror.add_argument("--detailed", action="store_true", default=True)
    show = commands.add_parser("show", help="Launch the Trackio dashboard on localhost")
    show.add_argument("--port", type=int, default=7864)
    previews = commands.add_parser("previews", help="Attach a directory of per-task BEV PNGs to a named run")
    previews.add_argument("directory", type=Path)
    previews.add_argument("--name", required=True)
    previews.add_argument("--caption", required=True)
    previews.add_argument("--step", type=int, default=0)
    args = parser.parse_args()

    trackio = configure_local_trackio(args.store, DEFAULT_PLOT_ORDER)
    signal.signal(signal.SIGTERM, _interrupt)
    if args.command == "show":
        trackio.show(
            project=args.project,
            host="127.0.0.1",
            server_port=args.port,
            share=False,
            open_browser=False,
            block_thread=True,
        )
    elif args.command == "previews":
        run = _start_run(trackio, args)
        try:
            media = {
                key: trackio.Image(str(args.directory / filename), caption=f"{args.caption} · {Path(filename).stem}")
                for key, filename in BEV_IMAGE_FILES.items()
                if (args.directory / filename).is_file()
            }
            media.update(
                {
                    key: trackio.Object3D(args.directory / filename, caption=f"{args.caption} · {Path(filename).stem}")
                    for key, filename in SCENE_FILES.items()
                    if (args.directory / filename).is_file()
                }
            )
            if media:
                run.log(media, step=args.step)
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
