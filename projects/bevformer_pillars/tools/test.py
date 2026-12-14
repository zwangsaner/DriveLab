"""Evaluate a BEV perception checkpoint with MMEngine."""

import argparse

from projects.bevformer_pillars.engine.task_runner import BEVTaskRunner
from projects.bevformer_pillars.tools.runner_cli import add_runtime_args, load_runner_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Evaluation config or saved experiment config")
    parser.add_argument("checkpoint", nargs="?", help="Checkpoint to evaluate (defaults to config load_from)")
    add_runtime_args(parser)
    parser.add_argument("--split", choices=("test", "val"), default="test", help="Evaluation split")
    parser.add_argument("--show", action="store_true", help="Show predictions with the configured visualization hook")
    parser.add_argument("--show-dir", help="Save predictions under work_dir/timestamp/show_dir")
    parser.add_argument("--score-thr", type=float, default=0.1, help="Box score threshold for visualization")
    parser.add_argument(
        "--task",
        choices=("mono_det", "multi-view_det", "lidar_det", "lidar_seg", "multi-modality_det"),
        help="Visualization task",
    )
    parser.add_argument("--wait-time", type=float, default=2, help="Seconds to display each result")
    parser.add_argument("--tta", action="store_true", help="Enable the configured test-time augmentation")
    args = parser.parse_args(argv)
    if args.split == "val" and (args.tta or args.show_dir):
        parser.error("--tta and --show-dir require --split test")
    cfg = load_runner_config(args)
    cfg.load_from = args.checkpoint or cfg.get("load_from")
    if not cfg.load_from:
        parser.error("Pass a checkpoint or set load_from in the config")
    # A saved training config can carry optimizer resume settings.
    cfg.resume = (args.cfg_options or {}).get("resume", False)

    if args.show or args.show_dir:
        hook = (cfg.get("default_hooks") or {}).get("visualization")
        if hook is None:
            parser.error("--show and --show-dir require default_hooks.visualization in the config")
        if args.task is None:
            parser.error("--show and --show-dir require --task")
        hook.update(draw=True, vis_task=args.task, score_thr=args.score_thr)
        if args.show:
            hook.update(show=True, wait_time=args.wait_time)
        if args.show_dir:
            hook.test_out_dir = args.show_dir

    runner = BEVTaskRunner.from_cfg(cfg, tta=args.tta)
    if args.split == "val":
        runner.val()
    else:
        runner.test()


if __name__ == "__main__":
    main()
