"""Evaluate a BEV perception checkpoint with MMEngine."""

from drivelab.engine.runner_cli import evaluate
from projects.bevformer_pillars.engine.task_runner import BEVTaskRunner


def _add_visualization_args(parser):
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


def _prepare(parser, args, cfg):
    if args.split == "val" and (args.tta or args.show_dir):
        parser.error("--tta and --show-dir require --split test")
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

    return {"tta": args.tta}


def main(argv=None):
    return evaluate(
        BEVTaskRunner,
        argv,
        project="bevformer_pillars",
        description=__doc__,
        add_options=_add_visualization_args,
        prepare=_prepare,
    )


if __name__ == "__main__":
    main()
