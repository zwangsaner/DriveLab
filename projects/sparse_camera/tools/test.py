"""Evaluate a sparse camera perception checkpoint with MMEngine."""

import argparse

from projects.sparse_camera.engine.task_runner import SparseTaskRunner
from projects.sparse_camera.tools.runner_cli import add_runtime_args, load_runner_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Evaluation config or saved experiment config")
    parser.add_argument("checkpoint", nargs="?", help="Checkpoint to evaluate (defaults to config load_from)")
    add_runtime_args(parser)
    parser.add_argument("--split", choices=("test", "val"), default="test", help="Evaluation split")
    args = parser.parse_args(argv)
    cfg = load_runner_config(args)
    cfg.load_from = args.checkpoint or cfg.get("load_from")
    if not cfg.load_from:
        parser.error("Pass a checkpoint or set load_from in the config")
    cfg.resume = False
    # Model parameters and initial locations are all included in the checkpoint.
    cfg.model.backbone_weights = None
    for name in ("bbox_head", "occ_head"):
        if cfg.model.get(name) is not None:
            cfg.model[name].prior_path = None
    runner = SparseTaskRunner.from_cfg(cfg)
    if args.split == "val":
        runner.val()
    else:
        runner.test()


if __name__ == "__main__":
    main()
