"""Train the sparse camera perception model with MMEngine."""

import argparse
import logging

from mmengine.logging import print_log

from projects.sparse_camera.engine.task_runner import SparseTaskRunner, _component_name
from projects.sparse_camera.tools.runner_cli import add_runtime_args, load_runner_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Training config or saved experiment config")
    add_runtime_args(parser)
    parser.add_argument("--amp", action="store_true", help="Enable automatic mixed precision")
    parser.add_argument(
        "--sync_bn",
        choices=("none", "torch", "mmcv"),
        default="none",
        help="SyncBatchNorm implementation",
    )
    parser.add_argument("--auto-scale-lr", action="store_true", help="Scale the learning rate by batch size")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        metavar="CHECKPOINT",
        help="Resume from a checkpoint or from the latest checkpoint in the work directory",
    )
    args = parser.parse_args(argv)
    cfg = load_runner_config(args)

    if args.amp:
        wrapper = cfg.optim_wrapper
        wrapper.setdefault("type", "OptimWrapper")
        wrapper_type = _component_name(wrapper)
        if wrapper_type == "AmpOptimWrapper":
            print_log("AMP training is already enabled in your config.", logger="current", level=logging.WARNING)
        elif wrapper_type == "OptimWrapper":
            wrapper.update(type="AmpOptimWrapper", loss_scale="dynamic")
        else:
            raise ValueError(f"--amp requires an OptimWrapper, got {wrapper_type}.")

    if args.sync_bn != "none":
        cfg.sync_bn = args.sync_bn
    if args.auto_scale_lr:
        scaling = cfg.get("auto_scale_lr")
        if scaling is None or "enable" not in scaling or "base_batch_size" not in scaling:
            raise RuntimeError("--auto-scale-lr requires auto_scale_lr.enable and auto_scale_lr.base_batch_size.")
        scaling.enable = True
    if args.resume is not None:
        cfg.resume = True
        cfg.load_from = None if args.resume == "auto" else args.resume

    SparseTaskRunner.from_cfg(cfg).train()


if __name__ == "__main__":
    main()
