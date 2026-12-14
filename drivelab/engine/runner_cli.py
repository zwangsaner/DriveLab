"""Shared command-line settings for the training and evaluation runners."""

import argparse
import logging
import os
from pathlib import Path

from mmengine.config import Config, DictAction
from mmengine.logging import print_log

from .runner import component_name


def _experiment_name(value):
    if not value or value in {".", ".."} or Path(value).name != value:
        raise argparse.ArgumentTypeError("Expected a single experiment directory name")
    return value


def add_runtime_args(parser):
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--experiment", type=_experiment_name, help="Run under work_dirs/PROJECT/NAME")
    output.add_argument("--work-dir", help="Directory for logs, checkpoints and evaluation outputs")
    parser.add_argument("--ceph", action="store_true", help="Use the MMDetection3D Ceph backend settings")
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="Override config values with key=value pairs. Quote lists and tuples without spaces.",
    )
    parser.add_argument("--launcher", choices=("none", "pytorch", "slurm", "mpi"), default="none")
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0)


def load_runner_config(args, *, project=None):
    os.environ.setdefault("LOCAL_RANK", str(args.local_rank))
    cfg = Config.fromfile(args.config)
    if args.ceph:
        from mmdet3d.utils import replace_ceph_backend

        cfg = replace_ceph_backend(cfg)

    cfg.launcher = args.launcher
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)

    if getattr(args, "experiment", None):
        if project is None:
            raise ValueError("--experiment requires a project name")
        cfg.work_dir = str(Path("work_dirs") / project / args.experiment)
    elif args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get("work_dir") is None:
        cfg.work_dir = f"./work_dirs/{Path(args.config).stem}"
    return cfg


def train(runner_type, argv=None, *, project=None, description=None):
    parser = argparse.ArgumentParser(description=description)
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
    cfg = load_runner_config(args, project=project)

    if args.amp:
        wrapper = cfg.optim_wrapper
        wrapper.setdefault("type", "OptimWrapper")
        wrapper_type = component_name(wrapper)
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

    return runner_type.from_cfg(cfg).train()


def evaluate(runner_type, argv=None, *, project=None, description=None, add_options=None, prepare=None):
    """Parse standard evaluation options, then apply the project's checkpoint policy."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", help="Evaluation config or saved experiment config")
    parser.add_argument("checkpoint", nargs="?", help="Checkpoint to evaluate (defaults to config load_from)")
    add_runtime_args(parser)
    parser.add_argument("--split", choices=("test", "val"), default="test", help="Evaluation split")
    if add_options is not None:
        add_options(parser)
    args = parser.parse_args(argv)
    cfg = load_runner_config(args, project=project)
    cfg.load_from = args.checkpoint or cfg.get("load_from")
    if not cfg.load_from:
        parser.error("Pass a checkpoint or set load_from in the config")
    cfg.resume = False
    options = prepare(parser, args, cfg) if prepare is not None else {}
    runner = runner_type.from_cfg(cfg, **options)
    return runner.val() if args.split == "val" else runner.test()
