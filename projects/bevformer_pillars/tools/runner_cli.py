"""Shared command-line settings for the training and evaluation runners."""

import os
from pathlib import Path

from mmengine.config import Config, DictAction


def add_runtime_args(parser):
    parser.add_argument("--work-dir", help="Directory for logs, checkpoints and evaluation outputs")
    parser.add_argument("--ceph", action="store_true", help="Use the MMDetection3D Ceph backend settings")
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="Override config values with key=value pairs. Quote lists and tuples without spaces.",
    )
    parser.add_argument("--launcher", choices=("none", "pytorch", "slurm", "mpi"), default="none")
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0)


def load_runner_config(args):
    os.environ.setdefault("LOCAL_RANK", str(args.local_rank))
    cfg = Config.fromfile(args.config)
    if args.ceph:
        from mmdet3d.utils import replace_ceph_backend

        cfg = replace_ceph_backend(cfg)

    cfg.launcher = args.launcher
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get("work_dir") is None:
        cfg.work_dir = f"./work_dirs/{Path(args.config).stem}"
    return cfg
