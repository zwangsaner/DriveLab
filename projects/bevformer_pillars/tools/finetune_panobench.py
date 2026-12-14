"""Run a head warm-up or a joint PanoBench fine-tuning stage."""

import argparse
from pathlib import Path

from mmengine.config import Config

from projects.bevformer_pillars.engine.task_runner import BEVTaskRunner

BEV_MODULES = ("fusion_layer", "pts_backbone", "pts_neck", "pillar_bev_encoder", "lidar_backbone", "lidar_neck")
TASK_HEADS = ("bbox_head", "map_head", "occ_head")


def configure_finetuning(
    cfg,
    checkpoint,
    work_dir,
    *,
    stage,
    max_iters,
    predictor_rms,
    seed,
    occ_bev_grad_scale=1.0,
):
    warmup = stage == "head"
    if any(cfg.model.get(name) is None for name in TASK_HEADS):
        raise ValueError("Use the PanoBench config with all three task heads enabled.")
    accumulation = cfg.optim_wrapper.accumulative_counts
    if max_iters < accumulation or max_iters % accumulation:
        raise ValueError(f"Iterations must be a positive multiple of {accumulation}.")

    detection_modules = ("perspective_head",) if cfg.model.get("perspective_head") is not None else ()
    depth_modules = ("img_neck", "sparse_depth_head") if cfg.model.get("sparse_depth_head") is not None else ()
    bev_modules = tuple(name for name in BEV_MODULES if cfg.model.get(name) is not None)
    if cfg.model.get("lidar_backbone") is not None:
        bev_modules += ("pillar_downsample",)
    cfg.model.trainable_modules = (
        ("occ_head",)
        if warmup
        else (
            *bev_modules,
            *TASK_HEADS,
            *detection_modules,
            *depth_modules,
        )
    )
    cfg.model.occ_head.predictor_rms = predictor_rms
    cfg.model.occ_bev_grad_scale = 1.0 if warmup else occ_bev_grad_scale
    cfg.occ_evaluator.report_foreground_recall = True

    # Each stage starts from the complete model weights with a fresh optimizer.
    cfg.pop("pretrained", None)
    cfg.model.img_backbone.init_cfg = None
    cfg.model.camera_pretrained = None
    cfg.model.lidar_pretrained = None
    cfg.load_from = str(checkpoint)
    cfg.resume = False
    cfg.work_dir = str(work_dir)
    cfg.visualizer.name = f"panobench-finetune:{cfg.work_dir}"
    cfg.launcher = "none"
    cfg.randomness = dict(cfg.get("randomness", {}), seed=seed)

    cfg.optim_wrapper.type = "AmpOptimWrapper"
    cfg.optim_wrapper.setdefault("loss_scale", dict(init_scale=256.0))
    cfg.optim_wrapper.optimizer.lr = 5e-5 if warmup else 2e-5
    cfg.optim_wrapper.pop("paramwise_cfg", None)
    if not warmup:
        cfg.optim_wrapper.paramwise_cfg = dict(custom_keys={name: dict(lr_mult=0.3) for name in bev_modules})

    cfg.param_scheduler = None
    cfg.train_cfg = dict(type="IterBasedTrainLoop", max_iters=max_iters, val_interval=max_iters)
    cfg.log_processor.by_epoch = False
    cfg.default_hooks.logger.log_metric_by_epoch = False
    cfg.default_hooks.checkpoint.update(by_epoch=False, interval=max_iters, save_last=True)
    if warmup:
        cfg.val_cfg = cfg.val_dataloader = cfg.val_evaluator = None
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Three-task PanoBench config or saved training config")
    parser.add_argument("checkpoint", type=Path, help="Starting model weights for this stage")
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--stage", required=True, choices=("head", "joint"))
    parser.add_argument("--iters", required=True, type=int, help="Number of dataloader iterations")
    parser.add_argument("--predictor-rms", type=float, help="Target hidden RMS before the occupancy classifier")
    parser.add_argument(
        "--occ-bev-grad-scale",
        type=float,
        default=1.0,
        help="Scale the occupancy gradient to shared BEV during the joint stage",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    cfg = configure_finetuning(
        Config.fromfile(args.config),
        args.checkpoint.resolve(),
        args.work_dir.resolve(),
        stage=args.stage,
        max_iters=args.iters,
        predictor_rms=args.predictor_rms,
        seed=args.seed,
        occ_bev_grad_scale=args.occ_bev_grad_scale,
    )
    BEVTaskRunner.from_cfg(cfg).train()


if __name__ == "__main__":
    main()
