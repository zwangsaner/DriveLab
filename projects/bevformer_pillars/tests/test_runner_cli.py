import os
from pathlib import Path
from unittest.mock import Mock

import pytest
from mmengine.config import Config
from mmengine.runner import Runner
from torch.nn import Linear

from projects.bevformer_pillars.engine.task_runner import BEVTaskRunner
from projects.bevformer_pillars.tests.helpers import SINGLE_SCALE_CONFIG
from projects.bevformer_pillars.tools import test as test_cli
from projects.bevformer_pillars.tools import train as train_cli


@pytest.fixture
def saved_config(tmp_path):
    path = tmp_path / "saved.py"
    Config(
        dict(
            default_scope="mmengine",
            optim_wrapper=dict(type="OptimWrapper"),
            auto_scale_lr=dict(enable=False, base_batch_size=8),
            load_from="saved-checkpoint.pth",
            resume=True,
            default_hooks=dict(visualization=dict(type="mmdet3d.Det3DVisualizationHook")),
        )
    ).dump(path)
    return str(path)


@pytest.mark.parametrize("checkpoint", [None, "explicit.pth"])
def test_train_cli_applies_resume_and_training_options(saved_config, monkeypatch, checkpoint):
    runner = Mock()
    monkeypatch.setattr(train_cli, "BEVTaskRunner", runner)
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.delenv("LOCAL_RANK")
    arguments = [
        saved_config, "--launcher", "slurm", "--local_rank", "3", "--work-dir", "cli-work",
        "--amp", "--sync_bn", "torch", "--auto-scale-lr", "--resume",
    ]
    if checkpoint is not None:
        arguments.append(checkpoint)
    arguments.extend(["--cfg-options", "work_dir=overridden", "resume=False", "load_from=overridden.pth"])
    train_cli.main(arguments)

    cfg = runner.from_cfg.call_args.args[0]
    assert cfg.default_scope == "mmengine"
    assert cfg.launcher == "slurm" and os.environ["LOCAL_RANK"] == "3"
    assert cfg.work_dir == "cli-work"
    assert cfg.optim_wrapper.type == "AmpOptimWrapper" and cfg.optim_wrapper.loss_scale == "dynamic"
    assert cfg.sync_bn == "torch" and cfg.auto_scale_lr.enable
    assert cfg.resume is True and cfg.load_from == checkpoint
    runner.from_cfg.return_value.train.assert_called_once_with()


def test_resume_preserves_source_config_in_work_dir(tmp_path):
    source = tmp_path / "experiment.py"
    original = "common_heads = dict(center=(2, 2), height=(1, 2), dim=(3, 2))\n"
    source.write_text(original)
    cfg = Config.fromfile(source)

    runner = BEVTaskRunner(model=Linear(1, 1), work_dir=tmp_path, cfg=cfg, resume=True)

    assert source.read_text() == original
    saved = Config.fromfile(Path(runner.log_dir) / source.name)
    assert saved.common_heads == cfg.common_heads


def test_train_cli_uses_resume_settings_from_saved_config(saved_config, monkeypatch):
    runner = Mock()
    monkeypatch.setattr(train_cli, "BEVTaskRunner", runner)

    train_cli.main([saved_config])

    cfg = runner.from_cfg.call_args.args[0]
    assert cfg.resume is True and cfg.load_from == "saved-checkpoint.pth"
    runner.from_cfg.return_value.train.assert_called_once_with()


def test_evaluation_cli_uses_positional_checkpoint_and_visualization_options(saved_config, monkeypatch):
    runner = Mock()
    monkeypatch.setattr(test_cli, "BEVTaskRunner", runner)
    monkeypatch.setenv("LOCAL_RANK", "4")
    test_cli.main([
        saved_config, "evaluated.pth", "--launcher", "pytorch", "--local-rank", "2", "--tta",
        "--show", "--show-dir", "predictions", "--task", "multi-modality_det",
        "--wait-time", "0.5", "--score-thr", "0.25", "--cfg-options", "launcher=mpi", "load_from=overridden.pth",
    ])

    cfg = runner.from_cfg.call_args.args[0]
    assert cfg.default_scope == "mmengine"
    assert cfg.launcher == "mpi" and os.environ["LOCAL_RANK"] == "4"
    assert cfg.work_dir == "./work_dirs/saved"
    assert cfg.load_from == "evaluated.pth" and cfg.resume is False
    assert cfg.default_hooks.visualization == dict(
        type="mmdet3d.Det3DVisualizationHook", draw=True, show=True, vis_task="multi-modality_det",
        test_out_dir="predictions", wait_time=0.5, score_thr=0.25,
    )
    assert runner.from_cfg.call_args.kwargs == {"tta": True}
    runner.from_cfg.return_value.test.assert_called_once_with()


def test_evaluation_cli_runs_validation_with_configured_checkpoint(saved_config, monkeypatch):
    runner = Mock()
    monkeypatch.setattr(test_cli, "BEVTaskRunner", runner)

    test_cli.main([saved_config, "--split", "val"])

    cfg = runner.from_cfg.call_args.args[0]
    assert cfg.load_from == "saved-checkpoint.pth" and cfg.resume is False
    runner.from_cfg.return_value.val.assert_called_once_with()
    runner.from_cfg.return_value.test.assert_not_called()


def test_ceph_keeps_config_scope_and_updates_point_loader(monkeypatch):
    runner = Mock()
    monkeypatch.setattr(train_cli, "BEVTaskRunner", runner)
    monkeypatch.setenv("LOCAL_RANK", "0")
    train_cli.main([str(SINGLE_SCALE_CONFIG), "--ceph"])

    cfg = runner.from_cfg.call_args.args[0]
    assert cfg.default_scope == "mmengine"
    point_loader = next(step for step in cfg.test_pipeline if step.type.endswith(".LoadPointsFromFile"))
    assert point_loader._scope_ == "mmdet3d"
    assert point_loader.backend_args.backend == "petrel"


def test_tta_wraps_resolved_model_and_only_replaces_test_pipeline(monkeypatch, tmp_path):
    cfg = Config.fromfile(SINGLE_SCALE_CONFIG)
    cfg.model.occ_head = None
    cfg.enable_occ = True
    cfg.tta_model = dict(type="ExampleTTAModel")
    cfg.tta_pipeline = [dict(type="ExampleTestTimeAug")]
    monkeypatch.setattr(Runner, "from_cfg", classmethod(lambda cls, config: config))

    resolved = BEVTaskRunner.from_cfg(cfg, tta=True)

    assert resolved.model.type == "ExampleTTAModel"
    assert resolved.model.module.occ_head is not None
    assert resolved.test_dataloader.dataset.pipeline == cfg.tta_pipeline
    assert resolved.val_dataloader.dataset.pipeline == cfg.val_dataloader.dataset.pipeline
    assert resolved.test_evaluator[-1].type.__name__ == "Occ3DMetric"

    snapshot = tmp_path / "tta.py"
    resolved.dump(snapshot)
    reloaded = BEVTaskRunner.from_cfg(Config.fromfile(snapshot), tta=True)
    assert reloaded.to_dict() == resolved.to_dict()
