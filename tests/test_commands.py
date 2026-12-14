"""Exercise the public project catalog without training or requiring nuScenes assets."""

from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest
from mmengine.config import Config
from mmengine.registry import MODELS, RUNNERS

from tools.__main__ import ROOT, discover_projects, main


def test_catalog_accepts_new_projects_without_importing_them(tmp_path):
    project = tmp_path / "projects" / "demo"
    project.mkdir(parents=True)
    (project / "project.toml").write_text('[configs]\nsmall = "small.py"\n[tools]\nprobe = "probe"\n')
    assert discover_projects(tmp_path) == {"demo": ({"small": project / "configs/small.py"}, {"probe": "probe"})}
    (project / "project.toml").write_text('[configs]\nsmall = "small.py"\n[tools]\ntrain = "custom"\n')
    with pytest.raises(ValueError, match="built-in command: train"):
        discover_projects(tmp_path)


def test_catalog_entries_are_real_and_resolvable():
    for name, (configs, tools) in discover_projects().items():
        runner = import_module(f"projects.{name}.engine.task_runner")
        for command in ("train", "test", *tools.values()):
            assert callable(import_module(f"projects.{name}.tools.{command}").main)
        for config in configs.values():
            cfg = runner.configure_task_data(Config.fromfile(config))
            assert cfg.model.type and cfg.work_dir


@pytest.mark.parametrize(
    "alias,run,checkpoint",
    [
        ("weighted", "weighted", "panobench_rms_finetune_20261201/rms256/joint/iter_4000.pth"),
        ("calibrated", "calibrated", "panobench_metric_finetune_20261202/occ_calibrated.pth"),
        ("to4000", "to4000", "panobench_occ_head_ab_20261203/ce_lovasz/iter_2000.pth"),
        ("to6000", "to6000", "panobench_occ_lovasz_resume_20261203/to4000/iter_4000.pth"),
    ],
)
def test_archived_experiments_resolve_components_and_paths(alias, run, checkpoint):
    config = discover_projects()["bevformer_pillars"][0][alias]
    cfg = Config.fromfile(config)
    assert MODELS.get(cfg.model.type) is not None
    assert RUNNERS.get(cfg.runner_type) is not None
    assert Path(cfg.work_dir).resolve() == ROOT / "work_dirs" / config.parent.name / run
    assert Path(cfg.load_from).resolve() == ROOT / "work_dirs" / checkpoint
    if alias.startswith("to"):
        assert cfg.resume


def test_inspect_resolves_head_overrides_without_side_effects(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(
        [
            "inspect",
            "sparse_camera",
            "mdc610",
            "--experiment",
            "rgb",
            "--cfg-options",
            "model.occ_head=None",
            "model.sparse_depth_head=None",
        ]
    )
    report = capsys.readouterr().out
    assert "SparseCameraDetector" in report and "work_dirs/sparse_camera/rgb" in report
    assert "EgoNuScenesMetric" in report and "VectorMapMetric" in report
    assert "LoadPointsFromFile" not in report and "Occ3DMetric" not in report
    assert not (tmp_path / "work_dirs").exists()


@pytest.mark.parametrize(
    "project,config,runner",
    [("bevformer_pillars", "single_scale", "BEVTaskRunner"), ("sparse_camera", "mdc610", "SparseTaskRunner")],
)
def test_train_and_evaluate_through_project_cli(project, config, runner, monkeypatch):
    mock = Mock()
    for entry in ("train", "test"):
        module = import_module(f"projects.{project}.tools.{entry}")
        monkeypatch.setattr(module, runner, mock)
    main(["train", project, config, "--experiment", "run1", "--resume", "--amp"])
    cfg = mock.from_cfg.call_args.args[0]
    assert cfg.work_dir == f"work_dirs/{project}/run1" and cfg.resume and cfg.load_from is None
    assert cfg.optim_wrapper.type == "AmpOptimWrapper"
    mock.from_cfg.return_value.train.assert_called_once_with()
    main(["test", project, config, "explicit.pth", "--split", "val"])
    cfg = mock.from_cfg.call_args.args[0]
    assert cfg.load_from == "explicit.pth" and not cfg.resume
    if project == "sparse_camera":
        assert cfg.model.backbone_weights is None
        assert cfg.model.occ_head.prior_path is None and cfg.model.bbox_head.prior_path is None
    mock.from_cfg.return_value.val.assert_called_once_with()


def test_invalid_options_exit_before_running():
    with pytest.raises(SystemExit):
        main(["train", "sparse_camera", "mdc610", "--experiment", "../other"])
    with pytest.raises(SystemExit):
        main(["export", "bevformer_pillars", "out.onnx"])
    with pytest.raises(SystemExit):
        main(["inspect", "sparse_camera", "missing_config"])
