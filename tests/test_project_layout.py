"""Import compatibility for config snapshots and checkpoint class paths."""

import ast
from importlib import import_module
from pathlib import Path

import pytest
from mmengine.config import Config

ROOT = Path(__file__).resolve().parents[1]


def test_shared_code_and_projects_do_not_import_other_projects():
    project_dirs = [file.parent for file in (ROOT / "projects").glob("*/project.toml")]
    legacy_names = {project.name for project in project_dirs}
    for package in [ROOT / "drivelab", *project_dirs]:
        for path in package.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                if isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    imports = [f"{node.module}.{alias.name}" for alias in node.names]
                else:
                    continue
                for name in imports:
                    source = f"{path.relative_to(ROOT)}:{node.lineno} imports {name}"
                    assert name.split(".")[0] not in legacy_names, source
                    if name.startswith("projects."):
                        assert package in project_dirs and name.split(".")[1] == package.name, source


@pytest.mark.parametrize(
    "name, config, components",
    [
        (
            "bevformer_pillars",
            "bevformer_pillars_r50_nuscenes_single_scale.py",
            ("models.detector.BEVFormerPillarFusion", "engine.task_runner.BEVTaskRunner"),
        ),
        (
            "sparse_camera",
            "sparse_camera_r50_mdc610.py",
            ("models.sparse_camera.SparseCameraDetector", "engine.task_runner.SparseTaskRunner"),
        ),
    ],
)
def test_snapshot_paths_and_legacy_configs(name, config, components):
    for component in (*components, "datasets.nuscenes.TemporalNuScenesDataset", "engine.trackio_hook.TrackioHook"):
        module, attribute = component.rsplit(".", 1)
        old = import_module(f"{name}.{module}")
        canonical = import_module(f"projects.{name}.{module}")
        assert getattr(old, attribute) is getattr(canonical, attribute)
    relative = Path(name, "configs", config)
    old = Config.fromfile(ROOT / relative)
    new = Config.fromfile(ROOT / "projects" / relative)
    assert old.model.type is new.model.type
    assert old.work_dir == new.work_dir
