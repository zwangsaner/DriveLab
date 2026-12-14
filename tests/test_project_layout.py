"""Check import boundaries between shared code and independent projects."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_shared_code_and_projects_do_not_import_other_projects():
    project_dirs = [file.parent for file in (ROOT / "projects").glob("*/project.toml")]
    project_names = {project.name for project in project_dirs}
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
                    assert name.split(".")[0] not in project_names, source
                    if name.startswith("projects."):
                        assert package in project_dirs and name.split(".")[1] == package.name, source
