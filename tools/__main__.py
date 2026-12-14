"""Discover, inspect and run DriveLab projects from the repository root."""

import argparse
import os
import tomllib
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILTINS = ("list", "inspect", "train", "test")


def discover_projects(root=ROOT):
    """Read the catalog without importing a model or initializing MMEngine."""
    catalog = {}
    for manifest in sorted((root / "projects").glob("*/project.toml")):
        project = manifest.parent.name
        if not project.isidentifier():
            raise ValueError(f"Invalid Python package name: {project}")
        with manifest.open("rb") as handle:
            spec = tomllib.load(handle)
        configs = {key: manifest.parent / "configs" / path for key, path in spec["configs"].items()}
        for key, path in spec.get("experiments", {}).items():
            if key in configs:
                raise ValueError(f"Duplicate config name in {manifest}: {key}")
            configs[key] = root / "experiments" / path
        tools = spec.get("tools", {})
        for command in tools:
            if command in BUILTINS:
                raise ValueError(f"Tool in {manifest} conflicts with built-in command: {command}")
        catalog[project] = (configs, tools)
    return catalog


def inspect_config(project, argv):
    """Resolve CLI overrides and task heads without creating a dataset or loading weights."""
    from drivelab.engine.runner import component_name
    from drivelab.engine.runner_cli import add_runtime_args, load_runner_config

    parser = argparse.ArgumentParser(description=inspect_config.__doc__)
    parser.add_argument("config")
    add_runtime_args(parser)
    args = parser.parse_args(argv)
    module = import_module(f"projects.{project}.engine.task_runner")
    cfg = module.configure_task_data(load_runner_config(args, project=project))
    print(f"Config    {args.config}")
    print(f"Model     {component_name(cfg.model)}")
    print(f"Work dir  {os.path.normpath(cfg.work_dir)}")
    if cfg.get("load_from"):
        print(f"Load from {cfg.load_from}")
    for split in ("train", "val", "test"):
        loader = cfg.get(f"{split}_dataloader")
        if loader:
            dataset = loader.dataset
            while "dataset" in dataset:
                dataset = dataset.dataset
            pipeline = " -> ".join(component_name(step) for step in dataset.pipeline)
            print(f"{split:<10}{pipeline}")
    for split in ("val", "test"):
        metrics = cfg.get(f"{split}_evaluator") or []
        if isinstance(metrics, dict):
            metrics = [metrics]
        print(f"{split} metrics  " + ", ".join(component_name(metric) for metric in metrics))


def main(argv=None):
    catalog = discover_projects()
    commands = {name for _, tools in catalog.values() for name in tools}
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Run 'python -m tools list' for project configs and optional tools."
    )
    parser.add_argument("command", choices=[*BUILTINS, *sorted(commands)])
    parser.add_argument("project", nargs="?", choices=sorted(catalog))
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="CONFIG alias or file, followed by tool options")
    args = parser.parse_args(argv)
    project, command, options = args.project, args.command, args.arguments
    if command == "list":
        if options:
            parser.error("list accepts only an optional project name")
        for name, (configs, tools) in catalog.items():
            if not project or name == project:
                print(f"{name}  [inspect, train, test{''.join(', ' + t for t in tools)}]")
                for alias, path in configs.items():
                    print(f"  {alias:<14} {path.relative_to(ROOT)}")
        return
    if not project:
        parser.error(f"{command} requires a project")
    configs, tools = catalog[project]
    if command in {"train", "test", "inspect"}:
        if options and not options[0].startswith("-"):
            config = configs.get(options[0], Path(options[0]))
            if not config.is_file():
                parser.error(f"Unknown {project} config or file: {options[0]}")
            options[0] = str(config)
        if command == "inspect":
            return inspect_config(project, options)
        tool = command
    else:
        if command not in tools:
            parser.error(f"{project} does not provide '{command}'. See 'python -m tools list {project}'.")
        tool = tools[command]
    return import_module(f"projects.{project}.tools.{tool}").main(options)


if __name__ == "__main__":
    main()
