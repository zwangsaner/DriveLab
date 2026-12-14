"""Runner behavior independent of the active sensors and prediction heads."""

from pathlib import Path

from mmengine.dist import master_only
from mmengine.runner import Runner

_BUILTIN_HOOKS = {"runtime_info", "timer", "sampler_seed", "logger", "param_scheduler", "checkpoint"}


def component_name(config):
    """Handle both lazy Python configuration types and saved dotted paths."""
    component = config["type"]
    return component.rsplit(".", 1)[-1] if isinstance(component, str) else component.__name__


def remove_disabled_hooks(cfg):
    """Keep MMEngine's explicit built-in hook overrides while dropping disabled extensions."""
    hooks = cfg.get("default_hooks")
    if isinstance(hooks, dict):
        for name in list(hooks):
            if hooks[name] is None and name not in _BUILTIN_HOOKS:
                del hooks[name]
    return hooks


class ExperimentRunner(Runner):
    """Avoid overwriting the input snapshot when evaluating or resuming an experiment."""

    @master_only
    def dump_config(self):
        if self.cfg.filename:
            source = Path(self.cfg.filename)
            if (Path(self.work_dir) / source.name).resolve() == source.resolve():
                self.cfg.dump(Path(self.log_dir) / source.name)
                return
        super().dump_config()
