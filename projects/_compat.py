"""Load pre-migration MMEngine and pickle paths without registering a model twice."""

import sys
from importlib import import_module


def expose_legacy_package(name, *extra_modules):
    package = import_module(f"projects.{name}")
    # Some sparse components are imported lazily by the config loader.
    for module in extra_modules:
        import_module(f"{package.__name__}.{module}")
    prefix = package.__name__ + "."
    for path, module in list(sys.modules.items()):
        if path.startswith(prefix):
            sys.modules[name + path[len(package.__name__):]] = module
    sys.modules[name] = package
