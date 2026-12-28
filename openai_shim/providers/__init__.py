"""Provider modules. Each defines `PROVIDER`, a class that follows `base.Provider`.

The module name is the provider name and the routing prefix: `claude.py` serves `claude/...`.
"""

from __future__ import annotations

import importlib
import pkgutil


def names() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if m.name != "base")


def load(name: str) -> type:
    if name not in names():
        raise KeyError(name)
    return importlib.import_module(f"{__name__}.{name}").PROVIDER
