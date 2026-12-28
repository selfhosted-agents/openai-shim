"""Which provider serves a model id: `provider/model`, or a bare id for the default."""

from __future__ import annotations

import re
from collections.abc import Mapping

from .providers.base import Provider
from .wire import ApiError

# A model id is a name, never a flag: it starts with a letter or digit.
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/\[\]-]{0,127}$")


class Router:
    def __init__(self, providers: Mapping[str, Provider], default: str) -> None:
        if default not in providers:
            raise ValueError(f"default provider {default!r} is not among {list(providers)}")
        self.providers = dict(providers)
        self.default = default

    def resolve(self, model: str) -> tuple[Provider, str]:
        """The provider for `model` and the id to hand it. Splits on the first `/`."""
        if not _MODEL_RE.match(model):
            raise ApiError(400, f"{model!r} is not a valid model name.", param="model",
                           code="invalid_value")
        name, sep, local = model.partition("/")
        if not sep:
            name, local = self.default, model
        provider = self.providers.get(name)
        if provider is None:
            raise ApiError(
                404, f"The model {model!r} does not exist: there is no provider {name!r}. "
                     f"Use one of: {', '.join(self.providers)}.",
                param="model", code="model_not_found")
        if not _MODEL_RE.match(local):
            raise ApiError(400, f"{model!r} is not a valid model name.", param="model",
                           code="invalid_value")
        return provider, local

    def models(self) -> list[tuple[str, str]]:
        """(`provider/model`, provider) for every listed model."""
        return [(f"{p.name}/{m}", p.name) for p in self.providers.values() for m in p.models()]

    def windows(self) -> dict[str, int]:
        """`provider/model` to its context window, for the listed models whose provider knows one. A provider
        without `context_length` publishes none."""
        out = {}
        for p in self.providers.values():
            window = getattr(p, "context_length", None)
            for m in p.models():
                if window is not None and (n := window(m)):
                    out[f"{p.name}/{m}"] = n
        return out
