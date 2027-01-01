"""Optional `--config file.toml`, and the flags that override it.

    default_provider = "claude"
    plan_login = false             # true: a provider with no API key may use its CLI's own sign-in

    [providers.claude]
    bin = "/opt/bin/claude"        # default: the name on PATH
    models = ["sonnet", "opus"]    # ids listed under /v1/models
    effort = "medium"              # used when a request sends no reasoning_effort
    context_length = 200000        # published on /v1/models; claude has a default, codex has none
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from . import providers
from .router import Router

PLAN_LOGIN_ENV = "OPENAI_SHIM_PLAN_LOGIN"


class ConfigError(Exception):
    """A configuration that must not start."""


@dataclass(frozen=True)
class ProviderSettings:
    bin: str | None = None
    models: tuple[str, ...] | None = None
    effort: str | None = None
    context_length: int | None = None


@dataclass(frozen=True)
class Settings:
    default_provider: str | None = None
    providers: Mapping[str, ProviderSettings] = field(default_factory=dict)
    plan_login: bool = False  # off: a provider runs only on its API key


def load_toml(path: str) -> Settings:
    try:
        with open(path, "rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Cannot read config {path!r}: {exc}") from exc

    unknown = set(data) - {"default_provider", "providers", "plan_login"}
    if unknown:
        raise ConfigError(f"{path}: unknown key(s) {sorted(unknown)}.")
    default = data.get("default_provider")
    if default is not None and not isinstance(default, str):
        raise ConfigError(f"{path}: default_provider must be a string.")
    plan_login = data.get("plan_login", False)
    if not isinstance(plan_login, bool):
        raise ConfigError(f"{path}: plan_login must be true or false.")
    tables = data.get("providers", {})
    if not isinstance(tables, dict):
        raise ConfigError(f"{path}: providers must be a table.")

    parsed = {}
    for name, table in tables.items():
        if name not in providers.names():
            raise ConfigError(f"{path}: unknown provider {name!r}; known: {providers.names()}.")
        if not isinstance(table, dict) or set(table) - {"bin", "models", "effort", "context_length"}:
            raise ConfigError(f"{path}: [providers.{name}] takes only bin, models, effort and context_length.")
        window = table.get("context_length")
        if window is not None and not (isinstance(window, int) and not isinstance(window, bool) and window > 0):
            raise ConfigError(f"{path}: providers.{name}.context_length must be a positive whole number.")
        models = table.get("models")
        if models is not None and not (
                isinstance(models, list) and models and all(isinstance(m, str) for m in models)):
            raise ConfigError(f"{path}: providers.{name}.models must be a non-empty list of strings.")
        for key in ("bin", "effort"):
            if table.get(key) is not None and not isinstance(table[key], str):
                raise ConfigError(f"{path}: providers.{name}.{key} must be a string.")
        parsed[name] = ProviderSettings(
            bin=table.get("bin"), models=tuple(models) if models else None,
            effort=table.get("effort"), context_length=window)
    return Settings(default, parsed, plan_login)


def plan_login_from_env() -> bool | None:
    """What `OPENAI_SHIM_PLAN_LOGIN` says: 1, true or yes is on, 0, false or no is off, and unset
    or empty is None, which leaves it to the file. Anything else is refused, not guessed at."""
    value = (os.environ.get(PLAN_LOGIN_ENV) or "").strip().lower()
    if not value:
        return None
    if value in ("0", "false", "no"):
        return False
    if value in ("1", "true", "yes"):
        return True
    raise ConfigError(f"{PLAN_LOGIN_ENV} must be 1, true or yes to turn plan login on, or 0, "
                      "false or no to turn it off.")


def _pairs(items: Iterable[str], flag: str) -> list[tuple[str, str]]:
    out = []
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise ConfigError(f"{flag} takes PROVIDER=VALUE, got {item!r}.")
        out.append((name, value))
    return out


def with_overrides(
    settings: Settings, *, default_provider: str | None = None, bins: Iterable[str] = (),
    models: Iterable[str] = (), efforts: Iterable[str] = (), plan_login: bool | None = None,
) -> Settings:
    """`settings` with flag values on top. The flags take PROVIDER=VALUE; `plan_login`
    is the flag's or the environment's word, and None leaves the file's."""
    merged = dict(settings.providers)

    def set_(flag: str, items: Iterable[str], field_: str, convert=lambda v: v) -> None:
        for name, value in _pairs(items, flag):
            if name not in providers.names():
                raise ConfigError(f"{flag}: unknown provider {name!r}; known: {providers.names()}.")
            merged[name] = replace(merged.get(name, ProviderSettings()), **{field_: convert(value)})

    set_("--bin", bins, "bin")
    set_("--models", models, "models", lambda v: tuple(m for m in v.split(",") if m))
    set_("--effort", efforts, "effort")
    return Settings(default_provider or settings.default_provider, merged,
                    settings.plan_login if plan_login is None else plan_login)


def build_router(
    settings: Settings, *, only: str | None = None, pass_env: Sequence[str] = (),
) -> Router:
    """Instantiate the served providers: all of them, or just `only`."""
    known = providers.names()
    if only is not None and only not in known:
        raise ConfigError(f"--only: unknown provider {only!r}; known: {known}.")
    served = [only] if only else known
    default = settings.default_provider or served[0]
    if default not in served:
        raise ConfigError(f"default provider {default!r} is not being served ({served}).")

    built = {}
    for name in served:
        cfg = settings.providers.get(name, ProviderSettings())
        try:
            built[name] = providers.load(name)(
                bin=cfg.bin, models=cfg.models, effort=cfg.effort, pass_env=tuple(pass_env),
                context_length=cfg.context_length, plan_login=settings.plan_login)
        except ValueError as exc:
            raise ConfigError(f"provider {name}: {exc}") from exc
    return Router(built, default)
