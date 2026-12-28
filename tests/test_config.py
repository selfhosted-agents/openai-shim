"""config.toml, flag overrides, and building the router from them."""

from __future__ import annotations

import pytest

from openai_shim import providers
from openai_shim.config import (
    ConfigError,
    ProviderSettings,
    Settings,
    build_router,
    load_toml,
    with_overrides,
)


def toml(tmp_path, text: str) -> str:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return str(path)


def test_a_config_file_sets_the_default_and_each_providers_options(tmp_path):
    settings = load_toml(toml(tmp_path, """
        default_provider = "claude"
        [providers.claude]
        bin = "/opt/claude"
        models = ["sonnet", "opus"]
        effort = "high"
    """))
    assert settings.default_provider == "claude"
    assert settings.providers["claude"] == ProviderSettings("/opt/claude", ("sonnet", "opus"), "high")


def test_a_config_file_sets_the_published_window_and_refuses_a_bad_one(tmp_path):
    settings = load_toml(toml(tmp_path, "[providers.claude]\ncontext_length = 1000000\n"))
    router = build_router(settings, only="claude")
    assert router.windows()["claude/sonnet"] == 1_000_000
    for text in ("[providers.claude]\ncontext_length = 0", "[providers.claude]\ncontext_length = 'big'",
                 "[providers.claude]\ncontext_length = true"):
        with pytest.raises(ConfigError):
            load_toml(toml(tmp_path, text))


def test_a_bad_config_is_refused_with_the_reason(tmp_path):
    for text in ("surprise = 1", "default_provider = 3", "providers = 3",
                 "[providers.nope]\nbin = 'x'", "[providers.claude]\ncolour = 'x'",
                 "[providers.claude]\nmodels = []", "[providers.claude]\nmodels = 'sonnet'",
                 "[providers.claude]\nbin = 3", "this is not toml"):
        with pytest.raises(ConfigError) as exc:
            load_toml(toml(tmp_path, text))
        assert str(exc.value), text


def test_a_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError):
        load_toml(str(tmp_path / "absent.toml"))


def test_flags_override_the_file():
    base = Settings("claude", {"claude": ProviderSettings("/old", ("a",), "low")})
    merged = with_overrides(base, bins=["claude=/new"], models=["claude=x,y"],
                            efforts=["claude=max"])
    assert merged.providers["claude"] == ProviderSettings("/new", ("x", "y"), "max")
    assert with_overrides(base).providers["claude"] == base.providers["claude"]


def test_a_flag_for_a_provider_the_file_never_mentioned_is_enough():
    assert with_overrides(Settings(), bins=["claude=/x"]).providers["claude"].bin == "/x"


def test_a_malformed_flag_is_refused():
    for flag in ({"bins": ["claude"]}, {"bins": ["=x"]}, {"bins": ["claude="]},
                 {"bins": ["nope=/x"]}, {"models": ["nope=a"]}, {"efforts": ["nope=high"]}):
        with pytest.raises(ConfigError):
            with_overrides(Settings(), **flag)


def test_every_provider_is_served_by_default_and_the_first_is_the_default():
    router = build_router(Settings())
    assert list(router.providers) == providers.names()
    assert router.default == providers.names()[0]


def test_only_serves_one_provider():
    router = build_router(Settings(), only="claude")
    assert list(router.providers) == ["claude"] and router.default == "claude"


def test_settings_reach_the_provider():
    settings = Settings(providers={"claude": ProviderSettings("/x/claude", ("m1",), "high")})
    provider = build_router(settings, pass_env=("EXTRA_KEY",)).providers["claude"]
    assert (provider.bin, list(provider.models()), provider.effort) == ("/x/claude", ["m1"], "high")


def test_only_must_name_a_known_provider():
    with pytest.raises(ConfigError):
        build_router(Settings(), only="nope")


def test_the_default_must_be_served():
    with pytest.raises(ConfigError):
        build_router(Settings(default_provider="nope"))


def test_a_provider_that_rejects_its_settings_is_a_config_error():
    with pytest.raises(ConfigError) as exc:
        build_router(Settings(providers={"claude": ProviderSettings(effort="ludicrous")}))
    assert "claude" in str(exc.value)
