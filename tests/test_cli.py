"""The command line: flags become a config and a router, and bad ones are refused early."""

from __future__ import annotations

import asyncio
import subprocess
import sys

import pytest

from openai_shim import cli as cli_module
from openai_shim.cli import main
from openai_shim.server import API_KEY_ENV, Server, ServerConfig

from .kit import fake_env, make_router


@pytest.fixture
def serving(monkeypatch):
    """Replace the server loop, and collect what `serve` would have started it with."""
    started = []

    async def fake_serve(config, router):
        started.append((config, router))

    monkeypatch.setattr(cli_module, "_serve", fake_serve)
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    return started


def test_defaults_are_loopback_on_8765_with_every_provider(serving):
    assert main(["serve"]) == 0
    (config, router), = serving
    assert (config.host, config.port, config.api_key) == ("127.0.0.1", 8765, None)
    assert (config.timeout_s, config.max_concurrency) == (600.0, 4)
    assert config.max_body_bytes == 8 * 1024 * 1024
    assert list(router.providers) == ["claude", "codex"] and router.default == "claude"


def test_flags_reach_the_config_and_the_providers(serving, tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text('[providers.claude]\nmodels = ["from-file"]\neffort = "low"\n')
    assert main(["serve", "--port", "0", "--timeout", "5", "--max-concurrency", "2",
                 "--max-body-mb", "1", "--config", str(cfg), "--bin", "claude=/x/claude",
                 "--effort", "claude=high", "--pass-env", "EXTRA_KEY", "--only", "claude",
                 "--default-provider", "claude"]) == 0
    (config, router), = serving
    assert (config.port, config.timeout_s, config.max_concurrency) == (0, 5, 2)
    assert config.max_body_bytes == 1024 * 1024
    claude = router.providers["claude"]
    assert (claude.bin, claude.effort, list(claude.models())) == ("/x/claude", "high", ["from-file"])


def test_only_codex_serves_just_codex_with_its_own_models_and_bin(serving):
    assert main(["serve", "--only", "codex", "--models", "codex=default,gpt-5.5",
                 "--bin", "codex=/x/codex", "--effort", "codex=xhigh"]) == 0
    (_, router), = serving
    codex = router.providers["codex"]
    assert list(router.providers) == ["codex"] and router.default == "codex"
    assert (codex.bin, list(codex.models()), codex.effort) == (
        "/x/codex", ["default", "gpt-5.5"], "xhigh")


def test_the_server_key_comes_from_the_environment_never_a_flag(serving, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "  the-key\n")
    main(["serve"])
    assert serving[0][0].api_key == "the-key"
    monkeypatch.setenv(API_KEY_ENV, "   ")
    main(["serve"])
    assert serving[1][0].api_key is None
    with pytest.raises(SystemExit):
        main(["serve", "--api-key", "on-the-command-line"])


def test_key_auto_makes_a_random_key_prints_it_once_and_uses_it(serving, capsys):
    assert main(["serve", "--key", "auto"]) == 0
    assert main(["serve", "--key", "auto"]) == 0
    (first, _), (second, _) = serving
    assert len(first.api_key) == 48 and first.api_key != second.api_key
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert out == "" and len(lines) == 2, "one line per start, on stderr"
    for line, config in zip(lines, (first, second), strict=True):
        assert line.count(config.api_key) == 1, "the key is shown once"
        assert line.startswith("openai-shim: ") and API_KEY_ENV in line, "with a hint to keep one"


def test_key_auto_lets_a_container_reach_a_non_loopback_bind(serving, capsys):
    assert main(["serve", "--host", "0.0.0.0", "--key", "auto"]) == 0
    assert serving[0][0].api_key and "key for this run" in capsys.readouterr().err


def test_without_the_flag_nothing_changes_and_no_key_is_printed(serving, capsys, monkeypatch):
    assert main(["serve"]) == 0
    assert serving[0][0].api_key is None and capsys.readouterr().err == ""
    monkeypatch.setenv(API_KEY_ENV, "the-key")
    assert main(["serve"]) == 0
    assert serving[1][0].api_key == "the-key" and capsys.readouterr().err == "", (
        "a key from the environment is never printed")


def test_key_auto_with_a_key_in_the_environment_is_refused_and_prints_nothing(
        serving, capsys, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "the-key")
    assert main(["serve", "--key", "auto"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("openai-shim: ") and "the-key" not in err and serving == []


def test_key_takes_only_auto_and_a_refused_start_prints_no_key(serving, capsys):
    with pytest.raises(SystemExit):
        main(["serve", "--key", "my-own-key"])
    capsys.readouterr()
    assert main(["serve", "--key", "auto", "--only", "nope"]) == 2
    assert "key for this run" not in capsys.readouterr().err and serving == []


def test_a_non_loopback_host_without_a_key_is_refused_before_listening(serving, capsys):
    assert main(["serve", "--host", "0.0.0.0", "--port", "0"]) == 2
    assert API_KEY_ENV in capsys.readouterr().err
    assert serving == []


def test_a_non_loopback_host_with_a_key_is_allowed(serving, monkeypatch):
    monkeypatch.setenv(API_KEY_ENV, "k")
    assert main(["serve", "--host", "0.0.0.0"]) == 0 and len(serving) == 1


def test_bad_flags_exit_2_with_a_message_and_start_nothing(serving, capsys):
    for flags in (["--only", "nope"], ["--default-provider", "nope"], ["--bin", "claude"],
                  ["--config", "/nonexistent/config.toml"], ["--port", "70000"],
                  ["--timeout", "0"], ["--max-concurrency", "0"]):
        assert main(["serve", *flags]) == 2, flags
        assert capsys.readouterr().err.startswith("openai-shim: ")
    assert serving == []


@pytest.mark.parametrize("flags", [
    ["--timeout", "nan"], ["--timeout", "inf"], ["--timeout=-inf"], ["--timeout=-1"],
    ["--max-body-mb", "nan"], ["--max-body-mb", "inf"], ["--max-body-mb", "0"],
])
def test_a_timeout_or_body_cap_that_is_not_a_finite_positive_number_is_refused(
        serving, capsys, flags):
    assert main(["serve", *flags]) == 2
    assert capsys.readouterr().err.startswith("openai-shim: ")
    assert serving == []


def test_a_port_that_cannot_be_bound_is_a_clear_error(monkeypatch, capsys):
    async def refuse(config, router):
        raise OSError(98, "Address already in use")

    monkeypatch.setattr(cli_module, "_serve", refuse)
    assert main(["serve", "--port", "1"]) == 2
    assert "Address already in use" in capsys.readouterr().err


def test_the_banner_names_the_providers_and_never_prints_the_key():
    key = "banner-key-0123456789"
    server = Server(ServerConfig(host="::", api_key=key), make_router("claude"))
    server.available = {"claude": True}
    text = "\n".join(cli_module._banner(server))
    assert key not in text and "http://[::]:8765/v1" in text and "bearer key" in text
    assert "claude (default): models sonnet, opus, haiku" in text and "WARNING" not in text

    down = Server(ServerConfig(), make_router("claude", bin="/nonexistent/claude"))
    down.available = {"claude": False}
    plain = "\n".join(cli_module._banner(down))
    assert "WARNING" in plain and "--bin claude=PATH" in plain and "loopback" in plain


def test_serve_help_runs_as_a_module():
    out = subprocess.run([sys.executable, "-m", "openai_shim", "serve", "--help"],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and "--only" in out.stdout and "--config" in out.stdout



# -------------------------------------------------- plan login: off unless asked for, never beyond loopback

@pytest.fixture
def plan_env(monkeypatch):
    monkeypatch.delenv("OPENAI_SHIM_PLAN_LOGIN", raising=False)
    return monkeypatch


def plan_login_of(serving) -> set[bool]:
    return {p.plan_login for p in serving[-1][1].providers.values()}


def test_plan_login_is_off_by_default(serving, plan_env):
    assert main(["serve"]) == 0
    assert plan_login_of(serving) == {False}


def test_the_flag_turns_plan_login_on_for_every_provider(serving, plan_env):
    assert main(["serve", "--plan-login"]) == 0
    assert plan_login_of(serving) == {True} and len(serving[-1][1].providers) == 2


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", " Yes "])
def test_the_environment_turns_plan_login_on(serving, plan_env, value):
    plan_env.setenv("OPENAI_SHIM_PLAN_LOGIN", value)
    assert main(["serve"]) == 0
    assert plan_login_of(serving) == {True}


@pytest.mark.parametrize("value", ["", "0", "false", "no"])
def test_the_environment_can_say_off(serving, plan_env, value):
    plan_env.setenv("OPENAI_SHIM_PLAN_LOGIN", value)
    assert main(["serve"]) == 0
    assert plan_login_of(serving) == {False}


def test_an_unrecognised_environment_value_is_refused_not_guessed_at(serving, plan_env, capsys):
    plan_env.setenv("OPENAI_SHIM_PLAN_LOGIN", "on")
    assert main(["serve"]) == 2
    assert "OPENAI_SHIM_PLAN_LOGIN" in capsys.readouterr().err and serving == []


def test_a_bad_environment_value_is_refused_even_when_the_flag_is_given(serving, plan_env, capsys):
    plan_env.setenv("OPENAI_SHIM_PLAN_LOGIN", "maybe")
    assert main(["serve", "--plan-login"]) == 2
    assert "OPENAI_SHIM_PLAN_LOGIN" in capsys.readouterr().err and serving == []


@pytest.mark.parametrize(("flag", "env", "file", "expected"), [
    (None, None, None, False),
    (None, None, True, True),
    (None, None, False, False),
    (None, "", True, True),        # empty is unset: it says nothing
    (None, "0", True, False),      # a stale file does not beat the environment
    (None, "1", False, True),
    ("--no-plan-login", None, True, False),
    ("--no-plan-login", "1", True, False),
    ("--plan-login", "0", False, True),
])
def test_plan_login_is_the_flag_then_the_environment_then_the_file(
        serving, plan_env, tmp_path, flag, env, file, expected):
    args = ["serve"]
    if file is not None:
        cfg = tmp_path / "c.toml"
        cfg.write_text(f"plan_login = {str(file).lower()}\n")
        args += ["--config", str(cfg)]
    if env is not None:
        plan_env.setenv("OPENAI_SHIM_PLAN_LOGIN", env)
    assert main([*args, flag] if flag else args) == 0
    assert plan_login_of(serving) == {expected}
    assert serving[-1][0].plan_login is expected, "the server is told too"


@pytest.mark.parametrize("server_key", [None, "the-key"])
@pytest.mark.parametrize("source", ["flag", "environment", "file"])
def test_plan_login_beyond_loopback_is_refused_wherever_it_was_turned_on(
        serving, plan_env, tmp_path, capsys, source, server_key):
    args = ["serve", "--host", "0.0.0.0"]
    if server_key:
        plan_env.setenv(API_KEY_ENV, server_key)
    plan_env.setenv("ANTHROPIC_API_KEY", "not-a-real-key")  # a provider's key changes nothing
    if source == "flag":
        args.append("--plan-login")
    elif source == "environment":
        plan_env.setenv("OPENAI_SHIM_PLAN_LOGIN", "1")
    else:
        cfg = tmp_path / "c.toml"
        cfg.write_text("plan_login = true\n")
        args += ["--config", str(cfg)]
    assert main(args) == 2 and serving == []
    err = capsys.readouterr().err
    assert len(err.splitlines()) == 1 and "--no-plan-login" in err and "--host 127.0.0.1" in err
    assert API_KEY_ENV not in err, "a server key would not help, so it is not suggested"


def test_plan_login_beyond_loopback_is_refused_with_key_auto_and_prints_no_key(
        serving, plan_env, capsys):
    assert main(["serve", "--host", "0.0.0.0", "--key", "auto", "--plan-login"]) == 2
    assert "key for this run" not in capsys.readouterr().err and serving == []


def test_turning_plan_login_off_lets_a_keyed_server_leave_loopback(serving, plan_env):
    plan_env.setenv(API_KEY_ENV, "the-key")
    plan_env.setenv("OPENAI_SHIM_PLAN_LOGIN", "1")
    assert main(["serve", "--host", "0.0.0.0", "--no-plan-login"]) == 0
    assert plan_login_of(serving) == {False}


def test_the_banner_says_whether_plan_login_is_off_or_on_in_one_line_each():
    server = Server(ServerConfig(), make_router("claude"))
    server.available = {"claude": True}
    off = [line for line in cli_module._banner(server) if line.startswith("plan login")]
    server = Server(ServerConfig(plan_login=True), make_router("claude"))
    server.available = {"claude": True}
    on = [line for line in cli_module._banner(server) if line.startswith("plan login")]
    assert off == ["plan login: off — providers run only on their API keys"]
    assert on == ["plan login: on — a provider with no API key uses your CLI's own sign-in; "
                  "your provider's terms apply"]


def test_the_banner_warning_for_a_provider_with_no_key_names_the_key_not_the_binary(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    fake_env(monkeypatch, "claude")
    router = make_router("claude", plan_login=False)
    assert asyncio.run(router.providers["claude"].probe()) is False
    server = Server(ServerConfig(), router)
    server.available = {"claude": False}
    warning = [line for line in cli_module._banner(server) if line.startswith("WARNING")]
    assert len(warning) == 1 and "ANTHROPIC_API_KEY" in warning[0] and "--plan-login" in warning[0]
    assert "--bin" not in warning[0], "the CLI runs; it is the key that is missing"


def test_serve_help_lists_plan_login():
    out = subprocess.run([sys.executable, "-m", "openai_shim", "serve", "--help"],
                         capture_output=True, text=True, timeout=60)
    assert "--plan-login" in out.stdout and "--no-plan-login" in out.stdout
    assert "OPENAI_SHIM_PLAN_LOGIN" in out.stdout
