"""The `openai-shim` command: flags become a server config and a router, then the server runs."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import math
import os
import secrets
import signal
import sys

from .config import (
    PLAN_LOGIN_ENV,
    ConfigError,
    Settings,
    build_router,
    load_toml,
    plan_login_from_env,
    with_overrides,
)
from .proc import SERVER_KEY_ENV as API_KEY_ENV
from .router import Router
from .server import DEFAULT_PORT, Server, ServerConfig

LOG = logging.getLogger("openai_shim.cli")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openai-shim",
        description="A local OpenAI-compatible endpoint backed by vendor CLIs in headless mode.")
    serve = parser.add_subparsers(dest="command", required=True).add_parser(
        "serve", help="serve the OpenAI-compatible API")
    serve.set_defaults(func=_cmd_serve)
    serve.add_argument("--host", default="127.0.0.1",
                       help=f"address to bind (default 127.0.0.1; anything else needs {API_KEY_ENV} "
                            f"and plan login off)")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT,
                       help=f"port to listen on (default {DEFAULT_PORT}; 0 picks a free one)")
    serve.add_argument("--key", choices=["auto"],
                       help=f"auto: make a random API key, print it once to stderr and require "
                            f"it (instead of {API_KEY_ENV}); with no flag nothing changes")
    serve.add_argument("--timeout", type=float, default=ServerConfig.timeout_s, metavar="SECONDS",
                       help="wall-clock limit for one request (default 600)")
    serve.add_argument("--max-concurrency", type=int, default=ServerConfig.max_concurrency,
                       metavar="N", help="runs at once; the rest queue (default 4)")
    serve.add_argument("--max-body-mb", type=float, default=8, metavar="MB",
                       help="largest request body accepted (default 8)")
    serve.add_argument("--config", metavar="FILE", help="a TOML file, see docs/server.md")
    serve.add_argument("--only", metavar="PROVIDER", help="serve just this provider")
    serve.add_argument("--default-provider", metavar="PROVIDER",
                       help="serves model ids that have no provider/ prefix")
    serve.add_argument("--bin", action="append", default=[], metavar="PROVIDER=PATH",
                       help="the CLI to run for a provider (default: its name on PATH)")
    serve.add_argument("--models", action="append", default=[], metavar="PROVIDER=A,B",
                       help="model ids to list for a provider")
    serve.add_argument("--effort", action="append", default=[], metavar="PROVIDER=LEVEL",
                       help="reasoning effort for a provider when a request sends none")
    serve.add_argument("--plan-login", action=argparse.BooleanOptionalAction, default=None,
                       help=f"let a provider with no API key use its CLI's own plan sign-in (or set "
                            f"{PLAN_LOGIN_ENV}=1 or 0); off by default, loopback only, check the provider's "
                            f"terms first")
    serve.add_argument("--pass-env", action="append", default=[], metavar="NAME",
                       help="pass this environment variable to the CLIs even if its name "
                            "looks like a credential (repeatable)")
    serve.add_argument("-v", "--verbose", action="store_true",
                       help="log each command line, without the prompt")
    return parser


def _banner(server: Server) -> list[str]:
    cfg = server.config
    shown = f"[{cfg.host}]" if ":" in cfg.host and not cfg.host.startswith("[") else cfg.host
    lines = [f"openai-shim serving http://{shown}:{server.port}/v1",
             "clients must send the bearer key" if cfg.api_key
             else "no key set: loopback requests only",
             "plan login: on — a provider with no API key uses your CLI's own sign-in; your "
             "provider's terms apply" if cfg.plan_login
             else "plan login: off — providers run only on their API keys"]
    for name, provider in server.router.providers.items():
        tag = " (default)" if name == server.router.default else ""
        lines.append(f"{name}{tag}: models {', '.join(provider.models())}")
        if not server.available.get(name):
            lines.append(f"WARNING: {name} cannot run, so requests to {name}/... will fail: "
                         f"{provider.unready().message}")
    return lines


async def _serve(config: ServerConfig, router: Router) -> None:
    server = Server(config, router)
    await server.start()
    for line in _banner(server):
        LOG.info("%s", line)
    main_task = asyncio.current_task()
    if os.name == "posix" and main_task is not None:
        # SIGTERM should stop the children too, which cancelling the main task does.
        with contextlib.suppress(NotImplementedError, RuntimeError):
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, main_task.cancel)
    try:
        await server.serve_forever()
    finally:
        await server.close()


def _server_key(choice: str | None) -> tuple[str | None, bool]:
    """The key clients must send, and whether `--key auto` made it just now.

    It comes from the environment, which keeps one key across restarts, or from `--key auto`,
    which makes a new one every start. Both at once is refused rather than guessed at.
    """
    from_env = (os.environ.get(API_KEY_ENV) or "").strip() or None
    if choice != "auto":
        return from_env, False
    if from_env:
        raise ConfigError(f"--key auto and {API_KEY_ENV} are both set: use one of them.")
    return secrets.token_hex(24), True


def _cmd_serve(args: argparse.Namespace) -> int:
    if not 0 < args.max_body_mb < math.inf:  # also false for nan
        raise ConfigError("--max-body-mb must be a positive, finite number.")
    api_key, made = _server_key(args.key)
    settings = load_toml(args.config) if args.config else Settings()
    env_plan_login = plan_login_from_env()  # read always, so a bad value is refused even with the flag
    settings = with_overrides(
        settings, default_provider=args.default_provider, bins=args.bin, models=args.models,
        efforts=args.effort,
        plan_login=env_plan_login if args.plan_login is None else args.plan_login)
    config = ServerConfig(
        host=args.host, port=args.port, api_key=api_key, plan_login=settings.plan_login,
        timeout_s=args.timeout, max_concurrency=args.max_concurrency,
        max_body_bytes=int(args.max_body_mb * 1024 * 1024))
    router = build_router(settings, only=args.only, pass_env=args.pass_env)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stderr)
    if made:  # once, after every flag is accepted; plain stderr, never a log record
        print(f"openai-shim: API key for this run: {api_key}  (clients send it as their API "
              f"key; set {API_KEY_ENV} to keep one across restarts)", file=sys.stderr, flush=True)
    try:
        asyncio.run(_serve(config, router))
    except asyncio.CancelledError:
        return 0
    except OSError as exc:
        raise ConfigError(
            f"Could not listen on {config.host}:{config.port}: {exc.strerror or exc}") from exc
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"openai-shim: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
