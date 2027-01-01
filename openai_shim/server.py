"""HTTP/1.1 and server-sent events in front of the providers. Standard library only.

An asyncio server that speaks just enough HTTP for JSON requests and SSE, one request per
connection. It knows `Event`, never a vendor: `wire.py` decides what a request means and the
providers run the CLIs. The command line is `cli.py`.

What it guards:

  * Loopback by default. Binding anywhere else needs OPENAI_SHIM_API_KEY, compared in
    constant time, and plan login off. With no key, a request must carry a loopback `Host`
    header (a page rebinding its DNS name to 127.0.0.1 cannot) and a JSON content type (a
    cross-origin form post cannot).
  * Bodies are capped, header, body and write waits are timed, and a run has a wall-clock
    limit.
  * A client that goes away, stops reading or times out stops the CLI and everything it
    started.
  * Prompts and keys are never logged.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import json
import logging
import math
import re
import shutil
import socket
import tempfile
import time
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any
from urllib.parse import unquote, urlsplit

from .config import ConfigError
from .proc import SERVER_KEY_ENV as API_KEY_ENV
from .providers.base import ContentDelta, Done, Error, TextDelta, ToolUse, Usage
from .router import Router
from .wire import (
    SSE_DONE,
    ApiError,
    api_error,
    chunk_body,
    completion_body,
    model_object,
    models_body,
    new_completion_id,
    parse_chat_request,
    parse_tool_reply,
    sse_event,
    tool_call_wire,
)

LOG = logging.getLogger("openai_shim.server")

DEFAULT_PORT = 8765
HEAD_TIMEOUT_S = 30.0
BODY_TIMEOUT_S = 60.0
WRITE_TIMEOUT_S = 30.0  # one write to a client that is not reading
HEALTH_CACHE_S = 30.0  # how long /health reuses what the providers' probes said
MAX_HEAD_BYTES = 64 * 1024
KEEPALIVE_S = 15.0
_ERROR_DRAIN_S = 5.0
_LINGER_MAX_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    api_key: str | None = None  # bearer key clients must send; None means loopback only
    plan_login: bool = False  # a provider may use its CLI's own sign-in; means loopback only, key or not
    timeout_s: float = 600.0  # wall clock for one run, queueing excluded
    max_body_bytes: int = 8 * 1024 * 1024
    max_concurrency: int = 4

    def __post_init__(self) -> None:  # validated once, whoever builds it
        if self.plan_login and not is_loopback(self.host):
            raise _plan_login_exposed(self.host)
        if not is_loopback(self.host) and not self.api_key:
            raise ConfigError(
                f"Refusing to listen on {self.host!r} without a key. Anything that can "
                f"reach this port would use your provider account. Set {API_KEY_ENV} to a long "
                f"random string, or use --host 127.0.0.1.")
        if not 0 <= self.port <= 65535:
            raise ConfigError(f"--port must be between 0 and 65535, got {self.port}.")
        if not 0 < self.timeout_s < math.inf:  # also false for nan
            raise ConfigError("--timeout must be a positive, finite number of seconds.")
        if self.max_concurrency < 1 or self.max_body_bytes < 1:
            raise ConfigError("--max-concurrency and --max-body-mb must be positive.")


def _plan_login_exposed(host: str) -> ConfigError:
    return ConfigError(
        f"Refusing to listen on {host!r} with plan sign-in on, because other machines could then "
        f"use your own plan: use --host 127.0.0.1, or --no-plan-login and the provider's API key.")


def is_loopback(host: str) -> bool:
    """Whether a bind address only accepts connections from this machine."""
    host = host.strip().strip("[]").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# ------------------------------------------------------------------------------- HTTP

_DIGITS = re.compile(r"[0-9]{1,18}")  # 18 keeps int() well inside any limit
_HEX = re.compile(rb"[0-9A-Fa-f]{1,16}")


class _Request:
    def __init__(self, method: str, target: str, headers: dict[str, str]) -> None:
        self.method = method
        self.headers = headers
        self.body_read = False  # so an early error knows whether to drain the body
        if target.startswith("/"):
            path = target.split("?", 1)[0]
        else:  # absolute-form, as a proxy-minded client sends it: http://host:port/v1/models
            try:
                path = urlsplit(target).path
            except ValueError:
                raise ApiError(400, "Malformed request target.") from None
        # Clients differ on whether their base URL ends in /v1; accept both.
        self.path = path[3:] if path.startswith("/v1/") else path

    @property
    def content_length(self) -> int | None:
        raw = self.headers.get("content-length")
        if raw is None:
            return None
        if not _DIGITS.fullmatch(raw):  # not str.isdigit(): it takes "²" and Arabic-Indic digits
            raise ApiError(400, "Invalid Content-Length header.")
        return int(raw)


async def _read_head(reader: asyncio.StreamReader) -> _Request | None:
    """The request line and headers, or None if the client connected and said nothing."""
    try:
        line = await reader.readline()
        if not line:
            return None
        total = len(line)
        parts = line.decode("latin-1").rstrip("\r\n").split(" ")
        if len(parts) != 3 or not parts[2].startswith("HTTP/1."):
            raise ApiError(400, "Malformed request line.")
        headers: dict[str, str] = {}
        while True:
            raw = await reader.readline()
            total += len(raw)
            if total > MAX_HEAD_BYTES:
                raise ApiError(431, "Request headers are too large.")
            if raw in (b"\r\n", b"\n"):
                break
            name, sep, value = raw.decode("latin-1").partition(":")
            if not raw or not sep:
                raise ApiError(400, "Malformed header.")
            headers[name.strip().lower()] = value.strip()
    except ValueError:  # a line longer than the reader's limit
        raise ApiError(431, "Request headers are too large.") from None
    return _Request(parts[0].upper(), parts[1], headers)


async def _read_chunked(reader: asyncio.StreamReader, limit: int) -> bytes:
    body = bytearray()
    while True:
        digits = (await reader.readline()).split(b";", 1)[0].strip()  # an extension is ignored
        if not _HEX.fullmatch(digits):  # not int(..., 16): it takes "-5", "0x5" and "5_0"
            raise ApiError(400, "Malformed chunked body.")
        size = int(digits, 16)
        if size == 0:
            while (await reader.readline()) not in (b"\r\n", b"\n", b""):
                pass  # trailers
            return bytes(body)
        if len(body) + size > limit:
            raise _too_large(limit)
        body += await reader.readexactly(size)
        await reader.readline()


def _too_large(limit: int) -> ApiError:
    return ApiError(413, f"The request body is larger than the {limit}-byte limit.",
                    code="request_too_large")


async def _discard(reader: asyncio.StreamReader, remaining: int) -> None:
    """Read and drop a body we refused, so closing does not reset the client mid-send."""
    while remaining > 0:
        chunk = await reader.read(min(remaining, 65536))
        if not chunk:
            return
        remaining -= len(chunk)


def _head_bytes(status: int, headers: dict[str, str]) -> bytes:
    lines = [f"HTTP/1.1 {status} {HTTPStatus(status).phrase}"]
    lines += [f"{name}: {value}" for name, value in headers.items()]
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")


async def _send_json(
    writer: asyncio.StreamWriter, status: int, body: dict, headers: dict[str, str] | None = None,
) -> None:
    payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    head = {"Content-Type": "application/json", "Content-Length": str(len(payload)),
            "Connection": "close", **(headers or {})}
    writer.write(_head_bytes(status, head) + payload)
    await _flush(writer)


async def _write_chunk(writer: asyncio.StreamWriter, payload: bytes) -> None:
    writer.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n")
    await _flush(writer)


async def _flush(writer: asyncio.StreamWriter) -> None:
    """`drain()`, bounded: a client that stops reading is dropped, not waited for."""
    try:
        await asyncio.wait_for(writer.drain(), WRITE_TIMEOUT_S)
    except TimeoutError:
        # close() would wait for the buffer to empty, which it never will.
        writer.transport.abort()
        raise ConnectionError("The client stopped reading.") from None


def _ignored_header(names: set[str]) -> dict[str, str]:
    """`X-Ignored-Params`, with names made safe to put in a header (they are client input)."""
    if not names:
        return {}
    clean = [re.sub(r"[^A-Za-z0-9_.\[\]-]", "?", name)[:64] for name in sorted(names)[:50]]
    return {"X-Ignored-Params": ", ".join(clean)}


# --------------------------------------------------------------------------- server

_END = object()
_IDLE = object()
_DISCONNECTED = object()


class _Pump:
    """One provider run in its own task, its events handed out through a queue.

    The handler can then wait on the run, the client and a keep-alive timer at once, and
    stop the run without abandoning it.
    """

    def __init__(self, events) -> None:
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self.task = asyncio.create_task(self._drain(events))

    async def _drain(self, events) -> None:
        try:
            async for event in events:
                self.queue.put_nowait(event)
        except Exception:
            LOG.exception("provider failed")
            self.queue.put_nowait(Error("internal", "The provider failed unexpectedly."))
        finally:
            with contextlib.suppress(Exception):
                await events.aclose()
            self.queue.put_nowait(_END)

    async def stop(self) -> None:
        """Cancel the run and wait for the provider to stop its child."""
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)


class Server:
    """The OpenAI-compatible endpoint. `await start()`, then `serve_forever()` or `close()`."""

    def __init__(self, config: ServerConfig, router: Router) -> None:
        self.config = config
        self.router = router
        self.port = config.port
        self.available: dict[str, bool] = {}
        self._server: asyncio.base_events.Server | None = None
        self._handlers: set[asyncio.Task] = set()
        self._sem = asyncio.Semaphore(config.max_concurrency)
        self._health: tuple[float, dict[str, bool]] | None = None  # (when, probe results)
        self._health_lock = asyncio.Lock()

    # -- lifecycle ---------------------------------------------------------------------

    async def start(self) -> None:
        if self.config.plan_login:  # `localhost` is only a name: a hosts file can point it elsewhere
            for *_, address in await asyncio.get_running_loop().getaddrinfo(
                    self.config.host, self.config.port, type=socket.SOCK_STREAM):
                if not is_loopback(address[0]):
                    raise _plan_login_exposed(address[0])
        providers = self.router.providers
        found = await asyncio.gather(*(p.probe() for p in providers.values()))
        self.available = dict(zip(providers, found, strict=True))
        self._server = await asyncio.start_server(
            self._on_connect, self.config.host, self.config.port, limit=MAX_HEAD_BYTES)
        self.port = self._server.sockets[0].getsockname()[1]

    async def serve_forever(self) -> None:
        assert self._server is not None
        await self._server.serve_forever()

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
        for task in list(self._handlers):
            task.cancel()
        if self._handlers:
            await asyncio.gather(*self._handlers, return_exceptions=True)
        if self._server is not None:
            await self._server.wait_closed()

    # -- one connection ----------------------------------------------------------------

    async def _on_connect(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        task = asyncio.current_task()
        assert task is not None
        self._handlers.add(task)
        started = time.monotonic()
        label, status = "-", 0
        request: _Request | None = None
        try:
            try:
                request = await asyncio.wait_for(_read_head(reader), HEAD_TIMEOUT_S)
                if request is None:
                    return
                label = f"{request.method} {request.path}"
                status = await self._dispatch(request, reader, writer)
            except ApiError as err:
                status = err.status
                await _send_json(writer, err.status, err.body(),
                                 {"Connection": "close", **err.headers})
                await self._linger(reader, request)
            except TimeoutError:
                status = 408
                await _send_json(writer, 408, ApiError(
                    408, "Timed out waiting for the request.").body())
        except (ConnectionError, asyncio.IncompleteReadError):
            status = status or 499
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.exception("unhandled error serving %s", label)
            status = 500
            with contextlib.suppress(Exception):
                await _send_json(writer, 500, ApiError(
                    500, "Internal server error.", type="server_error").body())
        finally:
            if request is not None:
                LOG.info("%s -> %s in %.2fs", label, status, time.monotonic() - started)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            self._handlers.discard(task)

    async def _linger(self, reader: asyncio.StreamReader, request: _Request | None) -> None:
        """After an error that left the body unread, take it off the wire before closing.

        Closing a socket with unread data in it resets the connection, and the reset can
        destroy the response the client had not yet read.
        """
        if request is None or request.body_read:
            return
        with contextlib.suppress(Exception):
            length = request.content_length or 0
            await asyncio.wait_for(_discard(reader, min(length, _LINGER_MAX_BYTES)),
                                   _ERROR_DRAIN_S)

    # -- routing -----------------------------------------------------------------------

    def _check_host(self, request: _Request) -> None:
        """Without a key, only loopback names are served (defeats DNS rebinding)."""
        if self.config.api_key:
            return
        host = request.headers.get("host", "")
        name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        if not host or is_loopback(name) or name.lower() == self.config.host.lower():
            return
        raise ApiError(
            403, f"Host {host!r} is not allowed. Without an API key this server only answers "
                 f"to localhost. To use another name, such as host.docker.internal, set "
                 f"{API_KEY_ENV} (or start with --key auto) and send it as the bearer key.",
            code="host_not_allowed")

    def _check_auth(self, request: _Request) -> None:
        key = self.config.api_key
        if not key:
            return
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        challenge = {"WWW-Authenticate": "Bearer"}
        if scheme.lower() != "bearer" or not token.strip():
            raise ApiError(
                401, "You didn't provide an API key. Send it as 'Authorization: Bearer <key>'.",
                code="invalid_api_key", headers=challenge)
        if not hmac.compare_digest(token.strip().encode(), key.encode()):
            raise ApiError(401, "Incorrect API key provided.", code="invalid_api_key",
                           headers=challenge)

    async def _dispatch(
        self, request: _Request, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
    ) -> int:
        method, path = request.method, request.path
        self._check_host(request)

        if path == "/health":
            self._allow(method, "GET")
            self._check_auth(request)
            up = await self._probed()
            # Still a 200 when nothing can run, so a liveness probe passes: the server is up.
            await _send_json(writer, 200, {
                "status": "ok" if any(up.values()) else "degraded", "providers": up})
            return 200
        if path == "/models":
            self._allow(method, "GET")
            self._check_auth(request)
            up = await self._probed()
            # Only what a provider can run now, the same answer /health gives.
            listed = [(m, owner) for m, owner in self.router.models() if up.get(owner)]
            await _send_json(writer, 200, models_body(listed, self.router.windows()))
            return 200
        if path.startswith("/models/"):
            self._allow(method, "GET")
            self._check_auth(request)
            name = unquote(path[len("/models/"):])
            provider, local = self.router.resolve(name)
            if not (await self._probed()).get(provider.name):
                raise ApiError(
                    404, f"The model {name!r} is not available: the {provider.name} CLI cannot "
                         f"be run (GET /health says which providers can).",
                    param="model", code="model_not_found")
            window = getattr(provider, "context_length", None)
            await _send_json(writer, 200, model_object(name, provider.name, window(local) if window else None))
            return 200
        if path == "/chat/completions":
            self._allow(method, "POST")
            self._check_auth(request)
            return await self._chat(request, reader, writer)
        raise ApiError(404, f"Unknown route {method} {path}.", code="not_found")

    async def _probed(self) -> dict[str, bool]:
        """What each provider's probe says, reused for HEALTH_CACHE_S so that polling /health
        never starts a CLI more than once per window."""
        async with self._health_lock:
            if self._health is None or time.monotonic() - self._health[0] >= HEALTH_CACHE_S:
                providers = self.router.providers
                found = await asyncio.gather(*(p.probe() for p in providers.values()))
                self._health = (time.monotonic(), dict(zip(providers, found, strict=True)))
            return dict(self._health[1])

    @staticmethod
    def _allow(method: str, allowed: str) -> None:
        if method != allowed:
            raise ApiError(405, f"Use {allowed} for this route.", code="method_not_allowed",
                           headers={"Allow": allowed})

    # -- chat completions --------------------------------------------------------------

    async def _read_json(self, request: _Request, reader, writer) -> Any:
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype != "application/json" and not ctype.endswith("+json"):
            raise ApiError(415, "Content-Type must be application/json.",
                           code="unsupported_media_type")
        limit = self.config.max_body_bytes
        if "chunked" in request.headers.get("transfer-encoding", "").lower():
            if request.headers.get("expect", "").lower() == "100-continue":
                writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                await _flush(writer)
            raw = await asyncio.wait_for(_read_chunked(reader, limit), BODY_TIMEOUT_S)
            request.body_read = True
        else:
            length = request.content_length
            if length is None:
                raise ApiError(411, "Content-Length is required.", code="length_required")
            if length > limit:
                raise _too_large(limit)
            if request.headers.get("expect", "").lower() == "100-continue":
                writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                await _flush(writer)
            raw = await asyncio.wait_for(reader.readexactly(length), BODY_TIMEOUT_S)
        request.body_read = True
        try:
            return json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ApiError(400, f"The request body is not valid JSON: {exc.__class__.__name__}.",
                           code="invalid_json") from None

    async def _chat(self, request: _Request, reader, writer) -> int:
        chat = parse_chat_request(await self._read_json(request, reader, writer))
        provider, local = self.router.resolve(chat.model)
        if not await provider.probe():
            raise api_error(provider.unready())
        if chat.tools is not None and not provider.supports_tools:
            raise ApiError(
                400, f"Tool calls are not supported by {provider.name} yet. Use a model from a "
                     f"provider that supports them, or remove 'tools'.", param="tools",
                code="unsupported_parameter")
        req = chat.request(local, stream=chat.stream and provider.streams_tokens,
                           tool_schema=provider.tool_schema)
        headers = _ignored_header({*chat.ignored, *provider.ignored(req)})

        disconnected = asyncio.create_task(self._watch_disconnect(reader))
        try:
            acquire = asyncio.ensure_future(self._sem.acquire())
            await asyncio.wait({acquire, disconnected}, return_when=asyncio.FIRST_COMPLETED)
            if not acquire.done():
                acquire.cancel()
                return 499
            try:
                return await self._run(chat, provider, req, headers, disconnected, writer)
            finally:
                self._sem.release()
        finally:
            disconnected.cancel()

    @staticmethod
    async def _watch_disconnect(reader: asyncio.StreamReader) -> None:
        """Finishes when the client closes its end. Anything it sends meanwhile is dropped.

        A client that half-closes (shutdown of its write side) after the body counts as gone:
        telling that from a full close needs a write, and a run is not worth finishing for a
        client that left.
        """
        with contextlib.suppress(ConnectionError, asyncio.IncompleteReadError):
            while await reader.read(4096):
                pass

    async def _run(self, chat, provider, req, headers, disconnected, writer) -> int:
        cwd = tempfile.mkdtemp(prefix="openai-shim-")
        # The clock starts here, so time spent queued for a slot does not count.
        pump = _Pump(provider.run(req, cwd, time.monotonic() + self.config.timeout_s))
        try:
            respond = self._respond_stream if chat.stream else self._respond_json
            return await respond(chat, pump, headers, disconnected, writer)
        finally:
            await pump.stop()  # the CLI and its children are gone before the directory is
            shutil.rmtree(cwd, ignore_errors=True)

    @staticmethod
    async def _next(pump: _Pump, disconnected: asyncio.Task, timeout: float | None) -> Any:
        getter = asyncio.ensure_future(pump.queue.get())
        try:
            done, _ = await asyncio.wait(
                {getter, disconnected}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            getter.cancel()
            raise
        if getter in done:
            item = getter.result()
            if item is _END:  # a provider that stops without Done or Error broke its contract
                return Error("internal", "The provider ended without finishing the reply.")
            return item
        getter.cancel()
        return _DISCONNECTED if disconnected in done else _IDLE

    @staticmethod
    def _log_usage(chat, usage: Usage | None) -> None:
        if usage is not None:  # counts only: what the thinking costs is measured from these lines
            LOG.info("model=%s effort=%s prompt_tokens=%d cached_tokens=%d completion_tokens=%d "
                     "reasoning_tokens=%d", chat.model, chat.effort or "default", usage.prompt_tokens,
                     usage.cached_tokens, usage.completion_tokens, usage.reasoning_tokens)

    async def _respond_json(self, chat, pump, headers, disconnected, writer) -> int:
        text: list[str] = []
        uses: list[ToolUse] = []
        usage: Usage | None = None
        while True:
            item = await self._next(pump, disconnected, None)
            if item is _DISCONNECTED:
                return 499
            if isinstance(item, TextDelta):
                text.append(item.text)
            elif isinstance(item, ToolUse):
                uses.append(item)
            elif isinstance(item, Usage):
                usage = item
            elif isinstance(item, Error):
                raise api_error(item)
            elif isinstance(item, Done):
                break
        self._log_usage(chat, usage)
        content: str | None = "".join(text)
        calls = ()
        if chat.tools is not None:
            content, calls = parse_tool_reply(content, chat.tools, uses)
        body = completion_body(id=new_completion_id(), model=chat.model, content=content,
                               usage=usage, tool_calls=calls)
        await _send_json(writer, 200, body, headers)
        return 200

    async def _respond_stream(self, chat, pump, headers, disconnected, writer) -> int:
        out = _SseOut(writer, chat, headers)
        usage: Usage | None = None
        held: list[str] = []  # a tool reply is one JSON document: it is parsed whole, then sent
        spoken = False  # `content` words already went out as ContentDeltas: `finish` must not send them again
        uses: list[ToolUse] = []
        try:
            while True:
                item = await self._next(pump, disconnected, KEEPALIVE_S)
                if item is _DISCONNECTED:
                    return 499
                if item is _IDLE:
                    await out.keep_alive()
                elif isinstance(item, ContentDelta):
                    spoken = True
                    await out.send(delta={"content": item.text})
                elif isinstance(item, TextDelta):
                    if chat.tools is not None:
                        held.append(item.text)
                    elif item.text:
                        await out.send(delta={"content": item.text})
                elif isinstance(item, ToolUse):
                    uses.append(item)
                elif isinstance(item, Usage):
                    usage = item
                elif isinstance(item, Error):
                    return await out.fail(api_error(item))
                elif isinstance(item, Done):
                    break
            content, calls = None, ()
            if chat.tools is not None:
                try:
                    content, calls = parse_tool_reply("".join(held), chat.tools, uses)
                except ApiError as error:
                    return await out.fail(error)
            await out.finish(None if spoken else content, calls, usage)
            self._log_usage(chat, usage)
            return 200
        except ConnectionError:
            return 499


class _SseOut:
    """A streamed completion being written. The status line goes out with the first chunk."""

    def __init__(self, writer: asyncio.StreamWriter, chat, headers: dict[str, str]) -> None:
        self.writer, self.chat, self.headers = writer, chat, headers
        self.ident, self.created = new_completion_id(), int(time.time())
        self.committed = False

    def _event(self, **fields) -> bytes:
        return sse_event(chunk_body(
            id=self.ident, model=self.chat.model, created=self.created,
            with_usage_field=self.chat.include_usage, **fields))

    async def commit(self) -> None:
        """Send the status line and the role chunk, once. After this the status is 200."""
        if self.committed:
            return
        self.committed = True
        self.writer.write(_head_bytes(200, {
            "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache",
            "Transfer-Encoding": "chunked", "Connection": "close", "X-Accel-Buffering": "no",
            **self.headers}))
        await _write_chunk(self.writer, self._event(delta={"role": "assistant", "content": ""}))

    async def send(self, **fields) -> None:
        await self.commit()
        await _write_chunk(self.writer, self._event(**fields))

    async def keep_alive(self) -> None:
        await self.commit()
        await _write_chunk(self.writer, b": keep-alive\n\n")

    async def fail(self, error: ApiError) -> int:
        if not self.committed:
            raise error  # nothing sent yet, so it can still be a real HTTP error
        await _write_chunk(self.writer, sse_event(error.body()) + SSE_DONE)
        await _write_chunk(self.writer, b"")
        return error.status

    async def finish(self, content: str | None, calls, usage: Usage | None) -> None:
        await self.commit()
        if content:
            await self.send(delta={"content": content})
        for index, call in enumerate(calls):
            await self.send(delta={"tool_calls": [tool_call_wire(call, index)]})
        await self.send(delta={}, finish_reason="tool_calls" if calls else "stop")
        if self.chat.include_usage and usage is not None:  # unknown is absent, never 0 tokens
            await _write_chunk(self.writer, sse_event(chunk_body(
                id=self.ident, model=self.chat.model, created=self.created, usage=usage)))
        await _write_chunk(self.writer, SSE_DONE)
        await _write_chunk(self.writer, b"")
