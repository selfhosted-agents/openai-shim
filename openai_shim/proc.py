"""Running a vendor CLI: the one module that spawns, reads and kills processes."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
import tempfile
import time
from collections.abc import AsyncIterator, Iterable, Sequence

LINE_LIMIT = 32 * 1024 * 1024  # one output record; beyond this is an error, not memory pressure
SERVER_KEY_ENV = "OPENAI_SHIM_API_KEY"

# Suffixes rather than a list: the next credential someone exports is likelier to be spelled
# SOMETHING_TOKEN than to be added to a list nobody updates.
_SECRET_SUFFIXES = (
    "_TOKEN", "_SECRET", "_API_KEY", "_APIKEY", "_PASSWORD", "_CREDENTIALS",
    "_PRIVATE_KEY", "_ACCESS_KEY",
)


class LineTooLong(Exception):
    pass


def child_env(keep: Iterable[str] = ()) -> dict[str, str]:
    """This process's environment minus credentials, except the names in `keep`.

    The server's own key is never passed on, whatever `keep` says.
    """
    kept = {name.upper() for name in keep}
    return {
        name: value for name, value in os.environ.items()
        if name.upper() != SERVER_KEY_ENV
        and (name.upper() in kept or not name.upper().endswith(_SECRET_SUFFIXES))
    }


def flags_in(help_text: str) -> frozenset[str]:
    """Every `--long-flag` a CLI's `--help` text mentions."""
    return frozenset(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", help_text))


async def run_quiet(
    argv: Sequence[str], *, env: dict[str, str], timeout: float = 20.0,
) -> tuple[int, str] | None:
    """Run a short command with no stdin: (exit code, stdout), or None if it cannot run in time."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, env=env, cwd=tempfile.gettempdir())
    except OSError:
        return None
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        return None
    return proc.returncode if proc.returncode is not None else -1, out.decode(errors="replace")


async def probe_help(
    binary: str, timeout: float = 20.0, args: Sequence[str] = (),
) -> frozenset[str] | None:
    """The flags `binary [args] --help` lists, or None if it cannot be run.

    `args` is a subcommand when the flags that matter belong to it (`codex exec --help`).
    """
    done = await run_quiet([binary, *args, "--help"], env=child_env(), timeout=timeout)
    if done is None:
        return None
    return flags_in(done[1]) or None


class Child:
    """A running CLI, leader of its own process group."""

    def __init__(self, proc: asyncio.subprocess.Process) -> None:
        self.proc = proc

    async def lines(self, deadline: float) -> AsyncIterator[bytes]:
        """Stdout lines until EOF. Raises TimeoutError once `deadline` has passed."""
        assert self.proc.stdout is not None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            try:
                line = await asyncio.wait_for(self.proc.stdout.readline(), remaining)
            except ValueError:
                raise LineTooLong from None
            if not line:
                return
            yield line

    async def stderr_tail(self, limit: int = 2000) -> str:
        """The end of stderr. Call after `stop()`: it reads to EOF."""
        if self.proc.stderr is None:
            return ""
        try:
            raw = await asyncio.wait_for(self.proc.stderr.read(), 2)
        except Exception:
            return ""
        return raw.decode(errors="replace").strip()[-limit:]

    async def stop(self) -> None:
        """SIGTERM the group, SIGKILL it after about a second, then reap the leader."""
        self._signal(signal.SIGTERM)
        for _ in range(20):
            if self.proc.returncode is not None and not self._group_alive():
                break
            await asyncio.sleep(0.05)
        else:
            self._signal(signal.SIGKILL)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.proc.wait(), 5)

    def _signal(self, sig: int) -> None:
        # The group is signalled even if the leader has exited: its children can outlive it.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            if os.name == "posix":
                os.killpg(self.proc.pid, sig)
            else:
                self.proc.kill()

    def _group_alive(self) -> bool:
        if os.name != "posix":
            return self.proc.returncode is None
        try:
            os.killpg(self.proc.pid, 0)
        except (ProcessLookupError, PermissionError):
            return False
        return True


async def spawn(
    argv: list[str], *, cwd: str | None, env: dict[str, str], prompt: str, deadline: float,
) -> Child:
    """Start `argv` in its own process group and send it `prompt` on stdin, then close it.

    Stdin, not argv: the prompt stays out of the process list, under the per-argument size
    limit, and cannot be read as an option when it starts with a dash.
    """
    proc = await asyncio.create_subprocess_exec(
        *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, cwd=cwd, env=env, limit=LINE_LIMIT,
        start_new_session=os.name == "posix")
    child = Child(proc)
    assert proc.stdin is not None
    try:
        # A child that exits before reading breaks the pipe; its exit says why.
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            proc.stdin.write(prompt.encode())
            await asyncio.wait_for(proc.stdin.drain(), max(deadline - time.monotonic(), 0.001))
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            proc.stdin.close()
            await proc.stdin.wait_closed()
    except BaseException:
        await child.stop()
        raise
    return child
