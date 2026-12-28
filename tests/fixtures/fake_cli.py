#!/usr/bin/env python3
"""A stand-in for a vendor CLI: replays a recorded transcript and records how it was called.

Tests point a provider's `bin` at this file. It needs no network and no login. Everything is
steered by environment variables, which reach it through the provider's scrubbed environment
only if their names do not look like credentials.

    FAKE_CLI_FLAGS       comma-separated flags to list in --help; any other --flag is rejected
    FAKE_CLI_HIDDEN      flags accepted but absent from --help
    FAKE_CLI_OMIT        flags to drop from --help and reject, like an older CLI
    FAKE_CLI_TRANSCRIPT  a .jsonl file to replay, one line per record
    FAKE_CLI_LOG         append one JSON line at start and at end to this file; the start line
                         also holds the file named by --output-schema, parsed, as "output_schema",
                         and the text of the file named by --system-prompt-file, as "system_prompt"
    FAKE_CLI_DELAY       seconds between records (default 0)
    FAKE_CLI_MODE        replay (default) | fail | hang | orphan
                         fail: replay, write FAKE_CLI_STDERR to stderr, exit FAKE_CLI_EXIT
                         hang: print one record, start a grandchild, then sleep
                         orphan: start a silent grandchild in the same group, then exit
    FAKE_CLI_PIDS        in hang and orphan mode, write {"child": pid, "grandchild": pid} here
    FAKE_CLI_LOGIN_EXIT  exit code of `login status` (default 0, signed in); it is logged as a
                         "login_status" event, never as a "start", so it is not counted as a run
"""

import json
import os
import subprocess
import sys
import time


def split(name):
    return [f for f in os.environ.get(name, "").split(",") if f]


def log(event, **fields):
    path = os.environ.get("FAKE_CLI_LOG")
    if path:
        record = {"event": event, "pid": os.getpid(), "time": time.time()}
        record.update(fields)
        with open(path, "a") as handle:
            handle.write(json.dumps(record) + "\n")


def grandchild(quiet):
    out = subprocess.DEVNULL if quiet else None
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                             stdin=subprocess.DEVNULL, stdout=out, stderr=out)
    path = os.environ.get("FAKE_CLI_PIDS")
    if path:
        with open(path, "w") as handle:
            json.dump({"child": os.getpid(), "grandchild": child.pid}, handle)


def main(argv):
    omitted = split("FAKE_CLI_OMIT")
    listed = [f for f in split("FAKE_CLI_FLAGS") if f not in omitted]
    known = listed + [f for f in split("FAKE_CLI_HIDDEN") if f not in omitted]

    if "--help" in argv:
        devnull = os.fstat(0).st_rdev == os.stat(os.devnull).st_rdev
        log("help", argv=argv, env=sorted(os.environ), stdin_is_devnull=devnull)
        print("Usage: fake [options] [prompt]\n\nOptions:")
        for flag in listed:
            print("  " + flag + " <value>    (fake)")
        return 0
    if argv[:2] == ["login", "status"]:
        log("login_status", env=sorted(os.environ))
        return int(os.environ.get("FAKE_CLI_LOGIN_EXIT", "0"))
    for arg in argv:
        if arg.startswith("--") and arg not in known:
            sys.stderr.write("error: unknown option '" + arg + "'\n")
            return 1

    stdin = sys.stdin.read()
    # The server deletes the working directory after the run, so what the CLI was handed is
    # read now, for a test to look at afterwards.
    output_schema = None
    if "--output-schema" in argv[:-1]:
        try:
            with open(argv[argv.index("--output-schema") + 1]) as handle:
                output_schema = json.load(handle)
        except (OSError, ValueError):
            pass
    system_prompt = None
    if "--system-prompt-file" in argv[:-1]:
        try:
            with open(argv[argv.index("--system-prompt-file") + 1]) as handle:
                system_prompt = handle.read()
        except OSError:
            pass
    log("start", argv=argv, stdin=stdin, cwd=os.getcwd(), env=sorted(os.environ),
        output_schema=output_schema, system_prompt=system_prompt)

    lines = []
    transcript = os.environ.get("FAKE_CLI_TRANSCRIPT")
    if transcript:
        with open(transcript) as handle:
            lines = [ln.rstrip("\n") for ln in handle if ln.strip()]

    mode = os.environ.get("FAKE_CLI_MODE", "replay")
    if mode == "orphan":
        grandchild(quiet=True)
        return 0
    if mode == "hang":
        print(lines[0] if lines else "{}")
        sys.stdout.flush()
        grandchild(quiet=False)
        time.sleep(120)
        return 0

    delay = float(os.environ.get("FAKE_CLI_DELAY", "0"))
    for line in lines:
        print(line)
        sys.stdout.flush()
        if delay and mode == "replay":
            time.sleep(delay)
    if mode == "fail":
        sys.stderr.write(os.environ.get("FAKE_CLI_STDERR", "") + "\n")
        log("end")
        return int(os.environ.get("FAKE_CLI_EXIT", "1"))
    log("end")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
