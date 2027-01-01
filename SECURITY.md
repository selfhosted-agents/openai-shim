# Security

`openai-shim` spawns subprocesses that hold your vendor credential, and an endpoint that spends it. Both are worth taking seriously.

## Reporting a vulnerability

Report privately, not in a public issue: use GitHub's **Security → Report a vulnerability** on this repository. There is no bug bounty. Please include the file and line, what you ran, and what happened.

## What the server guarantees

**1. It holds no credential of its own.** The only secret it reads is the optional server key, `OPENAI_SHIM_API_KEY`. The CLIs authenticate from their API key or, only if you start the server with `--plan-login`, their own sign-in; the server only checks that a key is set, and never prints or logs one.

**2. The server key stays on the server.** Clients send it as `Authorization: Bearer`, it is compared with `hmac.compare_digest`, and it is read from the environment, never a flag, so it is not in the process list. It is stripped from every child's environment whatever else is passed.

**3. Credentials are stripped from the child environment.** A child inherits your environment, and so does whatever the model shells out to. The server removes anything matching `*_TOKEN`, `*_SECRET`, `*_API_KEY`, `*_PASSWORD`, `*_CREDENTIALS`, `*_PRIVATE_KEY`, `*_ACCESS_KEY` before the spawn, except the provider's own credential (for Claude: `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, and with `--plan-login` also `CLAUDE_CODE_OAUTH_TOKEN`, which is otherwise dropped even if `--pass-env` names it; for Codex: `OPENAI_API_KEY`, `CODEX_API_KEY`, `CODEX_HOME`) and names you pass with `--pass-env`.

**4. Loopback only.** `--host` other than 127.0.0.1, `::1` or `localhost` is refused unless a key is set. With `--plan-login` (or its environment variable or config setting) it is refused even then, so a plan's sign-in is never served to another machine directly; a proxy or port forward you put in front is beyond what the server can see. Without a key a request must carry a loopback `Host` header (so a web page that rebinds its DNS name to 127.0.0.1 is refused) and `Content-Type: application/json` (so a cross-origin form post cannot fire a request blind). There is no CORS.

**5. A plain model, as far as the CLI allows.** Each provider runs its CLI for one turn with no project instructions or plugins, nothing saved, and never with a permission-bypass flag. Claude runs with its built-in tools off, in one fixed, empty folder, and its only MCP server is the shim's own tool bridge, which lists the client's tools and runs none of them. Codex has no way to remove all of its tools: it runs in a read-only sandbox that cannot ask for approval, with the features that add tools or reach outside switched off, so the sandbox is the guarantee and "no tools" is not. `tests/test_providers.py` checks the flags for every provider.

**6. Bounded.** Request bodies, header reads and body reads are capped and timed; a run has a wall-clock limit; concurrency is bounded. A client disconnect or timeout signals the CLI's whole process group.

**7. Prompts go on stdin**, so they are not in the process list, and they are never logged.

## What it does not guarantee

- **No TLS.** If the port is reachable over a network, put a TLS-terminating proxy in front and keep the key set.
- **A server key grants the same access as the API key or login behind it.** Treat it like one, and do not share a subscription login through it.
- **The CLI itself is not sandboxed.** The server confines what it is asked to do, not the process that holds the credential.

## Secrets in this repository

There are none, and there is nothing to carry one: no runtime dependencies, no config, and a test suite that runs against recorded transcripts and a fake CLI rather than a live account. The fixtures in `tests/fixtures/` are real CLI runs with filesystem paths and session ids scrubbed.
