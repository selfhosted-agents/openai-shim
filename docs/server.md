# The server

`openai-shim serve` answers `POST /v1/chat/completions`, `GET /v1/models` (and
`/v1/models/{id}`) and `GET /health` by running a vendor CLI once per request. The README has
the quick start; this page has the details.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | Address to bind. Anything but loopback needs `OPENAI_SHIM_API_KEY`, and is refused with plan login on, key or not. |
| `--port` | `8765` | Port; `0` picks a free one (the startup log prints it). |
| `--key auto` | | Make a random API key at start, print it once to stderr, and require it, in place of `OPENAI_SHIM_API_KEY` (both set is refused). A new key at every start; no flag leaves the default as it is. |
| `--timeout SECONDS` | `600` | Wall-clock limit for one run, queueing excluded. Positive and finite: `nan` and `inf` are refused. |
| `--max-concurrency N` | `4` | Runs at once. The rest wait, and a client that leaves while waiting is dropped. |
| `--max-body-mb MB` | `8` | Largest request body. Larger is a 413. Positive and finite. |
| `--config FILE` | | A TOML file, see below. |
| `--only PROVIDER` | all | Serve just this provider. |
| `--default-provider NAME` | first by name | Serves model ids that have no `provider/` prefix. |
| `--bin PROVIDER=PATH` | the CLI's name | The executable to run. Repeatable. |
| `--models PROVIDER=A,B` | the provider's own | Ids listed under `/v1/models`. Repeatable. |
| `--effort PROVIDER=LEVEL` | none | Effort used when a request sends no `reasoning_effort`. Repeatable. |
| `--plan-login`, `--no-plan-login` | off | Let a provider with no API key use its CLI's own plan sign-in. Check the provider's terms first ([README](../README.md#auth-and-terms)). Loopback only. Also `OPENAI_SHIM_PLAN_LOGIN` and `plan_login` in the config file; the flag wins over both. |
| `--pass-env NAME` | | Hand this environment variable to the CLIs despite its credential-like name, such as cloud credentials. Repeatable. |
| `-v` | | Debug logging, including each command line with the schema replaced by its size. |

The key clients must send is read from `OPENAI_SHIM_API_KEY` and is never accepted as a flag,
so it stays out of the process list (`--key auto` takes no secret: it makes one). It is not a provider's own credential (`ANTHROPIC_API_KEY`
and so on): that is what the CLI uses to reach its vendor.

`OPENAI_SHIM_PLAN_LOGIN` is read at start: `1`, `true` or `yes` (any case) turns plan login on, `0`, `false` or `no` turns it off, and anything else is refused. Unset or empty, it says nothing. The flag wins over the variable, and the variable over the config file, so each can turn off what a later one turned on. With none of them, plan login is off.

With plan login on, whichever of the three turned it on, the server starts only on a loopback address: `127.0.0.1`, `::1` or `localhost`. `0.0.0.0`, `::` and any other name or address are refused, even with `OPENAI_SHIM_API_KEY` set or a provider's API key present, and so is a `localhost` that resolves to another address.

`python -m openai_shim serve` works as well as the `openai-shim` script. A bad flag or config
is refused before anything listens, with exit code 2.

### config.toml

```toml
default_provider = "claude"
plan_login = false             # true: a provider with no API key may use its CLI's own sign-in

[providers.claude]
bin = "/opt/bin/claude"        # default: the name on PATH
models = ["sonnet", "opus"]    # ids listed under /v1/models; others still work
effort = "medium"              # Claude: none (no thinking), low to max. Codex: minimal to xhigh
```

Flags win over the file (and for `plan_login`, so does `OPENAI_SHIM_PLAN_LOGIN`). Unknown keys and providers are refused at start-up.

## Routing

The model id is split on the first `/`: `claude/sonnet` goes to the `claude` provider as
`sonnet`. An id with no `/` goes to the default provider. The id the client sent is echoed
back as `model`. An unknown prefix is a 404 `model_not_found`; an id that starts with
anything but a letter or digit, so could be read as a flag, is a 400.

`GET /health` returns `{"status": "ok", "providers": {"claude": true}}`. A provider is `false`
when its CLI cannot be run, or it has no API key and plan login is off (with `--plan-login`, Codex is
also `false` when it is not signed in). `status` is `"ok"` while
at least one provider can run and `"degraded"` when none can; both are HTTP 200, since the server
itself is up, so check the body, not the status code. `GET /v1/models` lists only the ids of
providers that can run, so it is empty when `/health` says `degraded`, and `GET /v1/models/{id}`
is a 404 `model_not_found` for a provider that cannot. When a key is set, `/health` needs it like
every other route. The answer is cached for 30 seconds, so a monitor that polls it starts each
provider's check (`--help`, and for Codex with `--plan-login` `login status`) at most once per window, however often
it asks. Installing a CLI needs no restart: a chat request looks again, and `/health` and
`/v1/models` catch up within the window.

The request target may be a path (`/v1/models`) or, as a proxy-minded client sends it, an
absolute URL (`http://host:port/v1/models`); the scheme and authority are ignored and the
`Host` header is what is checked. A base URL with or without `/v1` works.

## What a request becomes

The server parses the OpenAI request, picks the provider, and hands it a `Request`: the
model, the system prompt (every `system` and `developer` message, joined), the rendered
conversation, and the effort, schema and stream flags (with tools, the system prompt and schema
come from [the tool layer](#tool-calls)). The provider decides the command line
([the Claude one](providers.md#the-claude-provider)). Whatever the provider cannot honour is
named in `X-Ignored-Params`. Every run gets a new empty directory, deleted after the CLI and
everything it started has stopped. Text must be valid UTF-8: a lone surrogate such as
`"hi\ud800"` in a message, a tool call or a tool definition is a 400 `invalid_value` naming
the field.

### The transcript

A conversation with one user message is sent as it is. Otherwise every user and assistant
message is wrapped as `<m role="...">...</m>` and the prompt asks for a reply to the latest
user message. The tag is `m` unless a message already contains `<m` or `</m`, then `m1`,
`m2`, and so on, so a message cannot close its own turn or invent another speaker. The same
conversation always renders identically, so a growing history keeps a prefix a model cache can
reuse. The last message must be from the user, or a tool result.

With tool calls in the history, an assistant message adds a line `tool_call: {"id": ...,
"name": ..., "arguments": ...}` to its turn, and a `tool` message becomes
`<m role="tool">` with `tool_result: {"id": ...}` and then the result. The tag is chosen over
those lines too, so a result cannot forge a turn. The prompt then asks for a reply to the
latest message, not the latest user message. A conversation with no `tool` message renders
exactly as before.

## Tool calls

`tools` (function tools, at most 128, names of 1 to 64 letters, digits, `_` or `-`, no
duplicates), `tool_choice` (`auto`, `none`, `required` or one named function) and
`parallel_tool_calls` are handled by `openai_shim/tools.py`; a provider never sees them. The
server adds a block to the end of the system prompt (the tool list with descriptions and
parameter schemas, the one-JSON-object reply rule, and any `required`, forced-function or
one-call rule) and hands the provider a JSON Schema for the answer:
`{"content": string|null, "tool_calls": [{"name", "arguments"}]}`. `required` and a forced
function set `minItems: 1`, `parallel_tool_calls: false` sets `maxItems: 1`, and a forced
function leaves only that tool on offer.

How the tools reach the CLI is the provider's choice, `Provider.tool_schema`, which the server
passes to the request (`Chat.request`).

- **`"native"`** (Claude): the CLI gets the tools themselves, as the tools of one MCP server
  ([the Claude provider](providers.md#the-claude-provider)). There is no reply schema, and the
  system prompt adds only the rules a tool definition cannot carry.
- **`"string"`** (Codex): `--output-schema` is OpenAI's strict structured output, where every
  object is closed and lists all its properties, and a free-form object (a tool's arguments)
  cannot be written. So a call is `{"name": {"type": "string", "enum": [<offered names>]},
  "arguments": {"type": "string"}}`, the root and each call have `additionalProperties: false`
  and every property in `required`, and `arguments` is the argument object as JSON text. The
  parameters are in the prompt only: the CLI does not check them, and the server checks only
  that required arguments are there, so the client should validate arguments before running a tool. `minItems` and `maxItems` stay
  for `required` and `parallel_tool_calls: false`, and the reply is checked for both anyway.

The answer is parsed whole. Calls get fresh `call_` ids and `arguments` is the JSON text, an
object or a string that decodes to one being equally fine.
A reply that is not JSON, names a tool that was not offered, has arguments that are not an
object (or a string of JSON text for one), breaks `required` or `parallel_tool_calls: false`,
or has neither content nor a call is a **502 `upstream_invalid_tool_call`** that says why and
quotes the first 160 characters. There is no retry. `tools` with `response_format` is a 400,
and a provider that cannot do it (`supports_tools` false) answers 400 `unsupported_parameter`.

## Responses

A completion carries `id`, `object`, `created`, `model`, one choice with `finish_reason:
"stop"` (`"tool_calls"` when the message has tool calls), and `usage`. `prompt_tokens` includes cached tokens, also reported in
`prompt_tokens_details.cached_tokens`; `completion_tokens` includes thinking, also reported in
`completion_tokens_details.reasoning_tokens`. `x_cost_usd` is not part of the OpenAI schema: the
CLI's own cost figure, present only if it reports one. Each completion logs one `INFO` line of
these counts with the model and effort, never the prompt.

A stream is a role chunk, content chunks, a chunk with `finish_reason`, a usage chunk if
`stream_options.include_usage` is set, and `data: [DONE]`, with chunked transfer encoding. The
status line is held back until the first text arrives, so a run that fails before then (not
an API key, a bad model, a limit) is an ordinary HTTP error. If nothing has arrived after 15
seconds the stream starts anyway and sends `: keep-alive` comments; an error after that is
sent as an `error` event followed by `[DONE]`. A structured answer (`response_format`) is sent
as one chunk. With `tools` the calls are held until the reply is complete and parsed. Its words
stream as they are written where the provider streams tokens: Claude's text, or else the
`content` of its structured answer. When Claude writes the answer as text and then again as the
structured answer, the second copy is not sent, only anything it adds. Then come the content if
it was not streamed, one `delta.tool_calls` chunk per call (`index`, `id`,
`type`, `function.name` and the whole `function.arguments`), and a chunk with `finish_reason:
"tool_calls"`. An invalid reply is an ordinary HTTP 502 unless keep-alives have already
started the stream, when it is an `error` event.

## Errors

All errors are `{"error": {"message", "type", "param", "code"}}`. A provider reports a
failure as one of seven kinds, and the server maps it to a status; the `code` says more.

| Kind | Status | Default `code` | Other codes |
|---|---|---|---|
| `bad_request` | 400 | `bad_request` | `context_length_exceeded` (the CLI's own, or a `response_format` schema over 120 KiB for Claude), `invalid_json_schema`; `model_not_found` is sent as 404 |
| `auth` | 401 | `not_authenticated` | The provider has no API key and plan login is off: the message names the key to set. Also a login or key the CLI rejected. |
| `rate_limit` | 429 | `rate_limited` | |
| `internal` | 500 | `internal_error` | `cli_error`, `empty_reply` |
| `unsupported` | 501 | `unsupported` | `cli_unsupported`: the CLI lacks `--json-schema` (Claude) or `--output-schema` (Codex) |
| `unavailable` | 503 | `unavailable` | `cli_not_found`, `cli_failed_to_start`, `cli_unsupported` (the CLI lacks a flag the safe command line needs: `--tools` for Claude, `--ignore-user-config` and the like for Codex), `upstream_unavailable` |
| `timeout` | 504 | `timeout` | |

The server's own errors:

| Status | `code` | When |
|---|---|---|
| 400 | `invalid_value`, `invalid_type`, `missing_required_parameter`, `unsupported_parameter`, `unsupported_content_type`, `invalid_image_url`, `invalid_json` | A bad or unsupported request: audio or files; an image that is not an https link or a base64 PNG, JPEG, GIF or WebP data URL of at most 5 MB, or any image on Codex; a bad `tools`, `tool_choice` or tool message; `tools` with `response_format`, or for a provider without tool support; `functions`, `n` above 1; a model name that could be a flag. |
| 400 | none | Malformed HTTP: the request line or target, a header, a `Content-Length` that is not 1 to 18 ASCII digits, or a chunk size that is not hex digits. |
| 401 | `invalid_api_key` | A key is required and missing or wrong, on every route including `/health`. This is the server's key; `not_authenticated` is the CLI's login. |
| 403 | `host_not_allowed` | No key set and the `Host` header names something else than loopback or `--host`, such as `host.docker.internal` from a container. The message says the fix: set `OPENAI_SHIM_API_KEY` (or `--key auto`) and send it as the bearer. A missing `Host` is accepted. |
| 404 | `model_not_found`, `not_found` | An unknown provider prefix, or an unknown route. |
| 405 / 411 | `method_not_allowed`, `length_required` | |
| 413 / 415 | `request_too_large`, `unsupported_media_type` | Body over the cap; not `application/json`. |
| 502 | `upstream_invalid_tool_call` | The model's answer to a request with `tools` did not fit; see Tool calls. |
| 503 | `cli_not_found` | The provider's CLI cannot be run: install it or pass `--bin`. |

## Operations

- **One process per request.** Expect the CLI's start-up time on each call. A request waiting
  for a slot is not timed.
- **Platforms.** macOS and Linux. The CLI is stopped through its POSIX process group; on
  Windows only the process itself would be killed, its children would outlive it, and none of
  this has been tried there.
- **Cleanup.** Each CLI runs as the leader of its own process group. A client disconnect, a
  timeout or `SIGTERM` to the server signals the whole group, then `SIGKILL` after about a
  second. The temporary directory is removed only after that.
- **A client that stops reading.** Every write to a client waits at most 30 seconds. After
  that the connection is dropped and the run is stopped like a disconnect, so a client that
  never reads cannot hold a slot or a directory.
- **A client that half-closes.** A client that shuts down its sending side after the body
  while waiting for the reply is treated as gone, and the run is cancelled. Curl and the
  OpenAI SDKs keep the connection open until they have the reply, so this only matters to
  hand-written clients.
- **Command-line limits.** Claude's system prompt goes in a file, not argv. Its JSON Schema
  (`response_format`, or the tool-call reply schema) is the one request value in argv, where
  every local user can read it in `ps`, and one argument over 128 KiB fails on Linux. A
  `response_format` schema over 120 KiB is a 400 `context_length_exceeded` with
  `param: response_format`. Codex takes nothing from the request in argv.
- **Environment.** The CLI inherits the server's environment with a denylist applied to the
  names. A variable is dropped if its name, in any case, ends in `_TOKEN`, `_SECRET`,
  `_API_KEY`, `_APIKEY`, `_PASSWORD`, `_CREDENTIALS`, `_PRIVATE_KEY` or `_ACCESS_KEY`. The
  underscore is part of the suffix, so `GITHUB_TOKEN` goes, while a variable named just
  `TOKEN` stays, and so does one that hides a secret under a plain name, such as
  `DATABASE_URL`. `OPENAI_SHIM_API_KEY` is always dropped. Names kept although they match: the
  provider's own (for Claude `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` and, only with
  `--plan-login`, `CLAUDE_CODE_OAUTH_TOKEN`, which is dropped otherwise even if `--pass-env`
  names it; for Codex `OPENAI_API_KEY` and `CODEX_API_KEY`) and anything named by
  `--pass-env`. `HOME` and `CODEX_HOME`, where the logins are found, match no suffix, so
  they pass like `PATH`. It is a denylist, not an allowlist: start the server from a shell
  that holds only what the CLIs may see if you cannot vouch for the rest.
- **Host header.** With no key set, the name in `Host` (the port is ignored) must be
  `localhost`, a loopback IP (`127.0.0.0/8`, `::1`, in brackets for IPv6) or the name passed
  to `--host`, or the request is a 403 `host_not_allowed`. A request with no `Host` header, or
  an empty one, is accepted: HTTP/1.0 allows it, and the check guards against a browser, which
  always sends one. With a key set the header is not checked.
- **Logs** go to stderr: one line per request with method, path, status and duration, and
  token counts for completions. Prompts, responses and keys are never logged.
- **TLS and browsers.** There is no TLS and no CORS. Put a reverse proxy in front if the
  port is reachable over a network, and keep the key set.
- **Which credential.** The CLI uses the provider's API key. With no key a provider is not
  ready (`false` in `/health`, a 401 `not_authenticated` to a request), unless `--plan-login`
  lets it use the login it already has. A blank key does not count. Codex is given the key it
  uses as `CODEX_API_KEY`, which `codex exec` reads, so the key runs and not a stored login.
