# Adding a provider

A provider is one file in `openai_shim/providers/`. Its module name is its routing prefix, so
`codex.py` serves `codex/...`. It defines a class, names it `PROVIDER` at the bottom of the
file, and follows the `Provider` protocol in `providers/base.py`. Nothing else changes: the
server finds the module by name, and `--only`, `--bin`, `--models`, `--effort` and the config
file work for it at once.

| Provider | Locked down | Streams tokens | Auth |
|---|---|---|---|
| `claude` (Claude Code) | No built-in tools, one turn, no plugins, slash commands or MCP servers but the shim's own tool bridge, which runs nothing | Yes | `ANTHROPIC_API_KEY`; your plan's sign-in only with `--plan-login`, for local personal use |
| `codex` (Codex CLI) | Read-only sandbox, approvals refused, your config and rules ignored, and its apps, plugins, browser, hooks, sub-agents and web search switched off. Codex has no way to remove its shell tool entirely, so the sandbox is the floor, not "no tools" | No: the whole reply arrives as one chunk, so a stream is one delta | `CODEX_API_KEY`; your plan's sign-in (`codex login`) only with `--plan-login`, for local personal use |

## Adopt before you build

Before writing a parser, check whether the CLI already has what you need: a JSON output mode,
a flag that turns tools off, a way to pass a system prompt, a way to read the prompt from
stdin. Use the CLI's own features and read its output; do not reimplement it. Verify every flag
you pass against the CLI's `--help`, and treat flags that are hidden from `--help` as a risk:
use them, but never gate on them.

## The contract

```python
class Provider(Protocol):
    name: str
    streams_tokens: bool
    supports_tools: bool
    tool_schema: Literal["string", "native"]
    def models(self) -> Sequence[str]: ...
    async def probe(self) -> bool: ...
    def unready(self) -> Error: ...
    def ignored(self, req: Request) -> tuple[str, ...]: ...
    def run(self, req: Request, cwd: str, deadline: float) -> AsyncIterator[Event]: ...
```

The constructor takes keyword arguments `bin`, `models`, `effort`, `pass_env`, `context_length`
and `plan_login`, any of which may be `None`, empty or false; raise `ValueError` for a setting
you reject. `plan_login` is the server-wide `--plan-login`, off by default (see below).

- `models()` is what `/v1/models` lists. The CLI may accept others.
- `probe()` is whether the CLI can be run, usually by running `--help` through
  `proc.probe_help`, which uses a scrubbed environment, no stdin and a 20 second limit and
  returns the flags the help text lists (`args=("exec",)` asks a subcommand, and
  `proc.run_quiet` runs any other short command, such as a login check). Cache a yes; ask
  again after a no. The server calls it
  before every request, and `/health` reports it. A provider is ready only with a credential it
  may use: an API key in the environment `child_env` builds, or, when `plan_login` is true, the
  CLI's own sign-in. Check the key in that environment, so `--pass-env` and the scrub stay in
  step with what the child sees.
- `unready()` is the error a request gets while `probe()` says no: `base.not_found` when the
  CLI cannot be run, and `base.no_key` (kind `auth`, a 401, naming the key to set and
  `--plan-login`) when it runs but has no key. Never print a key's value.
- `ignored(req)` names the request parameters this CLI cannot honour, in the OpenAI spelling
  (`reasoning_effort`), for the `X-Ignored-Params` header. Nothing is dropped unlisted.
- `streams_tokens` is `False` when the CLI only returns whole replies. The server then passes
  `Request.stream = False`; a streaming client still gets a valid stream, of one chunk.
- `supports_tools` is `True` if the provider can hold an answer to the JSON Schema in
  `Request.schema`, which is all a tool-call request asks of it: the server builds the system
  text, prompt and schema (`openai_shim/tools.py`) and parses the answer, so the provider
  needs no tool code. A request with `tools` for a provider where it is `False` is a 400. Set
  it only after checking that the CLI really enforces its schema on tool-shaped answers.
- `tool_schema` is read only when `supports_tools` is `True`, and says what schema the CLI
  takes. `"string"`: a strict subset only (OpenAI's structured outputs: every object closed
  with `additionalProperties: false` and all its properties in `required`, no free-form
  object), so a call's arguments travel as a JSON-encoded string and the parameters reach the
  model through the prompt. The provider stays unaware of tools: the server writes the schema
  and the prompt. `"native"`: the CLI takes the client's tools as its own tools. The provider
  then gets a `native.ToolRequest`, whose `tools` is the `Toolset`, and no schema; it ends its
  reply with one `TextDelta` holding the JSON of `{"content", "tool_calls"}`, which the server
  parses as for `"string"`. Either way, every call is repaired (a number or boolean written as
  a string) and checked for its required arguments before it goes out (`native.checked`): a
  call without one is a 502.
- `run()` is an async generator. Zero or more `TextDelta`, any `ToolUse`, at most one `Usage`,
  then exactly one `Done` or `Error`, last.

### Request

`model` is the provider's own id (the prefix is already stripped), `system` the joined system
messages or `None`, `prompt` the whole conversation rendered as text, `effort` one of `none`,
`minimal`, `low`, `medium`, `high`, `xhigh`, `max` or `None`, `schema` a JSON Schema or `None`,
`json_object` for "any JSON object", `stream`, and `tool_names`: the names of the client's tools
when the request offers any (empty otherwise). A CLI that can call tools natively (Claude does,
by name, even with its own tools off) may answer with a `ToolUse` for one of them. The system text
and the schema already describe the tools and the reply shape, so a provider that cannot call
tools natively ignores `tool_names`, as Codex does. `images` are the images of user messages,
each with the index of its message (`turn`) and either base64 `data` with its `media_type` or an
https `url`; a provider that cannot take them answers `Error("bad_request", ...,
"unsupported_content_type", "messages")`, as Codex does. Claude puts each one, as an image block,
right after its message's text block.

### Events

| Event | Meaning |
|---|---|
| `TextDelta(text)` | Text for the client. Send each piece once: if the CLI streams fragments and then repeats the full text, drop the repeat here, not in the server. A structured answer goes out whole. |
| `Usage(prompt_tokens, completion_tokens, cached_tokens, cost_usd, reasoning_tokens)` | Read from the CLI's own totals. Prompt tokens include cached ones, completion tokens the reasoning ones. `cost_usd` is the CLI's figure, or `None`. |
| `ToolUse(name, arguments)` | A native tool call the model made to one of `Request.tool_names`; `arguments` is a dict. The call is the reply: stop reading after the turn that made it (parallel calls are one `ToolUse` each, in order) and finish with `Done`. A call to any other name is not a `ToolUse`. |
| `Done()` | The reply is complete. |
| `Error(kind, message, code=None, param=None)` | The run failed. `kind` is `auth`, `rate_limit`, `bad_request`, `unsupported`, `unavailable`, `timeout` or `internal`, mapped to 401, 429, 400, 501, 503, 504 and 500; `code` overrides the kind's default code and `param` the request field it names (`context_length_exceeded` names `messages` unless you say otherwise). |

The server holds the HTTP status line back until the first `TextDelta`, so an `Error` before
any text becomes a plain HTTP error and one after it becomes an SSE error. Say what to do in
the message and quote the CLI's own words; never put the prompt in it.

## Running the CLI

Use `openai_shim.proc` for everything that touches a process:

- `spawn(argv, cwd=..., env=..., prompt=..., deadline=...)` starts the child in its own
  process group and sends `prompt` on stdin, then closes it. Never put the prompt in `argv`.
  Nor anything else that is long: `argv` shows in `ps` to every local user, and on Linux one
  argument over 128 KiB fails with `E2BIG`. Write it to a file in `cwd` (which is removed
  afterwards) if the CLI can read one, and if it cannot, cap its size and return a 400.
- `child.lines(deadline)` yields stdout lines and raises `TimeoutError` at the deadline (map
  it to `Error("timeout", ...)`) or `LineTooLong` for a record over 32 MiB.
- `child.stop()` signals the whole group, then kills it after about a second. Call it in a
  `finally`, so a client that goes away, which cancels or closes your generator, still stops
  the CLI. Yield a failure only after the `finally`, so the child is gone first.
- `child.stderr_tail()` reads the end of stderr; call it after `stop()`.
- `child_env(keep=...)` is the environment to pass: the server's, minus the names that end in
  `_TOKEN`, `_SECRET`, `_API_KEY`, `_APIKEY`, `_PASSWORD`, `_CREDENTIALS`, `_PRIVATE_KEY` or
  `_ACCESS_KEY` (compared without regard to case, the leading underscore included) and
  `OPENAI_SHIM_API_KEY`, except the names you list in `keep` (your CLI's own key and login
  token) and `pass_env`. Name only what the scrub would otherwise remove: `HOME` and
  `CODEX_HOME` match no suffix and always pass.

The Claude provider, `providers/claude.py`, is the reference.

## Safety rules

A provider runs the model as a plain model: no tools where the CLI allows it, no file or
network access beyond the model call, one turn, no project instructions, nothing saved. Do not
pass a flag that skips permissions, enables tools, resumes a session or adds directories. A CLI
that cannot drop its tools (Codex) gets the strictest sandbox it has and every tool-adding
feature switched off, and its docs say that rather than claim "no tools". The conformance
tests check the flags for every provider.

## Tests

Add a `Case` for your provider in `tests/kit.py`: the flags the fake CLI should list in
`--help`, the flags it accepts without listing (Claude's `--max-turns` and
`--system-prompt-file`), and a recorded transcript it can replay. Then
`tests/test_providers.py` runs against it: no bypass or tool-enabling flags, the prompt on
stdin and never in argv (nor the system text), the directory it was given, credentials out of
the environment, the event order, a missing CLI, a timeout, and a cancelled run killing the
child's own children.
A CLI with no system-prompt flag sets `system_in_prompt`, which lets the system text lead
stdin. Put parsing tests for recorded output next to them, as `tests/test_claude.py` and
`tests/test_codex.py` do. `tests/fixtures/fake_cli.py` is the stand-in CLI; its docstring lists
what steers it, `codex login status` included. A fixture written by hand is named
`*_synthetic_*` and starts with a `# SYNTHETIC` line.

## The Claude provider

It runs `claude -p` with `--model`, `--output-format stream-json --verbose`,
`--system-prompt-file`, `--strict-mcp-config`, `--disable-slash-commands`,
`--setting-sources project`, `--tools ""` (no built-in tools), `--max-turns 1`, `--safe-mode`
and `--no-session-persistence`. On top: `--effort` for `reasoning_effort` (`minimal` is the
CLI's `low`; `none` is no `--effort` and `MAX_THINKING_TOKENS=0`, since the CLI thinks at every
level), `--include-partial-messages` when streaming or offering tools, `--mcp-config` and
`--allowed-tools mcp__shim` when the request has tools, and `--json-schema` for
`response_format`, which needs a second turn and so drops `--max-turns`. A run with tools goes
without `--safe-mode`, which would switch off every MCP server, the bridge too; what it would
otherwise still load is switched off in the child's environment for every run
(`CLAUDE_CODE_DISABLE_CLAUDE_MDS=1`, `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`), and nothing else is
picked up from the empty workspace with `--setting-sources project` and `--strict-mcp-config`.
`ENABLE_TOOL_SEARCH=false` keeps the CLI from holding the client's tools back behind a search
call of its own, and `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` stops the session-title call
it would otherwise make beside the first turns.

**Where it runs.** Every run starts in one fixed, empty folder,
`$XDG_CACHE_HOME/openai-shim/workspace` (`~/.cache/...` by default), never in the request's
temporary directory, which only holds the run's files. The CLI tells the model its working
directory; a fixed one never names a request, and keeps the start of the prompt the same from
one request to the next. Its path is said as "the working directory" in the reply's words and
as `.` in a call's arguments.

**Prompt caching.** The CLI marks the system prompt and the last block of the user message for
caching, and the API finds a cached prefix only at a block boundary. So a conversation goes in
as one user message with a content block per message (`--input-format stream-json`), a lone
first message included, under a header that never changes: each request then starts with the
blocks of the one before it, and reads them back from the cache. Every run also passes the same
`--session-id` (nothing is stored under it, with `--no-session-persistence`): the CLI names a
scratchpad folder under that id in the first block, and a new id per run changed every later
block. Measured on a ten-turn chat with tools: 0% of prompt tokens read from the
cache before, 95 to 98% from the second turn on after.

**What is in argv.** The system prompt (the request's system and developer messages, a short
note when tools are offered, or `You are a helpful assistant.`, which replaces Claude Code's own prompt) is
written to `system-prompt.txt` in the request's temporary directory and named by
`--system-prompt-file`. It is not in `ps`, and has no size limit. The conversation goes on
stdin. The one thing from the request that does appear in argv, and so in `ps`, is the JSON
Schema after `--json-schema` of a `response_format`. The CLI has no file form of it, and Linux
fails a single argument over 128 KiB with `E2BIG`, so the shim refuses a schema over 120 KiB
with a 400 `context_length_exceeded` (`param: response_format`) before starting anything. The
tools go to files: `tools.json` and the `mcp.json` that names it, both 0600.

What it does with `claude --help`: `--safe-mode`, `--no-session-persistence`,
`--include-partial-messages` and `--input-format` are left off if the CLI does not list them,
and `--session-id` too, or without `--no-session-persistence`; a missing `--effort`
puts `reasoning_effort` in `X-Ignored-Params`; a missing `--json-schema` is a 501 for a
request that needs it; a missing `--tools` is a 503, since the model could not be run plain.
`--max-turns` and `--system-prompt-file` are accepted but not listed as options (the help text
says `--system-prompt[-file]`), so neither is ever gated on.

**Tool calls.** `tool_schema` is `"native"`. The client's tools are the tools of one MCP server,
`openai_shim/mcp_bridge.py`, which the CLI starts from `mcp.json` (`python -I`, by file, so it
needs nothing of the package); the model sees each as `mcp__shim__<name>` and calls it as it
calls any tool, so the tools are sent once, as tools, and there is no reply schema. The bridge
runs nothing: it answers `tools/list`, and a `tools/call` with an error result. A turn is one
model call (`--max-turns 1`): words stream as `ContentDelta`s, each call is read from its
`assistant` record, and the run is ended at the `message_delta` that closes the message, so
parallel calls are all kept and the CLI never gets to run them. That event also holds the
turn's final usage. A bridge the CLI could not start is a 500 `tool_bridge_failed`, never an
answer made without the tools (the `init` record names the servers the CLI loaded).

Usage is read from the final `result` record's `modelUsage` (from the stream's `message_start`
and closing `message_delta` when a turn ends at its calls), which covers the CLI's own
helper calls as well as the visible turns. Errors are classified from the record's
`api_error_status` and `result` text, then from stderr. `ANTHROPIC_API_KEY`,
`ANTHROPIC_AUTH_TOKEN` and `CLAUDE_CODE_OAUTH_TOKEN` are kept in the child's environment (the
scrub would strip all three by suffix).

## The Codex provider

It runs `codex exec` with the prompt on stdin (the trailing `-`):

```
codex exec --json --ephemeral --skip-git-repo-check --ignore-user-config --ignore-rules
  -s read-only -C <temp dir> --disable <feature> ... -c 'web_search="disabled"'
  [-m MODEL] [-c 'model_reasoning_effort="E"'] [--output-schema FILE] -
```

**What is locked down.** `--ignore-user-config` keeps your own config, MCP servers and plugins
out (the login still comes from `CODEX_HOME`, or `~/.codex`), `--ignore-rules` your execpolicy rules, and
`--ephemeral` the session file. `-s read-only` is the sandbox, and `exec` never asks for
approval, so anything outside it is refused. Codex has no documented way to remove its shell
tool entirely, so **that sandbox is the floor, not "no tools"**. On top of it, `DISABLED_FEATURES`
in `providers/codex.py` is every feature that `codex features list` shows as stable or on and
that adds a tool, a connector or a reach outside: apps, plugins and their discovery and
sharing, tool suggestions and skill search, the browser and desktop-control features, image
generation and viewing, hooks, sub-agents, goals, memories and the shell tool itself. Each is
passed as `--disable NAME`; `codex --disable NAME features list` shows each one going false,
except `unified_exec`, which stays true and so is left out. The list was made against Codex
0.167, and a feature that appears later is not in it.
`web_search` is a config key, not a feature, and is set to `disabled`. Whether Codex really
drops its shell tool for `--disable shell_tool` only a live run shows; the guarantee does not
rely on it. Codex may still write its own logs under `CODEX_HOME`.

**The reply.** Codex sends no token deltas, so `streams_tokens` is false and the reply is one
`TextDelta`, taken from the last non-empty `agent_message` item: what Codex's own
`--output-last-message` writes. Earlier messages are progress notes made before a tool call, and a
structured reply must be a single JSON document, so they are not joined. Reasoning, commands,
file changes, tool calls and searches are never emitted. A top-level `error` event is not
fatal if the turn then completes (Codex reports its own retries that way); a `turn.failed` is.

**The system prompt.** There is no flag for one, so the system text goes at the top of stdin in
a `<system>` element (the tag gets a number if the prompt already uses it), before the
conversation. It is weaker than Claude's, which replaces the CLI's prompt: Codex keeps its own
instructions, about 13k tokens on every request, and reads yours as part of the conversation.

**Usage.** `prompt_tokens` is `input_tokens` and `cached_tokens` is `cached_input_tokens`:
Codex's input already contains the cached tokens (the recording has 13227 in, 10880 of them
cached). `completion_tokens` is `output_tokens` alone, because `reasoning_output_tokens` is a
share of it, as in OpenAI's own usage (`reasoning_tokens`); adding them would count reasoning twice. There is no
cost, so no `x_cost_usd`.

**Models and effort.** The only listed model is `default`, which omits `-m` so Codex's own
default runs; any other id is passed as `-m` (set the list with `--models codex=default,...`).
`reasoning_effort` `minimal`, `low`, `medium`, `high` and `xhigh` become
`model_reasoning_effort`; `none` and `max` are named in `X-Ignored-Params`.

**Structured output.** A `json_schema` goes to a file in the request's directory for
`--output-schema`, so nothing from the request is in argv. Codex's schemas are strict: every object needs `additionalProperties: false`
and all its properties in `required`, or the API refuses it (a 400 `invalid_json_schema`, which
says so). `json_object` has no equivalent, so it is asked for in the system text and not enforced.

**Tool calls.** `supports_tools` is true and `tool_schema` is `"string"`: a request with `tools`
gets the same `--output-schema` file, holding the string-arguments schema from
`openai_shim/tools.py` (see [Tool calls](server.md#tool-calls)), and the answer is the final
`agent_message` as JSON text. Codex has no way to call client tools natively, so this is the
only route. The arguments are not checked against the tools' parameters, by Codex or by the
shim. A schema Codex refuses on such a request is a 500 `invalid_tool_schema` (the shim built
it), not the client's `invalid_json_schema`.

**Probing.** `probe()` reads `codex exec --help`, then looks for a key: `CODEX_API_KEY` or
`OPENAI_API_KEY` in the environment (read every time; a blank one does not count). Without
`--plan-login` that is all: no key is a no, and `codex login status` is never run. The key is
also given to the child as `CODEX_API_KEY`, the name `codex exec` reads, so the key is what
runs. With `--plan-login`, no key falls back to `codex login status`, and a yes is kept. A Codex whose help lacks a flag the command line needs
is refused (503), not approximated. A no is a 401 `not_authenticated` (no key, or with plan
login not signed in), and a key or login that fails mid-run is a 401 too.

**Errors** come from `turn.failed`, the `error` event and stderr: "usage limit" and 429 are
`rate_limit`; sign-in, 401 and 403 are `auth`; an unknown model, or one the plan does not
include, is `model_not_found` (404); a schema Codex rejects is `invalid_json_schema`; the rest
are `upstream_unavailable` or `internal`, quoting Codex, never the prompt.

**Terms.** OpenAI's docs recommend API keys for automation, so a key is the default and a plan
login needs `--plan-login`: check [OpenAI's terms](https://developers.openai.com/codex/auth)
first. `~/.codex/auth.json` is a credential and must never be shared, copied to a server or
committed. `OPENAI_API_KEY` and `CODEX_API_KEY` are kept in the child's environment (the scrub would strip
both by suffix); `HOME` and `CODEX_HOME`, where the login is found, match no suffix and pass.
