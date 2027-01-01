# openai-shim

A local OpenAI-compatible endpoint backed by vendor CLIs in headless mode, with no runtime dependencies.

**An experiment, for learning and personal use.** openai-shim is not affiliated with or endorsed by Anthropic or OpenAI. It lets a tool on your machine try your own Claude or ChatGPT plan through the vendor's CLI. Whether your use is allowed is up to that provider's terms, which change, so plan sign-in stays off until you start it with `--plan-login`, after you have read them. For anything you rely on, share or automate, use the provider's API with an API key: you won't need this shim. See [Auth and terms](#auth-and-terms).

## Run it

You need Python 3.11+, Git, and a supported CLI, signed in or with its API key: [Claude Code](https://code.claude.com) or [Codex](https://github.com/openai/codex).

```bash
git clone https://github.com/selfhosted-agents/openai-shim
cd openai-shim
uv run openai-shim serve
```

With no `ANTHROPIC_API_KEY` or `CODEX_API_KEY` set, it will not use your plan's sign-in until you add `--plan-login`: add it only if the provider's terms allow your use.

It listens on `http://127.0.0.1:8765/v1`; `serve --help` lists the options. No uv? `curl -LsSf https://astral.sh/uv/install.sh | sh`.

To keep it installed instead, `uv tool install git+https://github.com/selfhosted-agents/openai-shim` (or `pipx install git+https://github.com/selfhosted-agents/openai-shim`), then `openai-shim serve`. `uv tool upgrade openai-shim` updates it. If `openai-shim` is then not found, run `uv tool update-shell` and open a new terminal.

Once it is on PyPI (not yet), `uvx openai-shim serve` will run it with no clone or install.

## Use it

The model id is `provider/model`, such as `claude/sonnet` or `codex/default`. A bare id such as `sonnet` goes to the default provider, `claude`.

```console
$ curl -s http://127.0.0.1:8765/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"claude/sonnet","messages":[{"role":"user","content":"Reply with exactly: OK"}]}'
{"id":"chatcmpl-0123456789abcdef01234567","object":"chat.completion","model":"claude/sonnet",
 "choices":[{"index":0,"message":{"role":"assistant","content":"OK","refusal":null},
 "finish_reason":"stop"}],"usage":{"prompt_tokens":522,"completion_tokens":43,"total_tokens":565,
 "prompt_tokens_details":{"cached_tokens":0}},"x_cost_usd":0.000737}
```

The example uses the `openai` package, which the shim itself does not install: `pip install openai` (or `uv add openai`) in the client's environment first.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="unused")
for model in ("claude/sonnet", "sonnet"):   # the same model, named both ways
    reply = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Hello"}])
    print(reply.choices[0].message.content)  # add stream=True for server-sent events
```

`GET /v1/models` lists the prefixed ids of the providers that can run. `GET /health` says which can, with `"status": "degraded"` (still HTTP 200) when none can. If you set `OPENAI_SHIM_API_KEY`, clients send that value as the API key.

## From a container

A container reaches the shim on the host as `host.docker.internal`. With no key the shim answers only to localhost (a 403 `host_not_allowed`), so set one and give the client the same value:

```bash
export OPENAI_SHIM_API_KEY=$(openssl rand -hex 24)
openai-shim serve
```

In the container's client: base URL `http://host.docker.internal:8765/v1`, API key the same `OPENAI_SHIM_API_KEY` value. To try it without exporting one, `openai-shim serve --key auto` makes a key, prints it once to stderr and uses it; it is new at every start.

Docker Desktop reaches a shim bound to `127.0.0.1`. On Linux a container does not, and what to do depends on how the shim signs in:

- **With a provider's API key:** run the container with `--add-host=host.docker.internal:host-gateway` and serve beyond loopback with `serve --host 0.0.0.0`, which needs `OPENAI_SHIM_API_KEY` set. There is no TLS, so keep the port off untrusted networks.
- **With `--plan-login`:** `--host 0.0.0.0` is refused, key or not. Leave the shim on `127.0.0.1`, run the container with `--network=host`, and use the base URL `http://127.0.0.1:8765/v1`. That container then shares all of the host's network, so do this only with one you trust.

## Run it in the background

`serve` runs in the foreground, like `ollama serve`. To start it at login with its log in a file, write the key to an env file once:

```bash
mkdir -p ~/.config/openai-shim
(umask 077; echo "OPENAI_SHIM_API_KEY=$(openssl rand -hex 24)" > ~/.config/openai-shim/env)
```

Clients send that value as their API key. Put the provider's key (`ANTHROPIC_API_KEY` or `CODEX_API_KEY`) in the same file, or, on your own plan, add `--plan-login` after `serve` in the unit. Both units assume `openai-shim` is installed (`uv tool install` and `pipx` put it in `~/.local/bin`) and the vendor CLI is installed. If a CLI lives somewhere else, add its folder to `PATH` in the unit.

**macOS (launchd).** The log is `~/Library/Logs/openai-shim.log`.

```bash
mkdir -p ~/Library/LaunchAgents ~/Library/Logs
cat > ~/Library/LaunchAgents/local.openai-shim.plist <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>local.openai-shim</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/sh</string>
    <string>-c</string>
    <string>exec >> "$HOME/Library/Logs/openai-shim.log" 2>&amp;1; set -a; . "$HOME/.config/openai-shim/env"; PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"; exec openai-shim serve</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key>
    <false/>
  </dict>
</dict>
</plist>
EOF
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.openai-shim.plist
```

Follow the log with `tail -f ~/Library/Logs/openai-shim.log`. Stop it with `launchctl bootout gui/$(id -u)/local.openai-shim`; run `bootstrap` again to start it.

**Linux (systemd user unit).** The log is `~/.local/state/openai-shim/serve.log`.

```bash
mkdir -p ~/.config/systemd/user ~/.local/state/openai-shim
cat > ~/.config/systemd/user/openai-shim.service <<'EOF'
[Unit]
Description=openai-shim, a local OpenAI-compatible endpoint

[Service]
EnvironmentFile=%h/.config/openai-shim/env
Environment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=%h/.local/bin/openai-shim serve
StandardError=append:%h/.local/state/openai-shim/serve.log
Restart=on-failure
RestartSec=10

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now openai-shim
```

Follow the log with `tail -f ~/.local/state/openai-shim/serve.log`. Stop it with `systemctl --user disable --now openai-shim`. To start at boot instead of at login, run `loginctl enable-linger "$USER"`. Neither log is rotated, and each holds one line per request, never a prompt or the key.

## More than one provider

One port serves every provider. `--only codex` serves just one, and separate ports are separate processes. A config file sets each provider's CLI path, listed models and default effort:

```toml
# openai-shim serve --config config.toml
[providers.claude]
bin = "/opt/bin/claude"
models = ["sonnet", "opus"]
effort = "medium"
```

The same options exist as flags: `--default-provider NAME`, `--bin NAME=PATH`, `--models NAME=A,B`, `--effort NAME=LEVEL`.

## Parameters

| Parameter | What happens |
|---|---|
| `model` | `provider/model`, or a bare id for the default provider; any model id the CLI accepts works |
| `messages` | `system` and `developer` become the system prompt; earlier turns become a delimited transcript; the last user message is the ask. Text, and images in user messages on Claude (`image_url` with a base64 PNG, JPEG, GIF or WebP data URL of at most 5 MB, or an https link that Anthropic fetches). Assistant `tool_calls` and `tool` messages are accepted |
| `stream`, `stream_options.include_usage` | Server-sent events; a final usage chunk on request |
| `reasoning_effort` | Passed to the provider as its effort level; `none` turns Claude's thinking off |
| `response_format` | `json_schema` and `json_object` ask for structured output (not together with `tools`) |
| `tools`, `tool_choice`, `parallel_tool_calls` | Function tools the model may propose calls to, on Claude and Codex; see Tool calls |
| `n`, `user` | Accepted. `n` must be 1 |
| `max_tokens`, `temperature`, `top_p`, `stop`, `seed`, anything else | **Ignored**, and listed in the `X-Ignored-Params` response header |
| `functions`, `function_call`, audio, files, images on Codex | 400 with an OpenAI-shaped error |

`usage` is what the CLI reports. `x_cost_usd` is an extra field, present only when the CLI reports a cost.

## Tool calls

Send `tools` as you would to OpenAI and run your own tool loop. The model only proposes calls: the reply has `tool_calls` and `finish_reason: "tool_calls"`, you run them, and you send the results back as `tool` messages. The server never runs a tool, and the CLI's own tools stay off.

- **Claude** gets your tools as real tools, from a small MCP server of the shim's own (`openai_shim/mcp_bridge.py`) that lists them and runs nothing. Words stream as they are written; the calls arrive whole when the model's message ends, and the run is stopped there, before the CLI could try to run them.
- **Codex** answers in one JSON object under a schema built from the tools (its structured output is OpenAI's strict mode), so the reply arrives whole, and the model writes each call's arguments as JSON text from the parameters in its prompt.
- Before a call goes out, a number or boolean written as a string is turned back into one, and a call that leaves out a required argument is refused. Nothing else is checked against the tool's schema: validate arguments before you run the tool.
- A reply that is not valid is a 502 `upstream_invalid_tool_call`, not retried. `tool_choice` `none` offers no tools; `functions` is refused, send `tools`.

## Safety defaults

- **A plain model.** One turn, no project instructions, plugins or MCP servers (but the shim's own tool bridge), nothing saved to the CLI's history, and no permission-bypass flag, ever. Claude runs with its built-in tools off, in one fixed, empty folder; Codex cannot run without tools, see Providers.
- **Loopback only.** Any other `--host` is always refused with plan sign-in on, and otherwise unless `OPENAI_SHIM_API_KEY` is set; clients then send it as a bearer token, compared in constant time. Without a key, requests need a loopback `Host` header and a JSON content type.
- **Bounded.** 8 MB body cap, 10 minute timeout, 4 concurrent runs. A disconnect or timeout kills the CLI and everything it started. The CLI gets an environment without credentials, except its provider's API key (and, with `--plan-login`, its sign-in token). Prompts and keys are never logged.

## Auth and terms

With an API key you can usually call the provider's API directly, without the shim. The shim also runs on one: `ANTHROPIC_API_KEY` for Claude, `CODEX_API_KEY` (or `OPENAI_API_KEY`) for Codex. Both providers recommend keys for programs and automation, and a key is the only option for anything shared or reachable over a network.

A subscription plan's sign-in is off by default. `serve --plan-login` (or `OPENAI_SHIM_PLAN_LOGIN=1`) lets a provider with no key fall back to its CLI's own sign-in, and the shim then listens on this machine only: any `--host` but loopback is refused. `--no-plan-login` turns it off whatever the environment or config file says. Turn it on only if that provider's current terms allow your use:

| Provider | Its terms, as last checked (2026-12-31) | Read |
|---|---|---|
| Anthropic | A plan's sign-in is for ordinary use of Claude Code and Anthropic's own apps. Products built on Claude should use API keys, and requests may not be routed through a plan on behalf of other users. | [Legal and compliance](https://code.claude.com/docs/en/legal-and-compliance) |
| OpenAI | API keys are the recommended default for automation. Keep `~/.codex/auth.json` private: it is a credential. | [Codex authentication](https://developers.openai.com/codex/auth) |

These summaries go stale and are not legal advice: the linked pages are what count, and you are responsible for following them. Never share or pool a subscription, and never put a plan's sign-in behind an endpoint other people use. Google's consumer Gemini plans are not supported, because its terms forbid wrapping the CLI.

## Providers

| Provider | Locked down | Streams tokens | Auth |
|---|---|---|---|
| `claude` (Claude Code) | No built-in tools, one turn, no plugins, slash commands or MCP servers but the shim's tool bridge | Yes | `ANTHROPIC_API_KEY`; your plan's sign-in only with `--plan-login`, for local personal use |
| `codex` (Codex CLI) | Read-only sandbox, approvals refused, your config and rules ignored, and its apps, plugins, browser, hooks, sub-agents and web search switched off. Codex has no way to remove its shell tool entirely, so the sandbox is the floor, not "no tools" | No: the whole reply arrives as one chunk, so a stream is one delta | `CODEX_API_KEY`; your plan's sign-in (`codex login`) only with `--plan-login`, for local personal use |

Codex adds roughly 13k tokens of its own instructions to every request, which `usage` counts, and a system prompt is placed at the top of the prompt rather than replacing Codex's. `codex/default` runs Codex's own default model. Details: [docs/providers.md](docs/providers.md). To add a provider, see the same page.

## Limitations

- Text and images only: audio and file parts are a 400, and so are images on Codex.
- Stateless: every request is a new run and the client sends the whole conversation. On Claude the conversation goes in one block per message, so each turn reads the turns before it back from the prompt cache.
- Sampling parameters and `max_tokens` are ignored, so `finish_reason` is `stop`, or `tool_calls` when the model proposes calls.
- One CLI process per request, so each call pays its start-up time (about 2 s for Claude Code on a laptop).
- No TLS and no CORS; put a reverse proxy in front if the port is reachable over a network.

Flags and the error table are in [docs/server.md](docs/server.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). MIT licence, see [LICENSE](LICENSE).
