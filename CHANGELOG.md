# Changelog

## 0.1.0 (unreleased)

First release, under the MIT licence.

- **`openai-shim serve`**: a local OpenAI-compatible endpoint backed by vendor CLIs in
  headless mode, standard library only. `POST /v1/chat/completions` (JSON, and server-sent
  events with a usage chunk), `GET /v1/models`, `GET /health`. Stateless; text, and images
  in user messages on Claude. `reasoning_effort` (`none` turns Claude's thinking off) and
  `response_format` are passed to the provider, and every parameter it cannot honour is named
  in `X-Ignored-Params`. `usage` reports thinking as `reasoning_tokens`. `functions`, `n`
  above 1, audio and files are 400s.
- **Providers.** The model id is `provider/model` (a bare id goes to the default provider),
  all on one port; `--only` serves one provider, and `--config` and `--bin`, `--models`,
  `--effort` and `--default-provider` set them up. One file per provider, behind the interface
  in `openai_shim/providers/base.py`.
- **Claude Code** (`claude/sonnet`, `claude/haiku`, ...): one turn, built-in tools off, no
  project instructions, plugins or saved sessions, in one fixed empty folder. The conversation
  goes in one content block per message under a fixed session id, so each turn reads the turns
  before it back from the prompt cache.
- **Codex** (`codex/default`): `codex exec --json` in a read-only sandbox with the user's config
  and rules ignored and every tool-adding feature switched off. Codex cannot be run without
  tools, so this is a floor, not "no tools". Whole replies only (a stream is one chunk). Adds
  roughly 13k tokens of Codex's own instructions per request.
- **Tool calls.** `tools`, `tool_choice` and `parallel_tool_calls`, and assistant `tool_calls`
  and `tool` messages in the history, for clients that run their own tool loop. The model only
  proposes calls. Claude gets the tools as real tools from a stdio MCP server of the shim's own
  that runs nothing, and its words stream; Codex answers under a strict JSON schema. Argument
  type slips are repaired and a missing required argument is refused before a call goes out.
- **Health.** `/health` says `"degraded"` (still HTTP 200, so a liveness probe passes) when no
  provider can run, and `/v1/models` lists only the models of providers that can.
- **Containers.** The 403 `host_not_allowed` names the fix (set `OPENAI_SHIM_API_KEY` and send it
  as the bearer), and `serve --key auto` makes a key, prints it once to stderr and uses it.
- **Background.** The README has a launchd agent and a systemd user unit that start `serve` at
  login with its key from an env file and its log in a file.
- **Auth.** Plan sign-in is off by default: a provider runs on its API key, and `--plan-login`
  (or `OPENAI_SHIM_PLAN_LOGIN=1`, or `plan_login = true` in the config file) turns the old
  fallback back on. The flag wins over the variable and the variable over the file, and each can
  say off: `--no-plan-login`, `OPENAI_SHIM_PLAN_LOGIN=0`, `plan_login = false`. With it on, any
  `--host` but loopback is refused at start, even with `OPENAI_SHIM_API_KEY` set. Without a key a provider is not ready: `/health` says `false` and a
  request is a 401 that names the key to set. A Claude plan token
  (`CLAUDE_CODE_OAUTH_TOKEN`) is not passed to the CLI unless plan login is on.
- **Safety.** Loopback by default; a bearer key from `OPENAI_SHIM_API_KEY` is required for any
  other bind, and plan sign-in must be off. Credentials are stripped from the CLI's environment except its provider's key, bodies
  are capped, runs are timed and limited, and the CLI's process group is killed on disconnect
  or timeout.
