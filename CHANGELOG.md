# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and the project aims to follow
[Semantic Versioning](https://semver.org/).

## [0.1.1] — 2026-06-16

### Fixed
- **Windows console-window spam.** All `agy` subprocesses are now spawned with
  `CREATE_NO_WINDOW` (instead of `DETACHED_PROCESS`, which forced a new console
  window per process). No more PowerShell windows popping up per call.

### Added
- **No-tools directive (default on).** Prompts now instruct `agy` to answer
  directly without running shell commands, builds, or subagents — cutting the
  subprocess fan-out at the source. Override with `ANTIGRAVITY_ALLOW_TOOLS=1`.
- `antigravity_progress(job_id)` — check in on a running background job. Reports
  a coarse phase (starting / working / finalizing / done / failed) backed by the
  agy process's liveness and whether it has created its conversation. (agy
  flushes its transcript only near the end, so per-step streaming isn't
  available; this is the honest signal there is.)

## [0.1.0] — 2026-06-16

Initial release.

### Added
- MCP server bridging an MCP client (Claude Code, etc.) to Google's official
  Antigravity CLI (`agy`), using your Google subscription — no API key.
- `ask_antigravity` — one-shot question, with optional `files`/`workspace`
  (granted to agy via `--add-dir`), `model`, and `background` modes.
- `continue_antigravity` — resume a conversation by id.
- `review_with_antigravity` — adversarial review of a plan/design/code;
  defaults to background mode with a long timeout.
- `brainstorm_antigravity` — structured ideation.
- `antigravity_image` — image generation saved to a path.
- `antigravity_status` / `antigravity_result` / `antigravity_cancel` — durable
  background-job lifecycle that survives a server or client restart.

### Notes
- Works around agy's headless `-p` stdout bug by reading replies from the
  on-disk transcript (`source=MODEL`, `status=DONE`, `type=PLANNER_RESPONSE`).
- Resolves each job's reply strictly via agy's `cache/last_conversations.json`
  mapping (keyed by a per-job scratch dir), so concurrent jobs never
  cross-contaminate.
- All diagnostics are written to stderr to keep the stdio JSON-RPC stream clean.
