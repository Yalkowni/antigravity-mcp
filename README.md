# antigravity-mcp

A small, local [Model Context Protocol](https://modelcontextprotocol.io) (MCP)
server that lets your MCP client (Claude Code, etc.) ask **Google's official
Antigravity CLI** (`agy`) a question and get the answer back — using your
Google account/subscription, no API key.

## Why this exists

Google is retiring the Gemini CLI on **June 18, 2026** in favor of the
[Antigravity CLI](https://antigravity.google) (`agy`). The old Gemini-CLI MCP
worked by shelling out to the `gemini` binary; this is the faithful `agy`
replacement.

Two things make `agy` awkward to call programmatically, and this server handles
both:

1. **`agy` is a coding agent, not an HTTP server.** It has no
   OpenAI-compatible endpoint. You drive it headlessly with `agy -p "<prompt>"`.
2. **Headless `agy -p` has a stdout bug.** When its stdout isn't a real
   terminal (i.e. spawned as a subprocess), it does the full model round-trip,
   exits 0, and prints **nothing** to the pipe. The reply *is* written to the
   conversation transcript on disk, so this server reads it from there:
   ```
   <home>/.gemini/antigravity-cli/brain/<conv-id>/.system_generated/logs/transcript.jsonl
   ```
   The answer is the last entry with `source=MODEL`, `status=DONE`,
   `type=PLANNER_RESPONSE`.

## Tools

| Tool | Key arguments | What it does |
| --- | --- | --- |
| `ask_antigravity` | `prompt`, `model?`, `files?`, `workspace?`, `background?`, `timeout_s?` | One-shot question. `files`/`workspace` grant agy access to your code (via `--add-dir`) so you can offload large-context reading. |
| `continue_antigravity` | `prompt`, `conversation_id`, … | Continue a previous conversation by id (from a reply's marker). |
| `review_with_antigravity` | `plan?`, `files?`, `focus?`, `background?` (default **true**) | Adversarial review of a plan/design/code — hunts flaws, risks, missing pieces. Defaults to background + a long timeout. |
| `brainstorm_antigravity` | `topic`, `context?`, … | Structured ideation: generate, weigh, and recommend ideas. |
| `antigravity_image` | `prompt`, `output_path?`, … | Generate an image and save it (needs an image-capable agy model). |
| `antigravity_status` | — | Bridge health + a list of all jobs and their state (no model call). |
| `antigravity_progress` | `job_id` | Check in on a running job (elapsed, step count, latest activity) without waiting for it. |
| `antigravity_result` | `job_id` | Fetch a background job's reply, or report it's still running. |
| `antigravity_cancel` | `job_id` | Kill a running background job. |

**Replies** carry a trailing `[antigravity conversation_id: …]` marker; pass that
id to `continue_antigravity` to thread a follow-up.

**Model** is a per-call display name, e.g. `"Gemini 3 Pro"` or
`"Claude Opus 4.6 (Thinking)"` (run `agy models` in a real terminal for the list
available to your account); omit to use agy's configured default.

### Long-running work survives

Reviews and other long tasks run in **background** mode: `agy` is spawned
detached, a job record is written under `ANTIGRAVITY_JOBS_DIR`, and a `job_id` is
returned immediately. Because `agy` is a separate process persisting to disk, the
job keeps running and stays fetchable **even if this MCP server or your client
restarts** — call `antigravity_result(job_id)` later to collect it. Each job runs
in its own scratch workspace, so concurrent jobs never cross-contaminate (their
answers are resolved strictly via agy's `cache/last_conversations.json` mapping,
never by guessing the newest transcript).

Typical adversarial-review flow:

```
review_with_antigravity(files=["docs/my-plan.md"], focus="data loss on retry")
  -> "Started background review job 'a1b2c3...'."
# ...do other work...
antigravity_result("a1b2c3...")
  -> the full adversarial critique
```

To check in mid-flight, call `antigravity_progress("a1b2c3...")` — it reports
how long the job has run and (once agy has indexed its transcript) how many
steps it has taken, without blocking.

### agy is an agent — tools are disabled by default

`agy` is an autonomous coding agent: left unconstrained it may run shell
commands, builds, and spawn subagents to answer — each a separate process (and,
on Windows, a console window). For a Q&A/review bridge that's usually unwanted
noise, so by default this server injects a directive telling agy to answer
directly **without executing tools** (it may still read files you explicitly
pass). All subprocesses are also spawned with `CREATE_NO_WINDOW` on Windows so
no console windows pop up. Set `ANTIGRAVITY_ALLOW_TOOLS=1` if you *want* agy to
act agentically (e.g. run tests as part of a review).

## Requirements

- Python 3.10+
- The official Antigravity CLI installed and authenticated:
  ```bash
  agy        # first run opens a browser to sign in with your Google account
  ```

## Install

```bash
git clone https://github.com/Yalkowni/antigravity-mcp.git
cd antigravity-mcp
pip install -e .
```

This installs an `antigravity-mcp` console command (the MCP entry point).

## Configuration

All settings are optional environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTIGRAVITY_AGY_BIN` | `agy` | Path to the agy binary |
| `ANTIGRAVITY_HOME` | `~/.gemini/antigravity-cli` | agy data dir (brain/, cache/) |
| `ANTIGRAVITY_JOBS_DIR` | `<home>/.mcp-jobs` | Background job records + scratch dirs |
| `ANTIGRAVITY_MODEL` | _(agy default)_ | Default model display name |
| `ANTIGRAVITY_ALLOW_TOOLS` | `0` | `1` lets agy run shell/build/subagent tools instead of answering directly |
| `ANTIGRAVITY_TIMEOUT` | `300` | Default sync per-call timeout (s) |
| `ANTIGRAVITY_BG_TIMEOUT` | `1800` | Default background per-call timeout (s) |
| `ANTIGRAVITY_SKIP_PERMISSIONS` | `1` | Auto-approve tool prompts so headless calls can't deadlock |
| `ANTIGRAVITY_FLUSH_WAIT` | `8` | Seconds to poll for transcript flush |
| `ANTIGRAVITY_LOG_LEVEL` | `INFO` | Log verbosity (logged to **stderr**) |

> **Note on `ANTIGRAVITY_SKIP_PERMISSIONS`:** because headless `-p` can't show
> you a permission prompt, it would hang forever if `agy` decided to use a tool.
> The default passes `--dangerously-skip-permissions` so the call always
> completes. Set it to `0` only if you understand the implication.

## Register with Claude Code

```bash
claude mcp add antigravity --scope user -- antigravity-mcp
```

If you'd rather run the script directly without installing:

```bash
claude mcp add antigravity --scope user -- python /absolute/path/to/antigravity_mcp.py
```

Verify:

```bash
claude mcp list
```

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests stub the `agy` subprocess and use a temp transcript directory, so no real
`agy` install or model call is needed.

## Notes

- **stdout is sacred.** A stdio MCP server speaks JSON-RPC over stdout. This
  server writes *all* logs to stderr; never add `print()` to stdout.
- Prompt contents are not logged by default — only the model name and prompt
  length.
- The transcript stdout bug is tracked upstream; if a future `agy` prints to
  stdout reliably, this server still works (it just reads the file).

## License

[MIT](LICENSE)
