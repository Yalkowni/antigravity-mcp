"""Local MCP bridge to Google's official Antigravity CLI (``agy``).

There is no official MCP bridge for ``agy``; this is one. ``agy`` is a coding
agent, not an HTTP model server, so we drive it headlessly with
``agy -p "<prompt>"`` — the same shape the old Gemini-CLI MCP used.

Two quirks of ``agy`` shape this design:

1. **Headless stdout is unreliable.** When ``agy -p``'s stdout is not a TTY
   (i.e. spawned as a subprocess), it finishes the model round-trip, exits 0,
   and prints nothing. The reply is persisted to a transcript on disk, so we
   read it from there:
       <home>/.gemini/antigravity-cli/brain/<conv-id>/.system_generated/logs/transcript.jsonl
   The answer is the last entry with source=MODEL, status=DONE,
   type=PLANNER_RESPONSE.

2. **Some work is long.** Adversarial reviews of a plan can run many minutes.
   A synchronous MCP call that blocks that long freezes the client, so long
   tools run in **background** mode: ``agy`` is spawned detached, a job record
   is written to disk, and a job id is returned immediately. Because ``agy`` is
   its own process writing to disk, the job survives even if this server or the
   MCP client restarts; ``antigravity_result`` fetches the answer later.

``agy`` keys ``cache/last_conversations.json`` by the working directory it ran
in, so each job runs in its own scratch dir (the real code is granted via
``--add-dir``). That gives a unique, race-free workspace→conversation mapping
even when several jobs run at once.

All diagnostics go to **stderr**: a stdio MCP server speaks JSON-RPC over
stdout, so anything else on stdout would corrupt the protocol.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from mcp.server.fastmcp import FastMCP

# --------------------------------------------------------------------------- #
# Configuration (all overridable via environment variables)
# --------------------------------------------------------------------------- #

AGY_BIN = os.environ.get("ANTIGRAVITY_AGY_BIN", "agy")

AGY_HOME = Path(
    os.environ.get("ANTIGRAVITY_HOME", str(Path.home() / ".gemini" / "antigravity-cli"))
)
BRAIN_DIR = AGY_HOME / "brain"
CACHE_FILE = AGY_HOME / "cache" / "last_conversations.json"

#: Where background job records + per-job scratch workspaces live.
JOBS_DIR = Path(os.environ.get("ANTIGRAVITY_JOBS_DIR", str(AGY_HOME / ".mcp-jobs")))

#: Default model when a call doesn't specify one. Unset = agy's configured
#: default. agy expects the *display name*, e.g. "Claude Opus 4.6 (Thinking)"
#: or "Gemini 3 Pro" (run ``agy models`` in a real terminal to list them).
DEFAULT_MODEL = os.environ.get("ANTIGRAVITY_MODEL") or None

#: Default per-call timeout (seconds) for synchronous tools.
DEFAULT_TIMEOUT_S = float(os.environ.get("ANTIGRAVITY_TIMEOUT", "300"))

#: Default per-call timeout (seconds) for long background tools (reviews).
BACKGROUND_TIMEOUT_S = float(os.environ.get("ANTIGRAVITY_BG_TIMEOUT", "1800"))

#: Headless -p deadlocks if agy stops to ask for tool permission. Default skips
#: prompts so calls can't hang. Set to "0" to require manual approval.
SKIP_PERMISSIONS = os.environ.get("ANTIGRAVITY_SKIP_PERMISSIONS", "1") not in (
    "0",
    "false",
    "False",
    "",
)

#: Seconds to poll for the transcript to flush after a sync agy call exits.
FLUSH_WAIT = float(os.environ.get("ANTIGRAVITY_FLUSH_WAIT", "8"))


logging.basicConfig(
    level=os.environ.get("ANTIGRAVITY_LOG_LEVEL", "INFO").upper(),
    stream=sys.stderr,
    format="%(asctime)s [antigravity-mcp] %(levelname)s: %(message)s",
)
log = logging.getLogger("antigravity_mcp")

mcp = FastMCP("antigravity")


ADVERSARIAL_PREAMBLE = (
    "You are a ruthless adversarial reviewer. Critically examine the material "
    "below. Find every flaw, hidden assumption, unhandled edge case, failure "
    "mode, race condition, security and performance risk, and anything missing "
    "or underspecified. Be specific and cite the exact part you mean. Do not "
    "praise or summarize approvingly. Finish with a prioritized list of the "
    "most serious problems, worst first."
)


# --------------------------------------------------------------------------- #
# Transcript discovery + parsing
# --------------------------------------------------------------------------- #


def _transcript_for(conv_id: str) -> Path:
    return BRAIN_DIR / conv_id / ".system_generated" / "logs" / "transcript.jsonl"


def _conv_for_cwd(cwd: Path | str) -> str | None:
    """Look up the conversation id agy associated with a working directory."""
    try:
        data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    target = os.path.normcase(os.path.abspath(str(cwd)))
    for key, value in data.items():
        if os.path.normcase(os.path.abspath(key)) == target:
            return value
    return None


def _extract_reply(transcript: Path) -> str | None:
    """Return the content of the last MODEL/DONE/PLANNER_RESPONSE entry, or None."""
    reply: str | None = None
    try:
        with transcript.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    entry.get("source") == "MODEL"
                    and entry.get("status") == "DONE"
                    and entry.get("type") == "PLANNER_RESPONSE"
                ):
                    content = entry.get("content")
                    if isinstance(content, str) and content:
                        reply = content
    except OSError as exc:
        log.error("Could not read transcript %s: %s", transcript, exc)
        return None
    return reply


def _conv_id_from_path(transcript: Path | None) -> str | None:
    if transcript is None:
        return None
    try:
        return transcript.parents[2].name
    except IndexError:
        return None


def _find_reply(scratch: Path, conv_id: str | None):
    """Resolve (reply, transcript) for a run via the cache mapping only.

    Resolution is cache-only on purpose: guessing by "newest transcript" would
    return another concurrent job's reply when this job's conversation id isn't
    in the cache yet. Unknown conversation => (None, None) => "still running".
    """
    conv = conv_id or _conv_for_cwd(scratch)
    if not conv:
        return None, None
    transcript = _transcript_for(conv)
    if transcript.is_file():
        return _extract_reply(transcript), transcript
    return None, transcript


# --------------------------------------------------------------------------- #
# Command construction + execution
# --------------------------------------------------------------------------- #


def _compose(prompt: str, files: list[str] | None) -> str:
    if not files:
        return prompt
    listing = "\n".join(f"- {os.path.abspath(f)}" for f in files)
    return (
        f"{prompt}\n\nThe following files have been added to your workspace; "
        f"read them as needed:\n{listing}"
    )


def _grant_dirs(workspace: str | None, files: list[str] | None) -> list[str]:
    dirs: set[str] = set()
    if workspace:
        dirs.add(os.path.abspath(workspace))
    for f in files or []:
        p = os.path.abspath(f)
        dirs.add(p if os.path.isdir(p) else os.path.dirname(p))
    return sorted(d for d in dirs if d)


def _build_cmd(
    prompt: str,
    *,
    model: str | None,
    files: list[str] | None,
    workspace: str | None,
    conversation_id: str | None,
    timeout_s: float,
) -> list[str]:
    cmd = [AGY_BIN, "-p", _compose(prompt, files), "--print-timeout", f"{int(timeout_s)}s"]
    chosen = model or DEFAULT_MODEL
    if chosen:
        cmd += ["--model", chosen]
    if conversation_id:
        cmd += ["--conversation", conversation_id]
    if SKIP_PERMISSIONS:
        cmd.append("--dangerously-skip-permissions")
    for d in _grant_dirs(workspace, files):
        cmd += ["--add-dir", d]
    return cmd


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts))


def _save_record(base: Path, rec: dict) -> None:
    base.mkdir(parents=True, exist_ok=True)
    (base / "job.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")


def _load_record(job_id: str) -> dict | None:
    path = JOBS_DIR / job_id / "job.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _popen_detached(cmd: list[str], cwd: Path, log_path: Path) -> subprocess.Popen:
    log_fh = open(log_path, "ab")
    kwargs: dict = {
        "cwd": str(cwd),
        "stdout": log_fh,
        "stderr": log_fh,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP — survive parent exit.
        kwargs["creationflags"] = 0x00000008 | 0x00000200
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)


def _execute(
    kind: str,
    prompt: str,
    *,
    model: str | None,
    files: list[str] | None,
    workspace: str | None,
    conversation_id: str | None,
    background: bool,
    timeout_s: float,
) -> str:
    job_id = uuid.uuid4().hex[:12]
    base = JOBS_DIR / job_id
    scratch = base / "ws"
    scratch.mkdir(parents=True, exist_ok=True)
    log_path = base / "agy.log"

    cmd = _build_cmd(
        prompt,
        model=model,
        files=files,
        workspace=workspace,
        conversation_id=conversation_id,
        timeout_s=timeout_s,
    )
    started = time.time()
    rec = {
        "job_id": job_id,
        "kind": kind,
        "started_ts": started,
        "started": _iso(started),
        "timeout_s": timeout_s,
        "model": model or DEFAULT_MODEL,
        "workspace": workspace,
        "files": files or [],
        "conversation_id": conversation_id,
        "prompt_preview": prompt[:200],
        "status": "running",
    }
    _save_record(base, rec)

    log.info(
        "%s job=%s model=%s background=%s prompt_chars=%d",
        kind,
        job_id,
        rec["model"] or "<default>",
        background,
        len(prompt),
    )

    if background:
        try:
            proc = _popen_detached(cmd, scratch, log_path)
        except FileNotFoundError:
            rec["status"] = "failed"
            _save_record(base, rec)
            return _agy_missing_error()
        rec["pid"] = proc.pid
        _save_record(base, rec)
        return (
            f"Started background {kind} job '{job_id}' (pid {proc.pid}, timeout "
            f"{int(timeout_s)}s). Fetch it with antigravity_result('{job_id}'); "
            f"cancel with antigravity_cancel('{job_id}'). It survives a server "
            "restart."
        )

    # Synchronous path.
    try:
        proc = subprocess.run(
            cmd, cwd=str(scratch), capture_output=True, text=True, timeout=timeout_s + 30
        )
    except FileNotFoundError:
        rec["status"] = "failed"
        _save_record(base, rec)
        return _agy_missing_error()
    except subprocess.TimeoutExpired:
        rec["status"] = "failed"
        _save_record(base, rec)
        return (
            f"ERROR: agy did not finish within {int(timeout_s)}s. Raise timeout_s, "
            "or run it in background mode for long work."
        )

    if proc.returncode != 0:
        rec["status"] = "failed"
        _save_record(base, rec)
        return f"ERROR: agy exited with code {proc.returncode}. stderr: {(proc.stderr or '').strip()[-500:] or '<empty>'}"

    reply, transcript = _poll_reply(scratch, conversation_id)
    conv = _conv_id_from_path(transcript)
    rec["status"] = "done"
    rec["conversation_id"] = conv
    _save_record(base, rec)

    if reply is None:
        tail = _log_tail(log_path) or (proc.stderr or "").strip()[-300:]
        return (
            "ERROR: agy completed but no reply was found in its transcript. It may "
            f"have stopped for a permission prompt. Details: {tail or '<none>'}"
        )
    return reply + (f"\n\n[antigravity conversation_id: {conv}]" if conv else "")


def _poll_reply(scratch: Path, conv_hint: str | None):
    deadline = time.time() + FLUSH_WAIT
    transcript = None
    while True:
        reply, transcript = _find_reply(scratch, conv_hint)
        if reply is not None:
            return reply, transcript
        if time.time() >= deadline:
            return None, transcript
        time.sleep(0.25)


def _log_tail(log_path: Path, n: int = 300) -> str:
    try:
        return log_path.read_text(encoding="utf-8", errors="replace").strip()[-n:]
    except OSError:
        return ""


def _agy_missing_error() -> str:
    return (
        f"ERROR: could not find the agy binary ('{AGY_BIN}'). Install the "
        "Antigravity CLI and put it on PATH, or set ANTIGRAVITY_AGY_BIN."
    )


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


@mcp.tool()
def ask_antigravity(
    prompt: str,
    model: str | None = None,
    files: list[str] | None = None,
    workspace: str | None = None,
    background: bool = False,
    timeout_s: float | None = None,
) -> str:
    """Ask the Antigravity CLI (agy) a question and return its reply.

    Args:
        prompt: The prompt to send.
        model: Optional model display name, e.g. "Gemini 3 Pro". Defaults to
            ANTIGRAVITY_MODEL, else agy's configured default.
        files: Optional file paths to make available to agy (their directories
            are added to its workspace and listed in the prompt). Use this to
            offload large-context reading to agy.
        workspace: Optional directory to grant agy access to (e.g. a repo root).
        background: If true, run detached and return a job id immediately
            (poll with antigravity_result). Use for long work.
        timeout_s: Override the per-call timeout in seconds.

    Returns:
        The reply (with a trailing conversation-id marker), a job id if
        background, or an ``ERROR: ...`` string.
    """
    return _execute(
        "ask",
        prompt,
        model=model,
        files=files,
        workspace=workspace,
        conversation_id=None,
        background=background,
        timeout_s=timeout_s or DEFAULT_TIMEOUT_S,
    )


@mcp.tool()
def continue_antigravity(
    prompt: str,
    conversation_id: str,
    model: str | None = None,
    files: list[str] | None = None,
    workspace: str | None = None,
    background: bool = False,
    timeout_s: float | None = None,
) -> str:
    """Continue an existing agy conversation by id (from a prior reply marker).

    Args mirror ``ask_antigravity`` plus the required ``conversation_id``.
    """
    return _execute(
        "continue",
        prompt,
        model=model,
        files=files,
        workspace=workspace,
        conversation_id=conversation_id,
        background=background,
        timeout_s=timeout_s or DEFAULT_TIMEOUT_S,
    )


@mcp.tool()
def review_with_antigravity(
    plan: str = "",
    files: list[str] | None = None,
    focus: str | None = None,
    model: str | None = None,
    workspace: str | None = None,
    background: bool = True,
    timeout_s: float | None = None,
) -> str:
    """Send a plan/design/code to agy for an adversarial review.

    Wraps the material in an adversarial-reviewer instruction that hunts for
    flaws, risks, and missing pieces. Defaults to **background** mode with a long
    timeout, since reviews can run for many minutes.

    Args:
        plan: The plan/design text to review (optional if ``files`` given).
        files: File paths to review (e.g. a plan doc, or source files).
        focus: Optional area to emphasize (e.g. "concurrency and data loss").
        model: Optional model display name.
        workspace: Optional directory to grant agy access to.
        background: Defaults to true. Set false to wait inline (short reviews).
        timeout_s: Override timeout (default 1800s in background).

    Returns:
        A background job id (poll with antigravity_result) or, if not
        background, the review text.
    """
    body = (plan or "").strip()
    if not body and not files:
        return "ERROR: provide a plan (text) and/or files to review."
    prompt = ADVERSARIAL_PREAMBLE
    if focus:
        prompt += f"\n\nPay special attention to: {focus}."
    if body:
        prompt += f"\n\n<MATERIAL>\n{body}\n</MATERIAL>"
    default_t = BACKGROUND_TIMEOUT_S if background else DEFAULT_TIMEOUT_S
    return _execute(
        "review",
        prompt,
        model=model,
        files=files,
        workspace=workspace,
        conversation_id=None,
        background=background,
        timeout_s=timeout_s or default_t,
    )


@mcp.tool()
def brainstorm_antigravity(
    topic: str,
    context: str | None = None,
    model: str | None = None,
    workspace: str | None = None,
    timeout_s: float | None = None,
) -> str:
    """Ask agy to brainstorm: generate, expand, and critique ideas on a topic.

    Args:
        topic: What to brainstorm about.
        context: Optional background/constraints to ground the ideas.
        model: Optional model display name.
        workspace: Optional directory to grant agy access to.
        timeout_s: Override the per-call timeout.
    """
    prompt = (
        "Brainstorm thoroughly on the topic below. Generate a diverse set of "
        "distinct ideas/approaches, then for each note its key upside and main "
        "risk, and end by recommending the most promising one with a short "
        "rationale.\n\nTopic: " + topic
    )
    if context:
        prompt += f"\n\nContext/constraints:\n{context}"
    return _execute(
        "brainstorm",
        prompt,
        model=model,
        files=None,
        workspace=workspace,
        conversation_id=None,
        background=False,
        timeout_s=timeout_s or DEFAULT_TIMEOUT_S,
    )


@mcp.tool()
def antigravity_image(
    prompt: str,
    output_path: str | None = None,
    workspace: str | None = None,
    timeout_s: float | None = None,
) -> str:
    """Ask agy to generate an image and save it.

    Requires that your agy account/model supports image generation.

    Args:
        prompt: Description of the image to generate.
        output_path: Where to save it. Defaults to the granted workspace.
        workspace: Directory agy may write into.
        timeout_s: Override the per-call timeout.
    """
    instr = f"Generate an image based on this description: {prompt}."
    if output_path:
        instr += f" Save the generated image to '{os.path.abspath(output_path)}'."
    ws = workspace or (os.path.dirname(os.path.abspath(output_path)) if output_path else None)
    return _execute(
        "image",
        instr,
        model=None,
        files=None,
        workspace=ws,
        conversation_id=None,
        background=False,
        timeout_s=timeout_s or BACKGROUND_TIMEOUT_S,
    )


@mcp.tool()
def antigravity_result(job_id: str) -> str:
    """Fetch the result of a background job, or report that it's still running.

    Args:
        job_id: The id returned when the job was started.
    """
    rec = _load_record(job_id)
    if rec is None:
        return f"ERROR: no job '{job_id}' found under {JOBS_DIR}."

    base = JOBS_DIR / job_id
    scratch = base / "ws"
    started = float(rec.get("started_ts", 0))
    conv = rec.get("conversation_id") or _conv_for_cwd(scratch)
    reply, transcript = _find_reply(scratch, conv)

    if reply is not None:
        rec["status"] = "done"
        rec["conversation_id"] = _conv_id_from_path(transcript) or conv
        _save_record(base, rec)
        marker = rec["conversation_id"]
        return reply + (f"\n\n[antigravity conversation_id: {marker}]" if marker else "")

    elapsed = time.time() - started
    if elapsed > float(rec.get("timeout_s", BACKGROUND_TIMEOUT_S)) + 60:
        rec["status"] = "failed"
        _save_record(base, rec)
        tail = _log_tail(base / "agy.log")
        return (
            f"ERROR: job '{job_id}' produced no reply after {int(elapsed)}s "
            f"(likely failed or stopped for a prompt). Log tail: {tail or '<none>'}"
        )
    return f"Job '{job_id}' is still running ({int(elapsed)}s elapsed). Try again shortly."


@mcp.tool()
def antigravity_cancel(job_id: str) -> str:
    """Cancel a running background job.

    Args:
        job_id: The id returned when the job was started.
    """
    rec = _load_record(job_id)
    if rec is None:
        return f"ERROR: no job '{job_id}' found."
    pid = rec.get("pid")
    if not pid:
        return f"ERROR: job '{job_id}' has no recorded process to cancel."
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(os.getpgid(pid), 9)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"ERROR: could not cancel job '{job_id}' (pid {pid}): {exc}"
    rec["status"] = "canceled"
    _save_record(JOBS_DIR / job_id, rec)
    return f"Canceled job '{job_id}' (pid {pid})."


@mcp.tool()
def antigravity_status() -> str:
    """Report bridge health and list known background jobs and their state.

    Does not spend a model call.
    """
    import shutil

    resolved = AGY_BIN if Path(AGY_BIN).is_file() else shutil.which(AGY_BIN)
    lines = []
    if resolved:
        lines.append(f"OK: agy at {resolved}; default model: {DEFAULT_MODEL or '<agy default>'}.")
    else:
        lines.append(f"ERROR: agy binary '{AGY_BIN}' not found on PATH.")

    jobs = []
    if JOBS_DIR.is_dir():
        for d in sorted(JOBS_DIR.iterdir()):
            rec = _load_record(d.name)
            if not rec:
                continue
            status = rec.get("status", "?")
            if status == "running":
                reply, _ = _find_reply(d / "ws", rec.get("conversation_id"))
                if reply is not None:
                    status = "done (unfetched)"
            jobs.append(f"  - {rec['job_id']} [{rec.get('kind')}] {status} (started {rec.get('started')})")
    if jobs:
        lines.append(f"Jobs ({len(jobs)}):")
        lines.extend(jobs)
    else:
        lines.append("No background jobs recorded.")
    return "\n".join(lines)


def main() -> None:
    """Console entry point: run the MCP server over stdio."""
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    log.info(
        "Starting antigravity-mcp (agy=%s, brain=%s, jobs=%s, model=%s)",
        AGY_BIN,
        BRAIN_DIR,
        JOBS_DIR,
        DEFAULT_MODEL or "<agy default>",
    )
    mcp.run()


if __name__ == "__main__":
    main()
