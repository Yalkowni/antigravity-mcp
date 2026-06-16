"""Unit tests for the antigravity-mcp bridge.

The agy subprocess is stubbed and all on-disk paths (brain/, cache, jobs) are
redirected to a tmp dir, so no real agy install or model call is needed.
"""

import json
import subprocess

import pytest

import antigravity_mcp as ag


def _reply_entry(text):
    return {"source": "MODEL", "status": "DONE", "type": "PLANNER_RESPONSE", "content": text}


def _write_transcript(brain, conv_id, *entries):
    path = brain / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    brain = tmp_path / "brain"
    cache = tmp_path / "cache" / "last_conversations.json"
    jobs = tmp_path / "jobs"
    brain.mkdir()
    cache.parent.mkdir(parents=True)
    jobs.mkdir()
    monkeypatch.setattr(ag, "BRAIN_DIR", brain)
    monkeypatch.setattr(ag, "CACHE_FILE", cache)
    monkeypatch.setattr(ag, "JOBS_DIR", jobs)
    monkeypatch.setattr(ag, "FLUSH_WAIT", 1.0)
    return {"brain": brain, "cache": cache, "jobs": jobs}


def _stub_sync(monkeypatch, env, reply_text="the answer", conv_id="conv-x", returncode=0, stderr=""):
    """Stub subprocess.run so that 'running' agy writes the cache + transcript."""

    def fake_run(cmd, cwd=None, **kwargs):
        if returncode == 0:
            env["cache"].write_text(json.dumps({cwd: conv_id}), encoding="utf-8")
            _write_transcript(env["brain"], conv_id, _reply_entry(reply_text))
        return subprocess.CompletedProcess(cmd, returncode, stdout="", stderr=stderr)

    monkeypatch.setattr(ag.subprocess, "run", fake_run)


# --------------------------- synchronous asks ---------------------------- #


def test_ask_returns_reply_via_cache(env, monkeypatch):
    _stub_sync(monkeypatch, env, reply_text="hello back", conv_id="c1")
    out = ag.ask_antigravity("hi")
    assert "hello back" in out
    assert "c1" in out


def test_ask_passes_model_and_files(env, monkeypatch, tmp_path):
    seen = {}
    f = tmp_path / "code.py"
    f.write_text("x = 1", encoding="utf-8")

    def fake_run(cmd, cwd=None, **kwargs):
        seen["cmd"] = cmd
        env["cache"].write_text(json.dumps({cwd: "c2"}), encoding="utf-8")
        _write_transcript(env["brain"], "c2", _reply_entry("ok"))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(ag.subprocess, "run", fake_run)
    ag.ask_antigravity("q", model="Gemini 3 Pro", files=[str(f)])
    assert "--model" in seen["cmd"] and "Gemini 3 Pro" in seen["cmd"]
    assert "--add-dir" in seen["cmd"]
    assert any(str(tmp_path) in part for part in seen["cmd"])


def test_ask_nonzero_exit(env, monkeypatch):
    _stub_sync(monkeypatch, env, returncode=2, stderr="boom")
    out = ag.ask_antigravity("q")
    assert out.startswith("ERROR:") and "code 2" in out and "boom" in out


def test_ask_binary_missing(env, monkeypatch):
    def fake_run(cmd, cwd=None, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(ag.subprocess, "run", fake_run)
    out = ag.ask_antigravity("q")
    assert out.startswith("ERROR:") and "agy binary" in out


def test_ask_timeout(env, monkeypatch):
    def fake_run(cmd, cwd=None, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(ag.subprocess, "run", fake_run)
    out = ag.ask_antigravity("q", timeout_s=1)
    assert out.startswith("ERROR:") and "did not finish" in out


def test_continue_passes_conversation_flag(env, monkeypatch):
    seen = {}

    def fake_run(cmd, cwd=None, **kwargs):
        seen["cmd"] = cmd
        env["cache"].write_text(json.dumps({cwd: "resume"}), encoding="utf-8")
        _write_transcript(env["brain"], "resume", _reply_entry("continued"))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(ag.subprocess, "run", fake_run)
    out = ag.continue_antigravity("more", conversation_id="resume")
    assert "--conversation" in seen["cmd"] and "resume" in seen["cmd"]
    assert "continued" in out


# ------------------------------ review ----------------------------------- #


def test_review_requires_input(env):
    assert ag.review_with_antigravity().startswith("ERROR:")


def test_review_sync_wraps_adversarial(env, monkeypatch):
    seen = {}

    def fake_run(cmd, cwd=None, **kwargs):
        seen["cmd"] = cmd
        env["cache"].write_text(json.dumps({cwd: "r1"}), encoding="utf-8")
        _write_transcript(env["brain"], "r1", _reply_entry("found 3 flaws"))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(ag.subprocess, "run", fake_run)
    out = ag.review_with_antigravity(plan="ship it on friday", background=False)
    prompt_arg = seen["cmd"][2]
    assert "adversarial" in prompt_arg.lower()
    assert "ship it on friday" in prompt_arg
    assert "found 3 flaws" in out


# --------------------------- background jobs ----------------------------- #


class _FakePopen:
    def __init__(self, *a, **k):
        self.pid = 4242


def test_background_returns_job_id_and_record(env, monkeypatch):
    monkeypatch.setattr(ag.subprocess, "Popen", _FakePopen)
    out = ag.review_with_antigravity(plan="big plan", background=True)
    assert "Started background" in out
    # a job record exists
    jobs = list(env["jobs"].iterdir())
    assert len(jobs) == 1
    rec = json.loads((jobs[0] / "job.json").read_text())
    assert rec["kind"] == "review"
    assert rec["pid"] == 4242
    assert rec["status"] == "running"


def test_result_running_then_done(env, monkeypatch):
    monkeypatch.setattr(ag.subprocess, "Popen", _FakePopen)
    ag.ask_antigravity("slow q", background=True)
    job_id = next(env["jobs"].iterdir()).name

    # Nothing written yet → still running.
    assert "still running" in ag.antigravity_result(job_id)

    # Simulate agy finishing: cache + transcript appear for the scratch cwd.
    scratch = str((env["jobs"] / job_id / "ws"))
    env["cache"].write_text(json.dumps({scratch: "done-conv"}), encoding="utf-8")
    _write_transcript(env["brain"], "done-conv", _reply_entry("final result"))
    out = ag.antigravity_result(job_id)
    assert "final result" in out
    assert "done-conv" in out


def test_result_unknown_job(env):
    assert ag.antigravity_result("nope").startswith("ERROR:")


def test_no_tools_directive_prepended_by_default(env, monkeypatch):
    captured = {}

    def fake_run(cmd, cwd=None, **kwargs):
        captured["cmd"] = cmd
        env["cache"].write_text(json.dumps({cwd: "c"}), encoding="utf-8")
        _write_transcript(env["brain"], "c", _reply_entry("x"))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(ag.subprocess, "run", fake_run)
    ag.ask_antigravity("hello")
    prompt_arg = captured["cmd"][2]
    assert "do not run terminal" in prompt_arg.lower()


def test_progress_running_then_done(env, monkeypatch):
    monkeypatch.setattr(ag.subprocess, "Popen", _FakePopen)
    ag.ask_antigravity("q", background=True)
    jid = next(env["jobs"].iterdir()).name

    # No transcript indexed yet — not done, awaiting first activity.
    assert "DONE" not in ag.antigravity_progress(jid)

    scratch = str(env["jobs"] / jid / "ws")
    env["cache"].write_text(json.dumps({scratch: "pconv"}), encoding="utf-8")

    # In-progress: an intermediate entry, no DONE reply yet.
    p = env["brain"] / "pconv" / ".system_generated" / "logs" / "transcript.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps({"source": "MODEL", "type": "PLANNER_RESPONSE", "status": "IN_PROGRESS", "content": "thinking..."}) + "\n",
        encoding="utf-8",
    )
    assert "finalizing" in ag.antigravity_progress(jid).lower()

    # Finished.
    _write_transcript(env["brain"], "pconv", _reply_entry("final"))
    assert "DONE" in ag.antigravity_progress(jid)


def test_status_lists_jobs(env, monkeypatch):
    monkeypatch.setattr(ag, "AGY_BIN", "definitely-not-real-xyz")
    monkeypatch.setattr(ag.subprocess, "Popen", _FakePopen)
    ag.ask_antigravity("q", background=True)
    out = ag.antigravity_status()
    assert "Jobs (1)" in out
    assert "ask" in out
