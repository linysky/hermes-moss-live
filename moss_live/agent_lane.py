"""Delegation executor: MOSS client delegation → Hermes api_server → commentary back.

MOSS sends `session.delegation.created` with an objective/purpose/context. We turn that
into a /v1/runs admission, poll to a terminal status, and hand the speakable result back
to relay, which emits `session.commentary.append`.

Aligned with hermes-gemini-live's agent_lane design, trimmed to Phase 1's needs:
- `API_SERVER_KEY` (Bearer) + `X-Hermes-Session-Key` on every call, read from .env via
  the same placeholder-filtering reader as the MOSS key.
- Runs that need approval are NEVER auto-approved; they return a speakable "ask the
  owner in Desktop" line and do not block the lane.
- No audio work happens here — this module is pure HTTP, called off the relay loop.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from . import config

DEFAULT_API_SERVER_URL = "http://127.0.0.1:8642"
RUNS_PATH = "/v1/runs"
CAPABILITIES_PATH = "/v1/capabilities"

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted"})
NEEDS_INPUT = "waiting_for_approval"
STATUS_OK = "ok"
STATUS_ABSENT = "absent"
STATUS_UNAUTHORIZED = "unauthorized"
STATUS_ERROR = "error"

MAX_SPEAKABLE_CHARS = 2000          # commentary entries are capped at 2000 Unicode chars
POLL_BACKOFF_S = (1.0, 2.0, 4.0)
MAX_RUN_SECONDS = 120.0            # tasks past 120s get an in_progress note first
IN_PROGRESS_LINE = "收到，正在处理"
NEEDS_CONFIRM_LINE = "任务需要你确认，请在桌面端查看"

# A parked approval holds its worker until the owner answers; four workers keep one
# unanswered task from locking the whole lane.
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="moss-live-lane")


class LaneUnavailable(RuntimeError):
    """The lane cannot take work; the reason is already speakable."""


def _read_key(name: str) -> str | None:
    """Placeholder-filtering secret read (same rule as config for the MOSS key)."""
    from .config import _read_dotenv, _usable
    raw = _read_dotenv(name)
    if _usable(raw):
        return raw.strip()
    env = os.environ.get(name)
    if _usable(env):
        return env.strip()
    return None


def base_url() -> str:
    return (os.environ.get(config.ENV_PREFIX + "API_SERVER_URL")
            or DEFAULT_API_SERVER_URL).strip().rstrip("/")


def key() -> str | None:
    return _read_key("API_SERVER_KEY")


def headers(session_key: str | None = None) -> dict:
    out: dict[str, str] = {}
    secret = key()
    if secret:
        out["Authorization"] = "Bearer " + secret
    if session_key:
        out["X-Hermes-Session-Key"] = session_key
    return out


def probe(session_key: str | None = None) -> tuple[str, str]:
    """(status, detail) for whether delegation can be offered to the model."""
    try:
        r = httpx.get(base_url() + CAPABILITIES_PATH, headers=headers(session_key), timeout=5.0)
    except httpx.HTTPError as exc:
        return STATUS_ABSENT, f"api_server unreachable ({type(exc).__name__})"
    if r.status_code in (401, 403):
        return STATUS_UNAUTHORIZED, f"api_server refused the lane ({r.status_code})"
    if r.status_code // 100 != 2:
        return STATUS_ERROR, f"api_server answered {r.status_code}"
    return STATUS_OK, ""


def submit(prompt: str, session_key: str | None = None) -> str:
    """POST /v1/runs → run id; accepts any 2xx."""
    try:
        r = httpx.post(base_url() + RUNS_PATH, json={"input": prompt},
                       headers=headers(session_key), timeout=30.0)
    except httpx.HTTPError as exc:
        raise LaneUnavailable(f"couldn't reach Hermes api server ({type(exc).__name__})") from exc
    if r.status_code // 100 != 2:
        raise LaneUnavailable(f"api server refused the run ({r.status_code})")
    try:
        run_id = (r.json() or {}).get("run_id")
    except ValueError as exc:
        raise LaneUnavailable("api server returned a run that was not JSON") from exc
    if not isinstance(run_id, str) or not run_id:
        raise LaneUnavailable("api server returned a run with no id")
    return run_id


def fetch(run_id: str, session_key: str | None = None) -> dict:
    try:
        r = httpx.get(f"{base_url()}{RUNS_PATH}/{run_id}",
                      headers=headers(session_key), timeout=30.0)
    except httpx.HTTPError as exc:
        raise LaneUnavailable(f"lost contact with api server ({type(exc).__name__})") from exc
    if r.status_code != 200:
        raise LaneUnavailable(f"api server answered {r.status_code} for that run")
    payload = r.json()
    if not isinstance(payload, dict):
        raise LaneUnavailable("api server returned an invalid run status")
    return payload


def speakable(text: str) -> str:
    """Trim a 40 KB tool dump to something short enough to say aloud; keep the tail."""
    flat = " ".join((text or "").split())
    if len(flat) > MAX_SPEAKABLE_CHARS:
        flat = flat[-MAX_SPEAKABLE_CHARS:]
    return flat


def await_result(run_id: str, session_key: str | None = None,
                 deadline_seconds: float = MAX_RUN_SECONDS,
                 on_needs_input=None) -> tuple[str, str]:
    """Poll to a terminal status. Blocking — call only from a worker thread."""
    started = time.monotonic()
    attempt = 0
    while True:
        row = fetch(run_id, session_key=session_key)
        state = str(row.get("status") or "")
        if state in TERMINAL_STATUSES:
            if state == "completed":
                out = row.get("final_response") or row.get("output") or ""
                return state, speakable(str(out))
            return state, speakable(str(row.get("error") or state))
        if state == NEEDS_INPUT:
            # A run awaiting approval is never auto-approved: say so, do not block.
            if on_needs_input is not None:
                on_needs_input(run_id)
            return "needs_confirm", NEEDS_CONFIRM_LINE
        if time.monotonic() - started > deadline_seconds:
            return "timed_out", IN_PROGRESS_LINE
        time.sleep(POLL_BACKOFF_S[min(attempt, len(POLL_BACKOFF_S) - 1)])
        attempt += 1


def delegation_prompt(objective: str, purpose: str = "", context: str = "") -> str:
    """Turn a delegation task into the one prompt handed to Hermes."""
    parts = [f"任务：{objective.strip()}"]
    if purpose.strip():
        parts.append(f"目的：{purpose.strip()}")
    if context.strip():
        parts.append(f"背景：{context.strip()[:1000]}")
    parts.append("请用简短、可朗读的中文回答，不要 markdown、不要列表、不要贴长路径或代码。")
    return "\n".join(parts)


def run_delegation(objective: str, purpose: str = "", context: str = "",
                   session_key: str | None = None,
                   on_in_progress=None, on_needs_input=None) -> tuple[str, str]:
    """Full round trip. Returns (status, commentary_text) for relay to append."""
    prompt = delegation_prompt(objective, purpose, context)
    try:
        run_id = submit(prompt, session_key=session_key)
    except LaneUnavailable as exc:
        return "failed", f"Hermes 暂时不可用：{exc}"

    def _poll() -> tuple[str, str]:
        return await_result(run_id, session_key=session_key, on_needs_input=on_needs_input)

    future = _POOL.submit(_poll)
    # Past 120s, send an in_progress note first; deliver the result later.
    try:
        status, text = future.result(timeout=MAX_RUN_SECONDS)
    except Exception:
        if on_in_progress is not None:
            on_in_progress(run_id, IN_PROGRESS_LINE)
        try:
            status, text = future.result()
        except Exception as exc:
            return "failed", f"Hermes 处理失败：{type(exc).__name__}"
    return status, text
