"""Delegation executor: MOSS client delegation → Hermes api_server → commentary back.

Aligned with hermes-gemini-live's agent_lane architecture (2026-12-19):
- Non-blocking: ``start_delegation`` hands a task to the worker pool and returns its id
  immediately; ``on_finished(task_id, state, text)`` is called later from a worker
  thread. Nothing about a run is awaited on the loop that carries audio.
- One ``RunBook`` per call records every task this call started (state, run id, result).
- A named serving profile routes to ``/p/<profile>/``: an unprefixed run resumes in the
  DEFAULT profile's store, so this keeps one profile's work out of another's memory.
- Credentials come from Hermes' secret scope (catalog rule 11); never a .env file.
"""
from __future__ import annotations

import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from urllib.parse import quote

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

#: Spoken output: short enough to read aloud, and a 40 KB tool dump would end the call.
#: MOSS caps one commentary entry at 2000 Unicode characters, so the cap matches it.
MAX_SPEAKABLE_CHARS = 2000
POLL_BACKOFF_S = (1.0, 2.0, 4.0)
MAX_RUN_SECONDS = 900.0
NEEDS_CONFIRM_LINE = "任务需要你确认，请在桌面端查看"
TIMED_OUT_LINE = "Hermes 还在处理，稍后会在桌面端给出结果"

#: Four workers: a task parked on an approval holds its slot while it waits, so one
#: unanswered task must not be able to lock the whole lane.
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="moss-live-lane")

#: Keeps the backend from mistaking a voice delegation for "forward this to another
#: agent": the run that receives this prompt IS the executor.
ROLE_ANCHOR = (
    "这是一条由 MOSS Live 语音助手转给 Hermes api_server 的委派任务；接手执行的 Hermes 就是你本人。"
    "直接按下面的任务内容去做，并给出可朗读的中文回答。"
    "不要因为任务里出现“后台”“发任务”“转告”之类的说法就把任务再转发给其他 agent："
    "除非任务内容明确要求联系某个具体对象，否则你就是执行者。"
)


class LaneUnavailable(RuntimeError):
    """The lane cannot take work; the reason is already speakable."""


def _read_key() -> str | None:
    """Placeholder-filtering secret read through Hermes' secret scope."""
    from .config import _lookup, _usable
    raw = _lookup("API_SERVER_KEY")
    if _usable(raw):
        return raw.strip()
    return None


@contextmanager
def _foreign_profile_scope(profile: str):
    """Bind another profile's secret scope for the duration of one read."""
    try:
        from agent.secret_scope import (build_profile_secret_scope, reset_secret_scope,
                                        set_secret_scope)
        from hermes_cli.profiles import get_profile_dir
        home = get_profile_dir(profile)
    except Exception:
        yield None
        return
    token = set_secret_scope(build_profile_secret_scope(home), profile_home=str(home))
    try:
        yield home
    finally:
        reset_secret_scope(token)


def key(profile: str | None = None) -> str | None:
    """Bearer key for ``profile``, or None to send no Authorization."""
    own = config.serving_profile()
    if not profile or profile == own or not own:
        return _read_key()
    with _foreign_profile_scope(profile):
        return _read_key()


def base_url(profile: str | None = None) -> str:
    """The api_server origin, routed to ``profile`` when one is named.

    A running gateway is multiplexed: the default listener answers ``/p/<profile>/v1/...``
    for every served profile, and an UNPREFIXED run resumes in the DEFAULT profile's
    store regardless of who called it (api_server_runs.py).
    """
    raw = (os.environ.get(config.ENV_PREFIX + "API_SERVER_URL") or "").strip()
    root = (raw or DEFAULT_API_SERVER_URL).rstrip("/")
    if not profile or profile == "default":
        return root
    return f"{root}/p/{quote(profile, safe='')}"


def headers(session_key: str | None = None, profile: str | None = None) -> dict:
    out: dict[str, str] = {}
    secret = key(profile)
    if secret:
        out["Authorization"] = "Bearer " + secret
    if session_key:
        out["X-Hermes-Session-Key"] = session_key
    return out


def probe(session_key: str | None = None, profile: str | None = None) -> tuple[str, str]:
    """(status, detail) for whether delegation can be offered to the model."""
    try:
        r = httpx.get(base_url(profile) + CAPABILITIES_PATH,
                      headers=headers(session_key, profile), timeout=8.0)
    except httpx.HTTPError as exc:
        return STATUS_ABSENT, f"api_server unreachable ({type(exc).__name__})"
    if r.status_code in (401, 403):
        return STATUS_UNAUTHORIZED, f"api_server refused the lane ({r.status_code})"
    if r.status_code // 100 != 2:
        return STATUS_ERROR, f"api_server answered {r.status_code}"
    return STATUS_OK, ""


def submit(prompt: str, session_key: str | None = None,
           profile: str | None = None) -> str:
    """POST /v1/runs → run id; accepts any 2xx."""
    try:
        r = httpx.post(base_url(profile) + RUNS_PATH, json={"input": prompt},
                       headers=headers(session_key, profile), timeout=30.0)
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


def fetch(run_id: str, session_key: str | None = None,
          profile: str | None = None) -> dict:
    try:
        r = httpx.get(f"{base_url(profile)}{RUNS_PATH}/{run_id}",
                      headers=headers(session_key, profile), timeout=30.0)
    except httpx.HTTPError as exc:
        raise LaneUnavailable(f"lost contact with api server ({type(exc).__name__})") from exc
    if r.status_code != 200:
        raise LaneUnavailable(f"api server answered {r.status_code} for that run")
    payload = r.json()
    if not isinstance(payload, dict):
        raise LaneUnavailable("api server returned an invalid run status")
    return payload


def speakable(text: str) -> str:
    """Prose the model can read aloud: no markdown furniture, no bare paths, no code."""
    if not text:
        return ""
    body = text if len(text) <= MAX_SPEAKABLE_CHARS else text[-MAX_SPEAKABLE_CHARS:]
    body = re.sub(r"```.*?```", " (code omitted) ", body, flags=re.S)
    body = re.sub(r"`([^`]*)`", r"\1", body)
    body = re.sub(r"^#{1,6}\s*", "", body, flags=re.M)
    body = re.sub(r"[*_]{1,3}", "", body)
    body = re.sub(r"[A-Za-z]:\\\\[^\s]+", "a file path", body)
    body = re.sub(r"(?<!\w)(?:/[\w.-]){2,}/", "a file path", body)
    body = re.sub(r"\s+", " ", body)
    return body.strip()[:MAX_SPEAKABLE_CHARS]


def await_result(run_id: str, session_key: str | None = None,
                 deadline_seconds: float = MAX_RUN_SECONDS,
                 profile: str | None = None) -> tuple[str, str]:
    """Poll to a terminal status. Blocking — call it only from a worker thread."""
    started = time.monotonic()
    attempt = 0
    while True:
        row = fetch(run_id, session_key=session_key, profile=profile)
        state = str(row.get("status") or "")
        if state in TERMINAL_STATUSES:
            if state == "completed":
                out = row.get("final_response") or row.get("output") or ""
                return state, speakable(str(out))
            return state, speakable(str(row.get("error") or state))
        if state == NEEDS_INPUT:
            # A run awaiting approval is never auto-approved; say so and stop waiting.
            return "needs_confirm", NEEDS_CONFIRM_LINE
        if time.monotonic() - started > deadline_seconds:
            return "timed_out", TIMED_OUT_LINE
        time.sleep(POLL_BACKOFF_S[min(attempt, len(POLL_BACKOFF_S) - 1)])
        attempt += 1


def delegation_prompt(objective: str, purpose: str = "", context: str = "") -> str:
    """Turn a delegation task into the one prompt handed to Hermes."""
    parts = [ROLE_ANCHOR, f"任务：{objective.strip()}"]
    if purpose.strip():
        parts.append(f"目的：{purpose.strip()}")
    if context.strip():
        parts.append(f"背景：{context.strip()[:1000]}")
    parts.append("请用简短、可朗读的中文回答，不要 markdown、不要列表、不要贴长路径或代码。")
    return "\n".join(parts)


class RunBook:
    """The board for one voice call: every task it started and where it stands."""

    def __init__(self) -> None:
        self._tasks: dict[str, dict] = {}
        self._lock = threading.Lock()

    def register(self, task_id: str, prompt: str) -> None:
        with self._lock:
            self._tasks[task_id] = {"id": task_id, "prompt": prompt[:120], "run_id": None,
                                    "state": "running", "result": ""}

    def run_id(self, task_id: str) -> str | None:
        with self._lock:
            task = self._tasks.get(task_id)
            return task["run_id"] if task else None

    def attach_run(self, task_id: str, run_id: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is not None:
                task["run_id"] = run_id

    def set_state(self, task_id: str, state: str, *, result: str = "") -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            task["state"] = state
            if result:
                task["result"] = result[:MAX_SPEAKABLE_CHARS]

    def pending(self) -> list[str]:
        with self._lock:
            return sorted(tid for tid, task in self._tasks.items()
                          if task["state"] in ("running", "needs_input"))

    def board(self) -> str:
        with self._lock:
            rows = list(self._tasks.values())
        if not rows:
            return "No tasks have been started in this call."
        return "\n".join(
            f"#{t['id']} [{t['state']}] {t['prompt']}"
            + (f" — {t['result'][:200]}" if t["state"] == "completed" and t["result"] else "")
            for t in rows)


def start_delegation(objective: str, purpose: str = "", context: str = "",
                     session_key: str | None = None, profile: str | None = None,
                     on_finished=None, book: RunBook | None = None,
                     task_id: str | None = None) -> str:
    """Hand a delegation to the pool and return its task id immediately.

    ``on_finished(task_id, state, text)`` is called later from a worker thread; the
    caller owns whatever it takes to get that result back onto its event loop.
    """
    task_id = task_id or uuid.uuid4().hex[:8]
    prompt = delegation_prompt(objective, purpose, context)
    if book is not None:
        book.register(task_id, objective)

    def worker() -> tuple[str, str]:
        try:
            run_id = submit(prompt, session_key=session_key, profile=profile)
            if book is not None:
                book.attach_run(task_id, run_id)
            return await_result(run_id, session_key=session_key, profile=profile)
        except LaneUnavailable as exc:
            return "failed", speakable(str(exc))

    future = _POOL.submit(worker)

    def deliver() -> None:
        state, text = future.result()
        if book is not None:
            book.set_state(task_id, state, result=text)
        if on_finished is not None:
            on_finished(task_id, state, text)

    watcher = threading.Thread(target=deliver, name=f"moss-live-deliver-{task_id}", daemon=True)
    future.add_done_callback(lambda _f: watcher.start())
    return task_id
