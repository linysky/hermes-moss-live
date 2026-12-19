"""Core relay: browser WebSocket <-> MOSS-Live WebSocket, with playback-ack state machine.

MOSS wire (Verified 2026-12-14 + official event tables):
- Upstream JSON text frames carry ``action``; downstream events carry ``action`` + ``data``.
- Upstream audio = bare binary 16 kHz mono PCM S16LE (20 ms frames); downstream audio
  = bare binary 48 kHz mono PCM S16LE, preceded by a ``response.audio.context`` frame
  carrying {chunk_id, run_id, turn_id}.
- Playback acknowledgements are MANDATORY: without them MOSS sends
  ``response.interrupted`` reason=playback_timeout and cuts the reply off.

Browser <-> backend wire (our own small JSON text vocabulary; base64 audio so both
directions stay on text frames, mirroring hermes-gemini-live's renderer contract):
  browser -> backend: audio, chunk_done, playback_done, playback_stopped, close
  backend -> browser: ready, state, audio, audio_done, clear_playback, in_text,
                      out_text, delegation, usage, error

The key is spent only in the MOSS handshake header and never enters a browser frame.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from collections import deque
from typing import Any

from . import agent_lane, config

logger = logging.getLogger(__name__)

MAX_BROWSER_FRAME_BYTES = 256 * 1024
MAX_UPLOAD_BYTES = 640 * 2  # 20 ms @ 16 kHz mono s16le = 640 B

#: How long the model must have been silent before a commentary note reaches it.
QUIET_BEFORE_NOTE_S = 1.0
#: How long a released note blocks the next one when the model never speaks in
#: response to it — the escape hatch so one ignored note cannot jam the queue forever.
NOTE_RESPONSE_TIMEOUT_S = 15.0


def _dump(frame: dict) -> str:
    return json.dumps(frame, ensure_ascii=False, separators=(",", ":"))


def _loads(message: str) -> dict:
    try:
        value = json.loads(message)
        return value if isinstance(value, dict) else {}
    except (ValueError, TypeError):
        return {}


def _safe(error: BaseException) -> str:
    """Redact anything that looks like key material from an error shown to the client."""
    text = str(error) or type(error).__name__
    if "key" in text.lower() or "Bearer" in text or "sk-" in text:
        return "the MOSS Live socket failed"
    return text[:400]


class MossSession:
    """One MOSS-Live WebSocket connection, opened with the key in the handshake header."""

    def __init__(self, ws: Any):
        self.ws = ws
        self.session_id: str | None = None
        self.usage: dict = {}
        # Pending audio context -> chunk_id/run_id/turn_id for the NEXT binary frame.
        self.pending_context: dict | None = None
        # Chunks the browser has not acknowledged yet: chunk_id -> {run_id, turn_id}
        self.unacked: dict[str, dict] = {}
        self.current_run: dict = {}

    @classmethod
    async def open(cls) -> "MossSession":
        try:
            from websockets.asyncio.client import connect
        except ImportError:  # websockets < 14
            from websockets.client import connect  # type: ignore[no-redef]
        key = config.resolve_key()
        # Verified: Authorization ONLY in the handshake header, never in the URL.
        ws = await connect(config.WS_URL, additional_headers={"Authorization": f"Bearer {key}"},
                           max_size=None, ping_interval=20, ping_timeout=20)
        return cls(ws)

    async def send_action(self, action: str, **fields: Any) -> None:
        frame = {"action": action, **fields}
        await self.ws.send(_dump(frame))

    async def send_frame(self, frame: dict) -> None:
        """Send a pre-built action frame (used by the NoteQueue)."""
        await self.ws.send(_dump(frame))

    async def send_audio(self, pcm: bytes) -> None:
        # Verified: pure-audio mode needs NO tagged-v1 prefix; raw binary is fine.
        await self.ws.send(pcm)

    async def recv(self) -> tuple[str, Any]:
        """Return ('json', dict) or ('audio', bytes)."""
        raw = await self.ws.recv()
        if isinstance(raw, (bytes, bytearray)):
            return "audio", bytes(raw)
        try:
            return "json", json.loads(raw)
        except (ValueError, TypeError):
            return "json", {}

    async def close(self) -> None:
        try:
            await self.ws.close()
        except Exception:
            pass


async def _open_and_attach(browser: Any) -> MossSession | None:
    """Handshake + attach_session + optional session.update + mic_state."""
    try:
        moss = await MossSession.open()
    except config.ConfigError as exc:
        await browser.send_text(_dump({"type": "error", "detail": str(exc)}))
        return None
    except Exception as exc:
        logger.warning("moss-live: handshake failed: %s", type(exc).__name__)
        await browser.send_text(_dump({"type": "error", "detail": "could not open the MOSS Live socket"}))
        return None

    # 1. attach_session with client delegation (Verified event step 1)
    await moss.send_action("attach_session", session_id=None,
                           delegation={"type": "client"})
    try:
        kind, frame = await asyncio.wait_for(moss.recv(), timeout=15)
    except (asyncio.TimeoutError, Exception) as exc:
        logger.warning("moss-live: no session_attached: %s", type(exc).__name__)
        await browser.send_text(_dump({"type": "error", "detail": "MOSS did not attach the session"}))
        await moss.close()
        return None
    if kind != "json" or frame.get("action") != "session_attached":
        await browser.send_text(_dump({"type": "error", "detail": "unexpected MOSS attach reply"}))
        await moss.close()
        return None
    data = frame.get("data") or {}
    moss.session_id = data.get("session_id")
    logger.info("moss-live: session_attached model=%s delegation=%s memory_scope=%s",
                data.get("actual_model_id"), data.get("delegation"), data.get("memory_scope"))

    # 2. optional session.update (instructions / custom tools), wait for session.updated
    # Official: settings go INSIDE a `session` object (session.instructions / .tools /
    # .persona); putting `instructions` at the top level earns invalid_public_request.
    # persona.name = Hermes so the model stops introducing itself as 小默.
    await moss.send_action("session.update", session={
        "persona": {"name": "Hermes"},
        "instructions": config.instructions(),
    })
    try:
        kind, upd = await asyncio.wait_for(moss.recv(), timeout=10)
        if kind == "json" and upd.get("action") == "session.updated":
            err = (upd.get("data") or {}).get("error")
            if err not in ("", None):
                logger.warning("moss-live: session.update refused: %s", str(err)[:120])
    except asyncio.TimeoutError:
        pass  # session.update is optional; continue either way

    # 3. mic on (Verified event step 3)
    await moss.send_action("mic_state", enabled=True)
    await browser.send_text(_dump({"type": "ready", "model": config.model(),
                                   "session_id": moss.session_id or "",
                                   "half_duplex": config.half_duplex()}))
    return moss


async def _browser_to_moss(browser: Any, moss: MossSession, done: asyncio.Event) -> None:
    """Browser frames -> MOSS: audio up, playback acks up, close."""
    while True:
        message = await browser.receive()
        if message.get("type") == "websocket.disconnect":
            done.set()
            return
        raw = message.get("text") or message.get("bytes")
        if raw is None:
            continue
        if isinstance(raw, bytes):
            # Bare binary uplink is accepted too, for worklet implementations that
            # skip JSON framing.
            if len(raw) <= MAX_UPLOAD_BYTES * 4:
                await moss.send_audio(raw)
            continue
        if len(raw) > MAX_BROWSER_FRAME_BYTES:
            continue
        frame = _loads(raw)
        kind = frame.get("type")
        if kind == "audio":
            try:
                pcm = base64.b64decode(frame.get("data") or "", validate=True)
            except Exception:
                continue
            if pcm and len(pcm) <= MAX_UPLOAD_BYTES * 4:
                await moss.send_audio(pcm)
        elif kind == "chunk_done":
            chunk_id = str(frame.get("chunk_id") or "")
            meta = moss.unacked.pop(chunk_id, None)
            if meta:
                await moss.send_action("playback.chunk.completed",
                                       run_id=meta["run_id"], turn_id=meta["turn_id"],
                                       chunk_id=chunk_id)
        elif kind == "playback_done":
            run_id, turn_id = frame.get("run_id"), frame.get("turn_id")
            if run_id and turn_id:
                await moss.send_action("playback.completed", run_id=run_id, turn_id=turn_id)
        elif kind == "playback_stopped":
            # Official: playback.stopped REQUIRES run_id + turn_id (played_audio_ms is
            # only recommended). The browser need not echo them — fill from the last
            # reply they refer to (set by response.created / response.audio.stop).
            body = {}
            rid = frame.get("run_id") or moss.current_run.get("run_id")
            tid = frame.get("turn_id") or moss.current_run.get("turn_id")
            if rid:
                body["run_id"] = rid
            if tid:
                body["turn_id"] = tid
            if frame.get("played_audio_ms") is not None:
                body["played_audio_ms"] = frame["played_audio_ms"]
            await moss.send_action("playback.stopped", **body)
        elif kind == "close":
            # Verified: session.close -> session.closed with usage. Do NOT set done here:
            # the down pump must stay alive to receive session.closed and deliver the
            # usage frame to the browser.
            await moss.send_action("session.close")
            return


def _commentary(delegation_id: str, content: str, status: str = "completed") -> dict:
    """Build a session.commentary.append action (official field names)."""
    return {"action": "session.commentary.append", "content": content[:2000],
            "delegation_id": delegation_id or None,
            "event_id": str(uuid.uuid4()), "status": status}


class NoteQueue:
    """Commentary notes, released one at a time in the gaps between the model's speech.

    Two tiers, FIFO within each: an urgent note (a task waiting for confirmation) goes
    ahead of finished-task results. One at a time: several delegations can finish during
    one long answer, and handing the model every note at once turns the report into
    noise it answers once, partially. So a released note also arms an in-flight wait —
    the next note is held until the model has actually spoken in response to this one
    (any audio frame after the send), or NOTE_RESPONSE_TIMEOUT_S passes.
    """

    def __init__(self, moss: "MossSession", clock=None) -> None:
        self._moss = moss
        self._clock = clock or time.monotonic
        self._notes: deque[dict] = deque()
        self._urgent: deque[dict] = deque()
        self._spoken_at = 0.0
        self._sent_at = 0.0
        # Serialised releases: several finishers land on the same tick.
        self._lock = asyncio.Lock()

    def speaking(self) -> None:
        """Stamp the model as busy; called for every audio frame forwarded."""
        self._spoken_at = self._clock()
        if self._sent_at and self._spoken_at > self._sent_at:
            # Speech after a note went out is the model answering that note.
            self._sent_at = 0.0

    def push(self, frame: dict, *, urgent: bool = False) -> None:
        (self._urgent if urgent else self._notes).append(frame)

    def waiting(self) -> int:
        return len(self._urgent) + len(self._notes)

    async def release_quietly(self) -> bool:
        """Send one note if the model has stopped speaking. True when it did.

        The note is reserved (popped) before the send and put back at the head of its
        tier if the send fails, so a socket that dies mid-delivery must not eat the
        result — the pump tries again on its next wake-up.
        """
        async with self._lock:
            now = self._clock()
            if self._sent_at and now - self._sent_at < NOTE_RESPONSE_TIMEOUT_S:
                return False
            if now - self._spoken_at < QUIET_BEFORE_NOTE_S:
                return False
            source = self._urgent or self._notes
            if not source:
                return False
            frame = source.popleft()
            try:
                await self._moss.send_frame(frame)
            except BaseException:
                source.appendleft(frame)
                raise
            self._sent_at = self._clock()
            return True


def _hand_off(coro, loop: asyncio.AbstractEventLoop, task_id: str, why: str) -> None:
    try:
        asyncio.run_coroutine_threadsafe(coro, loop)
    except RuntimeError:
        # The loop is gone: the call ended while Hermes was still working.
        logger.info("moss-live: task %s %s after its call closed", task_id, why)


async def _release(notes: NoteQueue, task_id: str, why: str) -> None:
    """Try to speak a note straight away if the model happens to be quiet."""
    try:
        await notes.release_quietly()
    except Exception as exc:
        logger.info("moss-live: task %s %s but the call is closing (%s)",
                    task_id, why, type(exc).__name__)


def _make_finisher(notes: NoteQueue, browser: Any, loop: asyncio.AbstractEventLoop,
                   book: agent_lane.RunBook):
    """A worker-thread callback that queues a finished result for the next quiet gap."""
    def on_finished(task_id: str, state: str, text: str) -> None:
        async def deliver() -> None:
            # A task MOSS already cancelled has no one waiting for its result.
            if state != "cancelled":
                if state == "completed":
                    cstatus = "completed"
                elif state == "needs_confirm":
                    cstatus = "in_progress"
                else:
                    cstatus = "failed"
                notes.push(_commentary(task_id, text, cstatus),
                           urgent=(state == "needs_confirm"))
            try:
                await browser.send_text(_dump({"type": "delegation",
                                               "count": len(book.pending())}))
            except Exception:
                pass
            await _release(notes, task_id, "finished")

        _hand_off(deliver(), loop, task_id, "finished")

    return on_finished


def _make_progress(notes: NoteQueue, loop: asyncio.AbstractEventLoop,
                   book: agent_lane.RunBook):
    """A worker-thread callback that queues the 120s in-progress note once."""
    def on_progress(task_id: str) -> None:
        async def deliver() -> None:
            if book.state(task_id) == "cancelled":
                return
            notes.push(_commentary(task_id, agent_lane.IN_PROGRESS_LINE, "in_progress"))
            await _release(notes, task_id, "in progress")

        _hand_off(deliver(), loop, task_id, "in progress")

    return on_progress


async def _start_delegation(frame: dict, browser: Any, session_key: str | None,
                            profile: str | None, notes: NoteQueue,
                            book: agent_lane.RunBook,
                            loop: asyncio.AbstractEventLoop) -> None:
    """session.delegation.created → non-blocking pool work; result returns via NoteQueue."""
    data = frame.get("data") or {}
    delegation = data.get("delegation") or {}
    did = str(delegation.get("id") or "")
    objective = str(data.get("objective") or "")
    purpose = str(data.get("purpose") or "")
    # Official: data.context is an ARRAY of {role, content}, up to 6 entries
    ctx_parts = data.get("context") if isinstance(data.get("context"), list) else []
    context = "\n".join(f"{c.get('role','')}: {c.get('content','')}" for c in ctx_parts
                        if isinstance(c, dict))
    logger.info("moss-live: delegation.created id=%s objective=%s purpose=%s",
                did, objective[:80], purpose)
    if not did or book.has(did):
        return
    agent_lane.start_delegation(
        objective, purpose, context,
        session_key=session_key, profile=profile,
        on_finished=_make_finisher(notes, browser, loop, book),
        on_progress=_make_progress(notes, loop, book),
        book=book, task_id=did)
    await browser.send_text(_dump({"type": "delegation", "count": len(book.pending())}))


async def _moss_to_browser(browser: Any, moss: MossSession, done: asyncio.Event,
                           session_key: str | None, profile: str | None,
                           notes: NoteQueue, book: agent_lane.RunBook) -> None:
    """MOSS events/binary -> browser frames; maintain playback-ack state machine."""
    loop = asyncio.get_running_loop()
    while True:
        # Wake up at least every QUIET_BEFORE_NOTE_S so a queued result can be
        # released in the gap once the model stops talking.
        try:
            kind, frame = await asyncio.wait_for(moss.recv(), timeout=QUIET_BEFORE_NOTE_S)
        except asyncio.TimeoutError:
            await notes.release_quietly()
            continue
        if kind == "audio":
            notes.speaking()
            # Pair with the most recent response.audio.context (Verified ordering).
            ctx = moss.pending_context or {}
            moss.pending_context = None
            chunk_id = str(ctx.get("chunk_id") or uuid.uuid4())
            run_id, turn_id = ctx.get("run_id"), ctx.get("turn_id")
            moss.current_run = {"run_id": run_id, "turn_id": turn_id}
            if chunk_id:
                moss.unacked[chunk_id] = {"run_id": run_id, "turn_id": turn_id}
            await browser.send_text(_dump({
                "type": "audio", "data": base64.b64encode(frame).decode(),
                "chunk_id": chunk_id, "run_id": run_id, "turn_id": turn_id,
                "mime": "audio/pcm;rate=48000"}))
            continue

        action = frame.get("action") or frame.get("type") or ""
        data = frame.get("data") or {}

        if action == "input.speech.started":
            await browser.send_text(_dump({"type": "state", "state": "listening"}))
        elif action == "input.speech.stopped":
            await browser.send_text(_dump({"type": "state", "state": "thinking"}))
        elif action == "input.transcript.done":
            text = data.get("text") or frame.get("text") or ""
            logger.info("moss-live: in_text %r", text[:200])
            await browser.send_text(_dump({"type": "in_text", "text": text}))
        elif action == "response.created":
            moss.current_run = {"run_id": data.get("run_id") or frame.get("run_id"),
                                "turn_id": data.get("turn_id") or frame.get("turn_id")}
        elif action == "response.audio.started":
            await browser.send_text(_dump({"type": "state", "state": "speaking"}))
        elif action == "response.audio.context":
            moss.pending_context = {
                "chunk_id": data.get("chunk_id") or frame.get("chunk_id") or uuid.uuid4(),
                "run_id": data.get("run_id") or frame.get("run_id"),
                "turn_id": data.get("turn_id") or frame.get("turn_id")}
        elif action == "response.audio.done":
            await browser.send_text(_dump({"type": "audio_done",
                                           "run_id": data.get("run_id") or moss.current_run.get("run_id"),
                                           "turn_id": data.get("turn_id") or moss.current_run.get("turn_id")}))
        elif action == "output.transcript.done":
            text = data.get("text") or frame.get("text") or ""
            logger.info("moss-live: out_text %r", text[:200])
            await browser.send_text(_dump({"type": "out_text", "text": text}))
        elif action in ("response.audio.stop", "response.interrupted"):
            # Verified interrupt: clear the browser's playback queue immediately.
            # Official: response.audio.stop carries data.run_id + data.turn_id, and
            # the playback.stopped we send back MUST echo them → remember them here.
            rid = data.get("run_id") or frame.get("run_id") or moss.current_run.get("run_id")
            tid = data.get("turn_id") or frame.get("turn_id") or moss.current_run.get("turn_id")
            logger.info("moss-live: %s reason=%s run=%s", action,
                        data.get("reason") or frame.get("reason") or "-", rid)
            if rid or tid:
                moss.current_run = {"run_id": rid, "turn_id": tid}
            moss.unacked.clear()
            moss.pending_context = None
            await browser.send_text(_dump({"type": "clear_playback",
                                           "run_id": rid, "turn_id": tid}))
            await browser.send_text(_dump({"type": "state", "state": "listening"}))
        elif action == "response.ended":
            await browser.send_text(_dump({"type": "state", "state": "listening"}))
        elif action == "session.delegation.created":
            await _start_delegation(frame, browser, session_key, profile, notes, book, loop)
        elif action == "session.delegation.cancelled":
            did = str((data.get("delegation") or {}).get("id") or "")
            logger.info("moss-live: delegation cancelled %s", did)
            if did:
                book.set_state(did, "cancelled")
                run_id = book.run_id(did)
                if run_id:
                    try:
                        await asyncio.to_thread(agent_lane.stop, run_id,
                                                session_key, profile)
                    except Exception as exc:
                        logger.info("moss-live: stop %s failed: %s",
                                    did, type(exc).__name__)
                await browser.send_text(_dump({"type": "delegation",
                                               "count": len(book.pending())}))
        elif action == "session.closed":
            moss.usage = data.get("usage") or {}
            await browser.send_text(_dump({"type": "usage", "usage": moss.usage}))
            logger.info("moss-live: session.closed usage=%s", moss.usage)
            done.set()
            return
        elif action == "error" or data.get("error"):
            detail = str((data.get("error") or frame.get("error") or {}).get("message")
                         if isinstance(data.get("error") or frame.get("error"), dict)
                         else (data.get("error") or frame.get("error") or "MOSS error"))[:400]
            logger.warning("moss-live: server error %s", detail[:200])
            await browser.send_text(_dump({"type": "error", "detail": detail}))
        # Unknown frames are dropped: the renderer's vocabulary is closed.


async def run_relay(browser: Any, session_key: str | None = None,
                    profile: str | None = None) -> None:
    """Own the whole call. The caller has already accepted the upgrade.

    Same shape as hermes-gemini-live: one browser socket owns one upstream
    session; there is no process-wide call lock (a hang-up releases everything
    before its socket closes, so a quick redial never hits "already running").
    """
    # The serving home decides the profile — an unprefixed run resumes in the
    # default profile's store, so delegated work must land in the right memory.
    profile = profile or config.serving_profile()
    # Probe the delegation lane off the audio loop (network round trip).
    lane_status, lane_detail = await asyncio.to_thread(agent_lane.probe, session_key, profile)
    if lane_status != agent_lane.STATUS_OK:
        logger.warning("moss-live: agent lane unavailable (%s: %s)", lane_status, lane_detail)
    moss = await _open_and_attach(browser)
    if moss is None:
        return
    done = asyncio.Event()
    book = agent_lane.RunBook()
    notes = NoteQueue(moss)
    up = asyncio.create_task(_browser_to_moss(browser, moss, done))
    down = asyncio.create_task(_moss_to_browser(browser, moss, done, session_key, profile,
                                                notes, book))
    try:
        # End when either pump ends, or when session.close produced session.closed.
        stopper = asyncio.create_task(done.wait())
        finished, pending = await asyncio.wait(
            {up, down, stopper}, return_when=asyncio.FIRST_COMPLETED)
        # An orderly browser close ends the up pump first; keep the down pump alive
        # briefly so session.closed (with usage) reaches the browser.
        if up in finished and not done.is_set():
            try:
                await asyncio.wait_for(done.wait(), timeout=8)
            except asyncio.TimeoutError:
                pass
        for t in finished:
            err = t.exception() if not t.cancelled() else None
            if err and not isinstance(err, (asyncio.TimeoutError,)):
                logger.info("moss-live: pump ended: %s: %s", type(err).__name__, _safe(err))
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    finally:
        for t in (up, down):
            if t.done() and not t.cancelled():
                t.exception()
        # On a browser-side drop, make sure MOSS gets session.close and we read usage.
        if not moss.usage:
            try:
                await moss.send_action("session.close")
                for _ in range(10):
                    kind, frame = await asyncio.wait_for(moss.recv(), timeout=2)
                    if kind == "json" and (frame.get("action") or "") == "session.closed":
                        moss.usage = (frame.get("data") or {}).get("usage") or {}
                        logger.info("moss-live: usage at teardown=%s", moss.usage)
                        break
            except Exception:
                pass
        if notes.waiting():
            # Queued and never spoken: the result is real, the user simply hung up first.
            logger.info("moss-live: call ended with %d result(s) still queued", notes.waiting())
        pending_delegations = book.pending()
        if pending_delegations:
            logger.info("moss-live: call ended with %d delegation(s) still running: %s",
                        len(pending_delegations), ",".join(pending_delegations))
        await moss.close()
        logger.info("moss-live: call ended")
