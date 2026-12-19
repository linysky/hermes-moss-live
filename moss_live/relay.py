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
from typing import Any

from . import agent_lane, config

logger = logging.getLogger(__name__)

MAX_BROWSER_FRAME_BYTES = 256 * 1024
MAX_UPLOAD_BYTES = 640 * 2  # 20 ms @ 16 kHz mono s16le = 640 B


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


def _commentary(moss: MossSession, delegation_id: str, content: str,
                status: str = "completed") -> dict:
    """Build a session.commentary.append action (official field names)."""
    return {"action": "session.commentary.append", "content": content[:2000],
            "delegation_id": delegation_id or None,
            "event_id": str(uuid.uuid4()), "status": status}


async def _handle_delegation(frame: dict, moss: MossSession, browser: Any,
                             session_key: str | None, tasks: set) -> None:
    """session.delegation.created -> Hermes /v1/runs -> commentary.append chain."""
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
    tasks.add(did)
    await browser.send_text(_dump({"type": "delegation", "count": len(tasks)}))

    loop = asyncio.get_running_loop()

    def on_in_progress(run_id: str, line: str):
        loop.call_soon_threadsafe(
            lambda: asyncio.create_task(_send_commentary(moss, did, line, "in_progress")))

    def on_needs_input(run_id: str):
        pass  # await_result already returns the fixed "ask the owner" line

    status, text = await asyncio.to_thread(
        agent_lane.run_delegation, objective, purpose, context, session_key,
        on_in_progress, on_needs_input)
    await _send_commentary(moss, did, text,
                           "completed" if status == "completed" else "failed")
    tasks.discard(did)
    await browser.send_text(_dump({"type": "delegation", "count": len(tasks)}))
    logger.info("moss-live: delegation %s -> %s (%d chars)", did, status, len(text))


async def _send_commentary(moss: MossSession, did: str, text: str, status: str) -> None:
    try:
        await moss.ws.send(_dump(_commentary(moss, did, text, status)))
    except Exception as exc:
        logger.warning("moss-live: commentary.append failed: %s", type(exc).__name__)


async def _moss_to_browser(browser: Any, moss: MossSession, done: asyncio.Event,
                           session_key: str | None, tasks: set) -> None:
    """MOSS events/binary -> browser frames; maintain playback-ack state machine."""
    while True:
        kind, frame = await moss.recv()
        if kind == "audio":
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
            t = asyncio.create_task(_handle_delegation(frame, moss, browser, session_key, tasks))
            tasks.add(t)  # type: ignore[arg-type]
            t.add_done_callback(tasks.discard)
        elif action == "session.delegation.cancelled":
            did = str((data.get("delegation") or {}).get("id") or "")
            logger.info("moss-live: delegation cancelled %s", did)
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


async def run_relay(browser: Any, session_key: str | None = None) -> None:
    """Own the whole call. The caller has already accepted the upgrade.

    Same shape as hermes-gemini-live: one browser socket owns one upstream
    session; there is no process-wide call lock (a hang-up releases everything
    before its socket closes, so a quick redial never hits "already running").
    """
    # Probe the delegation lane off the audio loop (network round trip).
    lane_status, lane_detail = await asyncio.to_thread(agent_lane.probe, session_key)
    if lane_status != agent_lane.STATUS_OK:
        logger.warning("moss-live: agent lane unavailable (%s: %s)", lane_status, lane_detail)
    moss = await _open_and_attach(browser)
    if moss is None:
        return
    done = asyncio.Event()
    tasks: set = set()
    up = asyncio.create_task(_browser_to_moss(browser, moss, done))
    down = asyncio.create_task(_moss_to_browser(browser, moss, done, session_key, tasks))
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
        await moss.close()
        logger.info("moss-live: call ended")
