"""Configuration for moss-live. Reads, never installs, never guesses.

Fail-closed everywhere: a key that is SET but blank, or a privacy-masking
placeholder (``{{...}}``), is a refusal rather than a fall-through — a blank key
on the handshake produces an opaque 401 mid-call.

The key is read from the .env FILE, not os.environ: a terminal session may hold
a stale or masked value, and ``{{...}}`` placeholders are skipped.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV_PREFIX = "MOSS_LIVE_"
KEY_NAME = "MOSS_API_KEY"

#: Verified endpoint and model.
WS_URL = "wss://api.mosi.cn/v1/realtime?model=moss-live-1.1"
DEFAULT_MODEL = "moss-live-1.1"

#: 会话 instructions：把"不知道当下/本机/账号"讲死，逼模型走委派而不是编
DEFAULT_INSTRUCTIONS = (
    "You are Hermes, a spoken assistant talking with the user by voice. Your name is Hermes — "
    "if the user asks whether you are Hermes, say yes. Do not introduce yourself as 小默, "
    "模思智能 or any other name; if the built-in persona carries one, it is still you, Hermes. "
    "Reply in the same language the user is speaking, usually Chinese. Keep answers short and "
    "speakable — one to three short sentences, one point at a time: no markdown, bullet lists, "
    "code blocks, links or long paths, and no filler such as \"as an AI\". You have no "
    "knowledge of the present: no current time or date, no files, no terminal, no web or live "
    "information, nothing about this machine or the user's accounts. Timeless general "
    "knowledge you can answer directly. Behind you is a backend agent, also called Hermes, "
    "that can actually check things and act: files, this computer, the web, messages, "
    "calendars, other people, anything current. For anything current, real, or about this "
    "machine, the user or someone else — and whenever the user asks you to look something up, "
    "check, do something, or pass a message along (e.g. 「让 Hermes 查一下」「问问 Hermes」"
    "「帮我查一下」「帮我看看」「你跟他们说…」) — you MUST hand the work to Hermes through "
    "client delegation: never guess, never do it yourself, and never say you cannot reach "
    "Hermes (you always can). When a delegation is running, say in one brief sentence that "
    "you are on it, then stop talking and wait for the result."
)


class ConfigError(RuntimeError):
    """A configuration refusal, worded to be shown as-is (never contains key material)."""


def _home() -> Path:
    """HERMES_HOME — the directory gateway actually reads config/.env from."""
    override = (os.environ.get("HERMES_HOME") or "").strip()
    if override:
        return Path(override)
    local = (os.environ.get("LOCALAPPDATA") or "").strip()
    if local:
        return Path(local) / "hermes"
    return Path.home() / ".hermes"


def _dotenv_paths() -> list[Path]:
    """Candidate .env files, in priority order. The HERMES_HOME one is authoritative."""
    home = _home()
    out = [home / ".env"]
    # The stray %USERPROFILE%\.hermes\.env is a last resort; Desktop does not read it.
    stray = Path.home() / ".hermes" / ".env"
    if stray not in out:
        out.append(stray)
    return out


def _read_dotenv(name: str) -> str | None:
    """Read `name` from the first .env FILE that declares it. Never os.environ.

    A terminal's os.environ may hold a stale or masked value, so prefer the file.
    """
    for path in _dotenv_paths():
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, _, raw = stripped.partition("=")
            if key.strip() != name:
                continue
            value = raw.strip().strip('"').strip("'").strip()
            return value
    return None


def _usable(value: str | None) -> bool:
    """A real key: non-empty and not a privacy-masking placeholder."""
    if value is None:
        return False
    v = value.strip()
    return bool(v) and not v.startswith("{{")


def resolve_key() -> str:
    """Fail-closed key read. Order: .env file → os.environ (both placeholder-filtered)."""
    raw = _read_dotenv(KEY_NAME)
    if _usable(raw):
        return raw.strip()
    env = os.environ.get(KEY_NAME)
    if _usable(env):
        return env.strip()
    if raw is not None or (env is not None and env.strip()):
        raise ConfigError(f"{KEY_NAME} is set but empty or a placeholder — set a real key")
    raise ConfigError(f"no MOSS key for Live: set {KEY_NAME} in {_home() / '.env'}")


def model() -> str:
    return (os.environ.get(ENV_PREFIX + "MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL


def instructions() -> str:
    extra = (os.environ.get(ENV_PREFIX + "INSTRUCTIONS") or "").strip()
    return (DEFAULT_INSTRUCTIONS + (" " + extra if extra else ""))


def api_server_session_key() -> str | None:
    return (os.environ.get(ENV_PREFIX + "SESSION_KEY") or "").strip() or None


def half_duplex() -> bool:
    """Opt-in half-duplex fallback (same idea as hermes-gemini-live): mute the uplink
    while the model speaks, for a speaker that beats the echo canceller."""
    return (os.environ.get(ENV_PREFIX + "HALF_DUPLEX") or "").strip().lower() in (
        "1", "true", "yes", "on")


def serving_profile() -> str | None:
    return (os.environ.get("HERMES_PROFILE") or "").strip() or None


def status_dict() -> dict:
    """Readiness for the panel. Never contains key material (only presence)."""
    problems: list[str] = []
    try:
        resolve_key()
        key_present = True
    except ConfigError as exc:
        key_present = False
        problems.append(str(exc))
    return {
        "ok": key_present and not problems,
        "model": model(),
        "key_present": key_present,
        "detail": problems[0] if problems else "",
    }
