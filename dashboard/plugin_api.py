"""Backend half of moss-live, mounted by the Hermes web server.

Landed at ``/api/plugins/moss-live/`` by
``hermes_cli/web_server_dashboard.py::_mount_plugin_api_routes``, which imports THIS
FILE BY PATH (declared by ``dashboard/manifest.json`` -> ``"api": "plugin_api.py"``).
There is no parent package at that point, so the plugin root goes on ``sys.path`` and
the package is imported by absolute name — the same shim hermes-gemini-live uses.

Two invariants:
- **The key never leaves this process.** Read per call in config.resolve_key(), spent
  only inside relay's handshake header, never in a response body or a log line.
- **The WebSocket authorizes itself.** Starlette's HTTP middleware never runs for a WS
  upgrade, so it calls core's canonical upgrade gate rather than inventing a second one.
"""
from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from moss_live import agent_lane, config, relay  # noqa: E402

logger = logging.getLogger(__name__)
router = APIRouter()


def _upgrade_authorized(ws: WebSocket) -> bool:
    """Core's own gate, so this endpoint can never drift from dashboard auth.

    ``import_module`` is deliberate: ``from hermes_cli import web_server_chat`` resolves
    through the package attribute and would keep serving the real module even when a
    harness replaced it in sys.modules. A local Desktop's plugin-socket dial is settled
    before routing: main attaches the native-http grant as a header, PluginApiWebSocketGate
    redeems it once and stamps ``native_http_principal`` on the connection — that stamp IS
    the authentication. Every other break path fails CLOSED.
    """
    try:
        if getattr(ws.state, "native_http_principal", None) is not None:
            return True
    except Exception:
        pass
    try:
        gate = importlib.import_module("hermes_cli.web_server_chat")
    except ModuleNotFoundError:
        logger.warning("moss-live: this host has no hermes_cli.web_server_chat "
                       "auth gate; refusing the upgrade")
        return False
    except Exception as exc:
        logger.warning("moss-live: cannot load the dashboard auth gate (%s); "
                       "refusing the upgrade", type(exc).__name__)
        return False
    reason_of = getattr(gate, "_ws_auth_reason", None)
    authorize = getattr(gate, "_ws_auth_ok", None)
    if not callable(reason_of) and not callable(authorize):
        logger.warning("moss-live: the host no longer exposes _ws_auth_ok; "
                       "refusing the upgrade rather than guessing")
        return False
    try:
        if callable(reason_of):
            reason, _credential = reason_of(ws)
            if reason is not None:
                logger.warning("moss-live: upgrade refused by the dashboard "
                               "auth gate (%s)", reason)
            return reason is None
        return bool(authorize(ws))
    except Exception as exc:
        logger.warning("moss-live: auth gate raised %s; refusing", type(exc).__name__)
        return False


def _profile_of(ws: WebSocket) -> str:
    return (ws.query_params.get("profile") or "").strip()


@router.get("/status")
async def status(profile: str = "") -> dict:
    """Readiness for the panel. Key material is never reported, only presence."""
    payload = config.status_dict()
    serving = config.serving_profile()
    payload["lane"] = {
        "configured": bool(agent_lane.key(serving)),
        "url": agent_lane.base_url(serving),
        "profile": serving or "default",
    }
    logger.info("moss-live: /status profile=%s ok=%s model=%s lane=%s detail=%r",
                profile or "-", payload["ok"], payload["model"],
                payload["lane"]["configured"], payload["detail"])
    return payload


@router.websocket("/relay")
async def live_relay(ws: WebSocket) -> None:
    if not _upgrade_authorized(ws):
        logger.warning("moss-live: refused an unauthorized /relay upgrade")
        await ws.close(code=4401)
        return
    if _profile_of(ws):
        logger.debug("moss-live: relay serving profile %s", _profile_of(ws))
    await ws.accept()
    try:
        await relay.run_relay(ws, session_key=config.api_server_session_key())
    except WebSocketDisconnect:
        logger.debug("moss-live: browser went away mid-call")
    finally:
        try:
            await ws.close()
        except Exception:
            pass
