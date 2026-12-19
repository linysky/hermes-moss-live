"""moss-live — MOSS-Live 1.1 full-duplex voice relay for Hermes Desktop.

Hermes loads this file with ``submodule_search_locations`` (plugins_loader.py), but a
test runner or linter may exec it as a loose module with no parent package, where
``from .x import y`` dies. The absolute import below resolves in both worlds because
the shim puts this directory on sys.path — the same shim dashboard/plugin_api.py needs.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from moss_live import config  # noqa: E402

logger = logging.getLogger(__name__)


def register(ctx) -> None:
    """Fail fast on a misread key rather than at the first user click.

    Nothing is registered on the agent: the voice lane lives in the plugin's own
    dashboard routes, so an absent key must be loud here, not silent in the panel.
    """
    try:
        config.resolve_key()
    except config.ConfigError as exc:
        logger.warning("moss-live: %s", exc)
        return
    logger.info("moss-live: ready (model=%s)", config.model())
