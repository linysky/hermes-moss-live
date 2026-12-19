"""MOSS-Live Hermes plugin — backend half.

Loaded by ``dashboard/plugin_api.py`` by absolute package name (that file puts the
plugin root on sys.path). Key material lives only in config.resolve_key(), spent
inside relay's handshake header, and never enters a response body or log line.
"""
from . import config  # noqa: F401  (exported for plugin_api)
