"""The bundled testing dashboard: one static HTML file, served by the backend
itself at ``GET /dashboard`` (see ``app/api/routes_dashboard.py``).

A language-model switch in its header decides ``options.llm`` on every job and
dry run it submits: off sends ``"offline"`` (no model call anywhere); on sends
``"auto"``, previews through the assisted check (``options.assist`` via
``POST /v1/formulations``) and solves only a confirmed check of exactly the
problem shown.  It talks to the existing ``/v1`` routes from the same origin
with the API key the user pastes into it.
"""

from __future__ import annotations

from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
INDEX_HTML = DASHBOARD_DIR / "index.html"
PAGE_TITLE = "QOPT Console"


def read_index_html() -> str:
    """The dashboard page, read fresh on every request (no build step, no cache)."""
    return INDEX_HTML.read_text(encoding="utf-8")


__all__ = ["DASHBOARD_DIR", "INDEX_HTML", "PAGE_TITLE", "read_index_html"]
