"""The bundled testing dashboard: one static HTML file, served by the backend
itself at ``GET /dashboard`` (see ``app/api/routes_dashboard.py``).

The page is LLM-free by construction - every job and dry run it submits sets
``options.llm: "offline"`` - and talks to the existing ``/v1`` routes from the
same origin with the API key the user pastes into it.
"""

from __future__ import annotations

from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
INDEX_HTML = DASHBOARD_DIR / "index.html"
PAGE_TITLE = "QOPT testing dashboard"


def read_index_html() -> str:
    """The dashboard page, read fresh on every request (no build step, no cache)."""
    return INDEX_HTML.read_text(encoding="utf-8")


__all__ = ["DASHBOARD_DIR", "INDEX_HTML", "PAGE_TITLE", "read_index_html"]
