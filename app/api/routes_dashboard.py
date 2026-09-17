"""The bundled testing dashboard (non-``/v1``, unauthenticated).

* ``GET /dashboard`` -> ``app/dashboard/index.html`` as ``text/html``.  No auth:
  the page asks the user for their tenant API key and keeps it in the
  browser's ``localStorage``; every ``/v1`` call the page makes carries that
  key, so the existing auth, rate limit and quota rules apply unchanged.
* ``GET /`` -> redirect to ``/dashboard``.

Same origin, so no CORS is needed and none is added.  Both routes are kept out
of the generated OpenAPI document: they are not part of the ``/v1`` contract.
"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, RedirectResponse

from app.dashboard import read_index_html

router = APIRouter(tags=["dashboard"], include_in_schema=False)


@router.api_route(
    "/dashboard",
    methods=["GET", "HEAD"],
    response_class=HTMLResponse,
    summary="Testing dashboard (static page)",
)
def dashboard_page() -> HTMLResponse:
    return HTMLResponse(
        content=read_index_html(),
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


@router.api_route(
    "/",
    methods=["GET", "HEAD"],
    include_in_schema=False,
    summary="Redirect to the dashboard",
)
def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/dashboard", status_code=307)


__all__ = ["router"]
