"""The dashboard survives the dev tunnel's 504s (the page's own JS, under node).

The tunnel in front of the server answers 502/503/504, or drops the
connection, without the server ever seeing the request.  ``api()`` must retry
reads and the offset-addressed chunk PUT, must NEVER replay a POST (a second
``POST /v1/jobs`` is a second job), and must still surface a real server error
at once.
"""

from __future__ import annotations

import json
import re

import pytest

from app.dashboard import INDEX_HTML
from tests.test_dashboard import NODE, _extract_js, _run_js

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed; JS behaviour not executed")


def _harness(responses: list, method: str, opts: str = "{}") -> dict:
    html = INDEX_HTML.read_text(encoding="utf-8")
    consts = "\n".join(
        re.search(r"^const %s = [^\n]*$" % name, html, re.M).group(0)
        for name in ("GATEWAY_STATUSES", "RETRY_METHODS", "RETRY_DELAYS_MS")
    )
    api_error = re.search(r"^class ApiError extends Error \{.*?^\}", html, re.M | re.S).group(0)
    script = f"""
{api_error}
{consts}
RETRY_DELAYS_MS.fill(1);
{_extract_js(["isGatewayError", "sleep"])}
async {_extract_js(["api"])}
async {_extract_js(["apiOnce"])}
const S = {{key: 'k'}};
const shown = [];
function showError(e, where) {{ shown.push([e.status, where]); }}
const queue = {json.dumps(responses)};
let calls = 0;
global.fetch = async () => {{
  calls++;
  const r = queue.length > 1 ? queue.shift() : queue[0];
  if (r === 'drop') throw new TypeError('Failed to fetch');
  return {{ok: r.status < 400, status: r.status,
    headers: {{get: (h) => h.toLowerCase() === 'content-type' ? (r.html ? 'text/html' : 'application/json') : null}},
    json: async () => r.body, text: async () => '<html>Gateway Timeout</html>'}};
}};
(async () => {{
  let out;
  try {{ out = {{ok: await api({json.dumps(method)}, '/v1/x', {"undefined" if method != "POST" else "{a: 1}"}, {opts})}}; }}
  catch (e) {{ out = {{error: e.status}}; }}
  console.log(JSON.stringify({{...out, calls, shown}}));
}})();
"""
    return _run_js(script)


GW504 = {"status": 504, "html": True}
OK = {"status": 200, "body": {"fine": True}}


def test_get_rides_out_a_dropped_request_and_a_504():
    out = _harness(["drop", GW504, OK], "GET")
    assert out == {"ok": {"fine": True}, "calls": 3, "shown": []}


def test_chunk_put_is_retried():
    assert _harness([GW504, OK], "PUT")["calls"] == 2


def test_post_is_never_replayed():
    out = _harness([GW504, OK], "POST")
    assert out["error"] == 504 and out["calls"] == 1
    assert out["shown"] == [[504, "POST /v1/x"]]


def test_retries_are_bounded_and_then_shown_once():
    out = _harness([GW504], "GET")
    assert out["error"] == 504 and out["calls"] == 5  # 1 + 4 retries
    assert out["shown"] == [[504, "GET /v1/x"]]


def test_a_real_server_error_is_not_retried():
    out = _harness([{"status": 500, "body": {"detail": "boom"}}, OK], "GET")
    assert out["error"] == 500 and out["calls"] == 1


def test_quiet_calls_stay_quiet():
    out = _harness([GW504], "GET", "{quiet: true}")
    assert out["error"] == 504 and out["shown"] == []


def test_job_polling_does_not_stop_on_a_gateway_error():
    html = INDEX_HTML.read_text(encoding="utf-8")
    poll = _extract_js(["pollJob"])
    assert "isGatewayError(e) && ++failures <= POLL_GATEWAY_MAX_FAILURES" in poll
    assert re.search(r"const POLL_GATEWAY_MAX_FAILURES = \d+;", html)
