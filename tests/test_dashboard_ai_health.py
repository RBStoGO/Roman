"""Tests for the dashboard AI route health block: resting model pairs, reasons and end times."""
import datetime as dt
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "docs" / "index.html"
START_MARK = "// ---------- AI route health ----------"
END_MARK = "// ---------- end AI route health ----------"
NOW_MS = int(dt.datetime(2026, 12, 16, 15, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
NOW_SEC = NOW_MS // 1000

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _run_health(bs, now_ms=NOW_MS):
    html = HTML_PATH.read_text()
    assert START_MARK in html and END_MARK in html
    block = html.split(START_MARK, 1)[1].split(END_MARK, 1)[0]
    esc_line = re.search(r"^const esc=.*$", html, re.M).group(0)
    script = (esc_line + "\n" + block + "\n" +
              "const bs=" + json.dumps(bs) + ";\n" +
              f"console.log(JSON.stringify({{html:renderAiHealth(bs,{now_ms}),rows:aiRestList(bs,{now_ms})}}));")
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr[-500:]
    return json.loads(proc.stdout)


def _status(**kw):
    base = {"providers": ["gemini", "groq"], "used_today": {"gemini": 5}, "rests": {}}
    base.update(kw)
    return base


def test_active_rests_show_pair_reason_and_end_time():
    bs = _status(rests={
        "gemini/gemini-3.5-flash-lite": {
            "until": NOW_SEC + 17 * 60, "since": "2026-12-16T15:00",
            "why": "2 bad JSON replies in a row: reply is not valid JSON"},
        "groq/openai/gpt-oss-120b": {
            "until": NOW_SEC + 5 * 60, "since": "2026-12-16T15:00",
            "why": "2 bad JSON replies in a row: action must be buy or skip"},
        "mistral/mistral-small-latest": {
            "until": NOW_SEC - 60, "since": "2026-12-16T14:00", "why": "expired rest"},
    })
    out = _run_health(bs)
    rows, h = out["rows"], out["html"]
    assert [(r["provider"], r["model"]) for r in rows] == [
        ("groq", "openai/gpt-oss-120b"), ("gemini", "gemini-3.5-flash-lite")]
    assert "Roman's AI: gemini, groq (calls today: gemini 5)" in h
    assert "Resting now (2):" in h
    assert "<b>gemini</b> / gemini-3.5-flash-lite" in h
    assert "<b>groq</b> / openai/gpt-oss-120b" in h
    assert "2 bad JSON replies in a row: reply is not valid JSON" in h
    assert "ends 15:17 UTC (in 17 min)" in h
    assert "ends 15:05 UTC (in 5 min)" in h
    assert "expired rest" not in h and "mistral" not in h
    assert "No AI models resting now." not in h


def test_rest_reason_is_escaped_and_cross_midnight_end_shows_date():
    now_ms = int(dt.datetime(2026, 12, 16, 23, 50, tzinfo=dt.timezone.utc).timestamp() * 1000)
    bs = _status(rests={"groq/openai/gpt-oss-120b": {
        "until": now_ms // 1000 + 20 * 60, "why": "bad <script>alert(1)</script> & more"}})
    h = _run_health(bs, now_ms)["html"]
    assert "<script>" not in h
    assert "bad &lt;script&gt;alert(1)&lt;/script&gt; &amp; more" in h
    assert "ends 2026-12-17 00:10 UTC (in 20 min)" in h


def test_rest_for_unknown_reason_and_label_without_slash():
    bs = _status(rests={"custom": {"until": NOW_SEC + 90}})
    out = _run_health(bs)
    assert out["rows"] == [{"provider": "custom", "model": "", "why": "reason not recorded",
                            "until": NOW_SEC + 90}]
    assert "<b>custom</b>" in out["html"] and "reason not recorded" in out["html"]
    assert "ends 15:01 UTC (in 1 min)" in out["html"]


def test_no_rests_old_state_and_disconnected_state():
    h = _run_health(_status(rests={}))["html"]
    assert "No AI models resting now." in h and "Resting now" not in h
    old = {"providers": ["gemini"], "used_today": {"gemini": 2}}
    out = _run_health(old)
    assert out["rows"] == []
    assert "Resting now" not in out["html"] and "No AI models resting now." not in out["html"]
    down = {"providers": [], "used_today": {}, "rests": {}}
    h = _run_health(down)["html"]
    assert "Roman's AI: not connected yet (he runs on rules)" in h
    assert "Resting now" not in h and "No AI models resting now." not in h


def test_bad_rest_shapes_and_missing_status_do_not_break_the_block():
    h = _run_health(_status(rests=["bad"], used_today=[1, 2]))["html"]
    assert "Resting now" not in h and "No AI models resting now." not in h
    assert "calls today: none" in h
    h2 = _run_health(_status(rests={"gemini/m": {"until": 1e300, "why": "huge"}}))["html"]
    assert "NaN" not in h2 and "huge" not in h2 and "No AI models resting now." in h2
    h3 = _run_health(None)["html"]
    assert "Roman's AI: not connected yet (he runs on rules)" in h3


def test_dashboard_wires_route_health_into_brain_status_area():
    html = HTML_PATH.read_text()
    assert '$("brain").innerHTML=renderAiHealth(S.brain_status)' in html
    assert '<div class="mut" id="brain"></div>' in html
