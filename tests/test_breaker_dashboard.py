"""Tests for the dashboard circuit breaker state, reason, resume time and recent outages. Offline."""
import datetime as dt
import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from roman import config as C, data as D, run

NOW = dt.datetime(2026, 12, 16, 15, 0)
GOOD = [(float(i + 1), 10.0) for i in range(30)]
ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "docs" / "index.html"
START_MARK = "// ---------- data circuit breaker ----------"
END_MARK = "// ---------- end data circuit breaker ----------"


def _boom(*a):
    raise RuntimeError("down")


def _stats(monkeypatch):
    monkeypatch.setattr(D, "STATS", {"yfinance": 0, "yahoo_direct": 0, "stooq": 0, "stockanalysis": 0, "quotes": 0, "failed": 0})


def test_breaker_status_shows_reason_resume_time_and_history_through_an_outage(monkeypatch):
    _stats(monkeypatch)
    monkeypatch.setattr(C, "DATA_BREAKER_FAILURES", 2)
    for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
        monkeypatch.setattr(D, name, _boom)
    st = run.new_state()
    with pytest.raises(RuntimeError):
        D.fetcher(st, NOW)("AAPL", "1y")
    with pytest.raises(RuntimeError):
        D.fetcher(st, NOW)("MSFT", "1y")
    assert D.breaker_open(st, NOW)

    s = D.breaker_status(st, NOW)
    assert s["open"] is True and s["state"] == "open"
    assert "2 price fetches failed in a row" in s["reason"] and "yfinance: down" in s["reason"]
    assert s["until"] == "2026-12-16 16:00 UTC"
    assert len(s["recent"]) == 1
    one = s["recent"][0]
    assert one["open"] is True and one["start"] == "2026-12-16 15:00 UTC"
    assert one["until"] == "2026-12-16 16:00 UTC" and one["why"] == s["reason"] and one["cleared"] == ""

    # A later failure in the same pause keeps one outage entry and extends its end when sources rest longer.
    with pytest.raises(RuntimeError):
        D.fetcher(st, NOW + dt.timedelta(minutes=1))("NVDA", "1y")
    s2 = D.breaker_status(st, NOW + dt.timedelta(minutes=1))
    assert len(s2["recent"]) == 1 and s2["recent"][0]["open"] is True
    assert s2["until"] == s2["recent"][0]["until"] == "2026-12-16 16:01 UTC"

    after = NOW + dt.timedelta(minutes=62)

    def good(sym, period):
        D._LOCAL.as_of = after
        return GOOD

    monkeypatch.setattr(D, "_yf", good)
    assert D.fetcher(st, after)("AAPL", "1y") == GOOD
    s3 = D.breaker_status(st, after)
    assert s3["open"] is False and s3["state"] == "closed" and s3["reason"] == "" and s3["until"] == ""
    assert len(s3["recent"]) == 1 and s3["recent"][0]["open"] is False
    assert s3["recent"][0]["until"] == "2026-12-16 16:01 UTC"
    assert s3["recent"][0]["cleared"] == "2026-12-16 16:02 UTC"


def test_recent_outages_keep_only_a_short_newest_first_list(monkeypatch):
    monkeypatch.setattr(C, "DATA_BREAKER_FAILURES", 2)
    st = run.new_state()
    g = st["data_guard"]
    total = C.DATA_BREAKER_HISTORY_KEPT + 2
    for i in range(total):
        t = NOW + dt.timedelta(hours=i)
        D._breaker_fail(g, t, "AAPL", f"outage {i}")
        D._breaker_fail(g, t, "AAPL", f"outage {i}")
        assert D.breaker_open(st, t)
        D._breaker_success(g, t + dt.timedelta(minutes=C.DATA_BREAKER_PAUSE_MINUTES + 1))
    assert len(D.breaker_history(st)) == C.DATA_BREAKER_HISTORY_KEPT
    s = D.breaker_status(st, NOW + dt.timedelta(days=1))
    assert not s["open"] and s["state"] == "closed" and len(s["recent"]) == C.DATA_BREAKER_HISTORY_KEPT
    want = [f"outage {i})" for i in range(total - 1, total - 1 - C.DATA_BREAKER_HISTORY_KEPT, -1)]
    assert all(w in r["why"] for r, w in zip(s["recent"], want))
    assert all(r["open"] is False and r["cleared"] for r in s["recent"])


def test_step_saves_breaker_status_and_recent_outages(monkeypatch):
    _stats(monkeypatch)
    monkeypatch.setattr(C, "LIVE_FLIP", False)
    monkeypatch.setattr(C, "DATA_BREAKER_FAILURES", 2)
    for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
        monkeypatch.setattr(D, name, _boom)
    st = run.new_state()
    st["weekly"] = {"week": run.J.week_key(NOW)}
    out = run.step(st, D.fetcher(st, NOW), NOW, random.Random(0))
    assert D.breaker_open(out, NOW)
    status = out["breaker_status"]
    assert status["open"] is True and status["state"] == "open"
    assert "price fetches failed in a row" in status["reason"]
    assert status["until"] == "2026-12-16 16:00 UTC"
    assert len(status["recent"]) == 1 and status["recent"][0]["open"] is True
    assert out["data_guard"]["breaker_history"]

    after = NOW + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES + 2)

    def good(sym, period):
        D._LOCAL.as_of = after
        return GOOD

    for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
        monkeypatch.setattr(D, name, good)
    out = run.step(out, D.fetcher(out, after), after, random.Random(1))
    assert not D.breaker_open(out, after)
    assert out["breaker_status"]["open"] is False and out["breaker_status"]["state"] == "closed"
    assert len(out["breaker_status"]["recent"]) == 1
    assert out["breaker_status"]["recent"][0]["open"] is False
    assert out["breaker_status"]["recent"][0]["cleared"] == "2026-12-16 16:02 UTC"


def test_dashboard_renders_breaker_state_reason_resume_time_and_recent_outages():
    html = HTML_PATH.read_text()
    assert 'id="breakerState"' in html and 'id="breakerHistory"' in html
    assert "Data circuit breaker" in html and "Recent outages" in html and "Resume time" in html
    assert START_MARK in html and END_MARK in html
    node = shutil.which("node")
    if not node:
        return
    block = html.split(START_MARK, 1)[1].split(END_MARK, 1)[0]
    had_esc = re.search(r"^const esc=.*$", html, re.M).group(0)
    open_row = {"open": True, "state": "open", "reason": "2 <failed> calls & down",
                "until": "2026-12-16 16:00 UTC",
                "recent": [{"start": "2026-12-16 15:00 UTC", "until": "2026-12-16 16:00 UTC",
                            "cleared": "", "why": "2 <failed> calls & down", "open": True},
                           {"start": "2026-12-10 10:00 UTC", "until": "2026-12-10 11:00 UTC",
                            "cleared": "2026-12-10 11:05 UTC", "why": "old outage", "open": False}]}
    closed = {"open": False, "state": "closed", "reason": "", "until": "", "recent": []}
    script = (had_esc + "\n" + block + "\n" +
              "const many={recent:Array.from({length:8},(_,i)=>({open:false,start:'s'+i,until:'u'+i,why:'w'+i}))};\n" +
              "console.log(JSON.stringify({open:breakerStateHtml(" + json.dumps(open_row) + "),"
              "rec:breakerRecentText(" + json.dumps(open_row) + "),closed:breakerStateHtml(" + json.dumps(closed) + "),"
              "none:breakerRecentText({recent:[]}),many:breakerRecentText(many)}));")
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr[-500:]
    out = json.loads(proc.stdout)
    assert "Open" in out["open"] and "Resume time" in out["open"]
    assert "2 &lt;failed&gt; calls &amp; down" in out["open"] and "<failed>" not in out["open"]
    assert "2026-12-16 16:00 UTC" in out["open"] and "New buys are paused" in out["open"]
    assert "OPEN" in out["rec"] and "resumes 2026-12-16 16:00 UTC" in out["rec"]
    assert "old outage" in out["rec"] and "cleared 2026-12-10 11:05 UTC" in out["rec"]
    assert "Closed" in out["closed"] and "Open" not in out["closed"]
    assert "No circuit breaker outages recorded yet" in out["none"]
    assert len(out["many"].split("\n")) == 5
