"""Tests for per-channel alert delivery tracking, last important alerts, and the no-channel warning. Offline."""
import datetime as dt
import json
import re
import shutil
import subprocess
from pathlib import Path

import requests

from roman import config as C, data as D, run

NOW = dt.datetime(2026, 12, 16, 15, 0)
ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "docs" / "index.html"
START_MARK = "// ---------- alert delivery log ----------"
END_MARK = "// ---------- end alert delivery log ----------"


def no_channels(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setattr(C, "NTFY_TOPIC", "")
    monkeypatch.setattr(C, "NOTIFY", "quiet")


def open_breaker_state():
    st = run.new_state()
    st["data_guard"]["breaker"] = {"fails": 6, "since": NOW.isoformat(timespec="minutes"),
                                  "last": NOW.isoformat(timespec="minutes"),
                                  "why": "6 price fetches failed in a row",
                                  "until": (NOW + dt.timedelta(minutes=60)).isoformat(timespec="minutes")}
    return st


def test_no_channel_warns_and_does_not_mark_breaker_alert_as_sent(monkeypatch, capsys):
    no_channels(monkeypatch)
    st = open_breaker_state()
    run._alert_breaker(st, NOW)
    out = capsys.readouterr().out
    assert "no alert channel is configured" in out and "Alert not sent" in out
    assert st["data_guard"]["breaker_alert"] == {}              # stays unsent, so the next heartbeat retries
    assert st["alert_channels"] == {"telegram": False, "ntfy": False}
    assert len(st["alerts"]) == 1
    rec = st["alerts"][-1]
    assert rec["t"] == "2026-12-16T15:00" and rec["important"] is True
    assert rec["sent"] is False and rec["status"] == "no_channel"
    assert rec["channels"] == {"telegram": "not configured", "ntfy": "not configured"}
    assert rec["delivered"] == {"telegram": False, "ntfy": False}
    assert "Trading paused by the data circuit breaker" in rec["msg"]

    assert run.notify("A direct alert", important=True) is False
    assert run.LAST_ALERT["status"] == "no_channel" and run.LAST_ALERT["sent"] is False
    assert "no alert channel is configured" in capsys.readouterr().out


def test_breaker_alert_retries_without_channel_then_is_marked_sent(monkeypatch):
    no_channels(monkeypatch)
    st = open_breaker_state()
    run._alert_breaker(st, NOW)
    assert st["data_guard"]["breaker_alert"] == {}
    assert st["alerts"][-1]["status"] == "no_channel"

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "T")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    monkeypatch.setattr(run.TG, "send", lambda tok, cid, text: True)
    t2 = NOW + dt.timedelta(minutes=5)
    run._alert_breaker(st, t2)
    assert st["data_guard"]["breaker_alert"]["open"] is True
    assert len(st["alerts"]) == 2
    rec = st["alerts"][-1]
    assert rec["sent"] is True and rec["status"] == "sent"
    assert rec["channels"] == {"telegram": "sent", "ntfy": "not configured"}
    assert rec["delivered"] == {"telegram": True, "ntfy": False}
    assert st["alert_channels"] == {"telegram": True, "ntfy": False}


def test_notify_tracks_each_channel_and_keeps_only_recent_alerts(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "T")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    monkeypatch.setattr(C, "NTFY_TOPIC", "roman-test-topic")
    monkeypatch.setattr(C, "NOTIFY", "quiet")
    st = run.new_state()

    monkeypatch.setattr(run.TG, "send", lambda tok, cid, text: False)
    monkeypatch.setattr(requests, "post", lambda *a, **k: type("R", (), {"status_code": 200})())
    assert run.notify("Alert A", important=True, state=st, now=NOW) is True
    rec = st["alerts"][-1]
    assert rec["msg"] == "Alert A" and rec["important"] is True
    assert rec["t"] == "2026-12-16T15:00" and rec["sent"] is True and rec["status"] == "sent"
    assert rec["channels"] == {"telegram": "failed", "ntfy": "sent"}
    assert rec["delivered"] == {"telegram": False, "ntfy": True}
    assert st["alert_channels"] == {"telegram": True, "ntfy": True}

    monkeypatch.setattr(requests, "post", lambda *a, **k: type("R", (), {"status_code": 500})())
    assert run.notify("Alert B", important=True, state=st, now=NOW) is False
    rec = st["alerts"][-1]
    assert rec["sent"] is False and rec["status"] == "failed"
    assert rec["channels"] == {"telegram": "failed", "ntfy": "failed"}
    assert rec["delivered"] == {"telegram": False, "ntfy": False}

    monkeypatch.setattr(C, "NTFY_TOPIC", "")
    monkeypatch.setattr(run.TG, "send", lambda tok, cid, text: True)
    assert run.notify("Alert C", important=True, state=st, now=NOW) is True
    rec = st["alerts"][-1]
    assert rec["channels"] == {"telegram": "sent", "ntfy": "not configured"}
    assert rec["delivered"] == {"telegram": True, "ntfy": False}

    n = len(st["alerts"])
    assert run.notify("Bought AAPL", state=st, now=NOW) is None      # quiet mode skips normal messages
    assert len(st["alerts"]) == n

    for i in range(run.ALERT_LOG_KEPT + 4):
        run.notify(f"Alert {i}", important=True, state=st, now=NOW)
    assert len(st["alerts"]) == run.ALERT_LOG_KEPT
    assert st["alerts"][-1]["msg"] == f"Alert {run.ALERT_LOG_KEPT + 3}"


def test_alert_ai_without_channel_is_not_marked_sent(monkeypatch):
    no_channels(monkeypatch)
    for p, var in run.LLM.ENV.items():
        monkeypatch.delenv(var, raising=False)
        monkeypatch.delenv(p.upper() + "_MODEL", raising=False)
    monkeypatch.setenv(run.LLM.ENV["groq"], "G1")
    st = run.new_state()
    b = run.LLM._brain(st, NOW)
    kid = "groq" + __import__("hashlib").sha1(b"G1").hexdigest()[:6]
    b["cool"][kid] = run.LLM._ts(NOW + dt.timedelta(minutes=10))
    run._alert_ai(st, NOW)
    assert st["ai_alert"] == {}
    assert st["alerts"][-1]["status"] == "no_channel" and st["alerts"][-1]["sent"] is False


def test_dashboard_renders_last_important_alerts_and_channel_warning():
    html = HTML_PATH.read_text()
    assert 'id="alertLog"' in html and 'id="alertWarn"' in html
    assert "Last important alerts" in html and "no alert channel is configured" in html
    assert START_MARK in html and END_MARK in html
    node = shutil.which("node")
    if not node:
        return
    block = html.split(START_MARK, 1)[1].split(END_MARK, 1)[0]
    alerts = [{"t": "2026-12-16T15:00", "msg": "Trading paused <check>", "important": True, "sent": True,
               "status": "sent", "channels": {"telegram": "failed", "ntfy": "sent"}},
              {"t": "2026-12-16T15:05", "msg": "Roman's AI brain is unavailable", "important": True, "sent": False,
               "status": "no_channel", "channels": {"telegram": "not configured", "ntfy": "not configured"}},
              {"t": "2026-12-16T15:06", "msg": "Bought AAPL", "important": False, "sent": True,
               "status": "sent", "channels": {"telegram": "sent", "ntfy": "sent"}}]
    script = (block + "\n" +
              "console.log(JSON.stringify({log:alertLogText(" + json.dumps(alerts) + "),"
              "none:alertLogText([]),"
              "warn:alertWarningText({telegram:false,ntfy:false}," + json.dumps(alerts) + "),"
              "ok:alertWarningText({telegram:true,ntfy:false},[]),"
              "infer:alertWarningText(null," + json.dumps(alerts) + ")}));")
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr[-500:]
    out = json.loads(proc.stdout)
    assert "NOT SENT - no channel configured" in out["log"]
    assert "Trading paused <check>" in out["log"] and "Roman's AI brain is unavailable" in out["log"]
    assert "Bought AAPL" not in out["log"]                       # only important alerts are shown
    assert "delivered" in out["log"] and "Telegram: failed" in out["log"] and "ntfy: sent" in out["log"]
    assert out["log"].split("\n")[0].startswith("2026-12-16 15:05")   # newest first
    assert "No important alerts recorded yet" in out["none"]
    assert "no alert channel is configured" in out["warn"] and "no alert channel is configured" in out["infer"]
    assert out["ok"] == ""
