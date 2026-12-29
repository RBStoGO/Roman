"""Tests for saving the AI provider/model on verdicts and trades, and model stats on the dashboard."""
import datetime as dt
import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from roman import agents as A, config as C, journal as J, llm as LLM, run

NOW = dt.datetime(2026, 12, 16, 15, 0)
ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "docs" / "index.html"
START_MARK = "// ---------- AI results by model ----------"
END_MARK = "// ---------- end AI results by model ----------"


def uptrend(n=3000, drift=0.0008, seed=1, noise=0.006):
    r = random.Random(seed); p = 100; out = []
    for _ in range(n):
        p *= 1 + drift + r.gauss(0, noise); out.append((p, 1e6 * (1 + r.random())))
    return out


def fake_fetch(kind="up"):
    def f(sym, period):
        if sym == "^VIX":
            return [(15.0, 1e6)] * 300
        h = uptrend(seed=sum(map(ord, sym)))
        return h if period == "max" else h[-260:]
    return f


def test_verdict_source_tracks_provider_model_and_cache():
    st = run.new_state()

    def ask(st_, m, now, n=0):
        st_["brain"]["last_call"] = {"provider": "gemini", "model": "gemini-3.5-flash-lite"}
        return '{"action":"buy","confidence":0.8,"reason":"ok"}'

    out = LLM.verdict(st, ask, NOW, "AAA", {"symbol": "AAA"}, [2])
    assert out["action"] == "buy"
    assert LLM.verdict_source(st, "AAA") == {"provider": "gemini", "model": "gemini-3.5-flash-lite"}
    # A cached verdict keeps its own source even when another model is used later.
    st["brain"]["last_call"] = {"provider": "groq", "model": "openai/gpt-oss-120b"}
    assert LLM.verdict(st, lambda *a: None, NOW, "AAA", {}, [2]) is out
    assert LLM.verdict_source(st, "AAA") == {"provider": "gemini", "model": "gemini-3.5-flash-lite"}
    assert LLM.verdict_source(st, "BBB") == {"provider": None, "model": None}
    # A new day clears the cached verdict and its source.
    assert LLM.verdict(st, ask, NOW + dt.timedelta(days=1), "AAA", {}, [2])["action"] == "buy"
    assert LLM.verdict_source(st, "AAA") == {"provider": "gemini", "model": "gemini-3.5-flash-lite"}


def test_step_stores_provider_model_on_verdict_buy_position_and_sell(monkeypatch):
    monkeypatch.setattr(C, "LIVE_FLIP", False)
    model = "gemini-3.5-flash-lite"

    def ask(st_, m, now, n=0):
        st_["brain"]["last_call"] = {"provider": "gemini", "model": model}
        return '{"action":"buy","confidence":0.8,"reason":"trend"}'

    st = run.step(run.new_state(), fake_fetch("up"), NOW, random.Random(3), ask_fn=ask)
    assert st["ai_calls"]
    assert all(c["provider"] == "gemini" and c["model"] == model for c in st["ai_calls"])
    buys = [t for t in st["trades"] if t["side"] == "BUY"]
    ai_buys = [t for t in buys if t.get("provider") == "gemini"]
    assert buys and ai_buys and all(t["model"] == model for t in ai_buys)
    sym = ai_buys[0]["sym"]
    pos = st["positions"][sym]
    assert pos["provider"] == "gemini" and pos["model"] == model
    entry, qty = pos["entry"], pos["qty"]
    cost = qty * entry * (1 + C.FEE)
    pnl = A.trader_sell(st, sym, entry * 1.1, "2026-12-16T16:00", "take profit")
    sell = st["trades"][-1]
    assert sell["side"] == "SELL" and sell["provider"] == "gemini" and sell["model"] == model
    assert sell["ret"] == pytest.approx(round(pnl / cost, 4))


def test_rule_only_trades_store_empty_provider_and_model():
    st = run.new_state()
    A.trader_buy(st, "AAA", 100.0, 1000.0, "t", [], None)
    assert st["positions"]["AAA"]["provider"] is None and st["positions"]["AAA"]["model"] is None
    assert st["trades"][-1]["provider"] is None and st["trades"][-1]["model"] is None
    A.trader_sell(st, "AAA", 105.0, "t2", "take profit")
    sell = st["trades"][-1]
    assert sell["provider"] is None and sell["model"] is None and sell["ret"] > 0


def test_ai_summary_groups_accuracy_and_trade_returns_by_model():
    st = run.new_state()
    t0 = NOW
    J.record_ai(st, "AAA", 100.0, "buy", 0.8, "ok", t0, provider="gemini", model="m1")     # +10% -> right
    J.record_ai(st, "BBB", 100.0, "skip", 0.7, "no", t0, provider="gemini", model="m1")    # -10% -> right
    J.record_ai(st, "CCC", 100.0, "buy", 0.9, "ok", t0, provider="groq", model="g1")       # -5% -> wrong
    dup = J.record_ai(st, "AAA", 101.0, "skip", 0.8, "dup", t0 + dt.timedelta(hours=1),
                      provider="groq", model="g1")
    assert dup is st["ai_calls"][0] and dup["provider"] == "gemini" and dup["model"] == "m1"
    assert J.update(st, {"AAA": 110.0, "BBB": 90.0, "CCC": 95.0}, t0 + dt.timedelta(days=5)) == 3

    A.trader_buy(st, "AAA", 100.0, 1000.0, t0.isoformat(timespec="minutes"), ["ai_yes"], None,
                 provider="gemini", model="m1")
    A.trader_sell(st, "AAA", 110.0, (t0 + dt.timedelta(days=5)).isoformat(timespec="minutes"), "take profit")
    A.trader_buy(st, "CCC", 100.0, 1000.0, t0.isoformat(timespec="minutes"), ["ai_yes"], None,
                 provider="groq", model="g1")
    A.trader_sell(st, "CCC", 95.0, (t0 + dt.timedelta(days=5)).isoformat(timespec="minutes"), "stop loss")
    A.trader_buy(st, "DDD", 100.0, 500.0, t0.isoformat(timespec="minutes"), [])
    A.trader_sell(st, "DDD", 105.0, (t0 + dt.timedelta(days=5)).isoformat(timespec="minutes"), "take profit")

    s = J.ai_summary(st)
    assert s["total"] == 3 and s["correct"] == 2
    rows = {(g["provider"], g["model"]): g for g in s["by_model"]}
    gem = rows[("gemini", "m1")]
    assert gem["label"] == "gemini/m1" and gem["n"] == 2 and gem["correct"] == 2
    assert gem["accuracy"] == 1.0 and gem["avg_ret"] == pytest.approx(0.0)
    assert gem["trades"] == 1 and gem["wins"] == 1 and gem["win_rate"] == 1.0
    assert gem["pnl"] > 0 and gem["avg_trade_ret"] > 0
    groq = rows[("groq", "g1")]
    assert groq["n"] == 1 and groq["correct"] == 0 and groq["accuracy"] == 0.0
    assert groq["avg_ret"] == pytest.approx(-0.05)
    assert groq["trades"] == 1 and groq["wins"] == 0 and groq["win_rate"] == 0.0
    assert groq["pnl"] < 0 and groq["avg_trade_ret"] < 0
    none = rows[(None, None)]
    assert none["label"] == "unknown" and none["n"] == 0 and none["accuracy"] is None
    assert none["trades"] == 1 and none["win_rate"] == 1.0 and none["avg_trade_ret"] > 0


def test_ai_summary_handles_old_records_without_provider_or_model():
    st = run.new_state()
    st["ai_calls"] = [{"t": "2026-12-09T16:30", "sym": "AAPL", "done": True, "ok": True, "conf": 0.8, "ret": 0.03}]
    st["trades"] = [{"side": "SELL", "pnl": 5.0}, "junk"]
    s = J.ai_summary(st)
    assert s["total"] == 1 and s["by_model"][0]["label"] == "unknown"
    assert s["by_model"][0]["accuracy"] == 1.0 and s["by_model"][0]["trades"] == 1


def test_dashboard_renders_model_table_with_escaped_names_and_values(monkeypatch):
    html = HTML_PATH.read_text()
    assert 'id="jModels"' in html and 'modelTableHtml(a.by_model)' in html
    assert START_MARK in html and END_MARK in html
    node = shutil.which("node")
    if not node:
        return
    block = html.split(START_MARK, 1)[1].split(END_MARK, 1)[0]
    lines = []
    for name in ("esc", "money", "pct", "cls"):
        lines.append(re.search(r"^const " + name + r"=.*$", html, re.M).group(0))
    rows = [{"provider": "gemini", "model": "flash<", "n": 2, "accuracy": 0.5, "avg_ret": 0.01,
             "trades": 1, "win_rate": 1.0, "avg_trade_ret": 0.1, "pnl": 25.0}]
    script = ("\n".join(lines) + "\n" + block + "\n" +
              "console.log(JSON.stringify({one:modelTableHtml(" + json.dumps(rows) + "),empty:modelTableHtml([])}));")
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr[-500:]
    out = json.loads(proc.stdout)
    one = out["one"]
    assert "gemini / flash&lt;" in one and "flash<" not in one
    assert "50%" in one and "+1.00%" in one and "$25.00" in one and "+10.00%" in one
    assert "AI model" in one and "Verdicts" in one and "Avg trade return" in one
    assert "No AI verdicts or AI-backed trades yet" in out["empty"]
