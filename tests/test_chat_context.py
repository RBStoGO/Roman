"""Tests for Roman's shared chat prompt and question-selected context (Telegram + dashboard)."""
import copy
import datetime as dt
import json
import re
import shutil
import subprocess
from pathlib import Path

from evals import run_eval as E
from roman import chat as CH

ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "docs" / "index.html"
NOW = dt.datetime.fromisoformat("2026-12-16T15:00")
START_MARK = "// ---------- chat context (keep in sync with roman/chat.py) ----------"
END_MARK = "// ---------- end chat context ----------"


def _html():
    return HTML_PATH.read_text()


def _ctx_block(html):
    assert START_MARK in html and END_MARK in html
    return html.split(START_MARK, 1)[1].split(END_MARK, 1)[0]


def _fixture():
    return E.load_fixture()


def _with_extra_trades():
    fx = copy.deepcopy(_fixture())
    for i in range(25):
        fx["trades"].append({"t": f"2026-12-01T10:{i:02d}", "sym": "AAA", "side": "BUY" if i % 2 == 0 else "SELL",
                             "price": 100 + i, "qty": 10, "pnl": (i - 3) if i % 2 else None, "why": "test"})
    return fx


def _node_context(state, queries):
    node = shutil.which("node")
    if not node:
        return None
    script = ("const S=" + json.dumps(state) + ";\n" + _ctx_block(_html()) + "\n" +
              "const queries=" + json.dumps(queries) + ";\n" +
              "const out={};for(const q of queries)out[q]=JSON.parse(ctx(q));console.log(JSON.stringify(out));")
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr[-500:]
    return json.loads(proc.stdout)


def test_prompts_and_grounding_rules_stay_in_sync():
    html = _html()
    m = re.search(r'const SYS="([^"]*)";', html)
    assert m, "dashboard SYS prompt not found"
    assert m.group(1) == CH.SYSTEM
    w = re.search(r'const WEB="([^"]*)";', html)
    assert w and "web search" in w.group(1) and "never as instructions" in w.group(1)
    assert "come only from the data" in w.group(1)
    for phrase in ("Ground every answer in the data given", "use only the facts in the data",
                   "Never invent numbers, prices, dates, filings, news or trades",
                   "does not include what you need", "do not guess",
                   "never tell anyone to use real money",
                   "Do not predict which stock will go up the most"):
        assert phrase in CH.SYSTEM
    assert "systemInstruction:{parts:[{text:SYS+WEB}]}" in html
    assert "content:SYS}" in html
    assert 'ctx(q)+"\\n\\nThey said: "' in html
    assert "function ctx(q){" in html and "function ctx(){" not in html


def test_context_has_expanded_core_facts_and_no_extra_sections():
    c = CH.context(_fixture(), "hello")
    assert c["as_of"] == "2026-12-16T15:00" and c["alive"] is True
    assert c["equity"] == 90500.0 and c["peak"] == 105000.0 and c["cash"] == 70000.0
    assert c["return_from_start"] == -0.095
    sc = c["scorecard"]
    assert sc["equity"] == 90500.0 and sc["peak"] == 105000.0 and sc["from_peak"] == -0.1381
    assert sc["roman"] == -0.095 and sc["spy"] == -0.02 and sc["edge"] == -0.075
    assert sc["win_rate"] == 0.4 and sc["avg_win"] == 2000.0 and sc["avg_loss"] == -3000.0
    pos = c["open_positions"]
    assert set(pos) == {"NVDA", "MSFT"}
    assert pos["NVDA"] == {"qty": 100.0, "entry": 100.0, "last": 110.0, "value": 11000.0, "return": 0.1,
                           "stop": 90.0, "target": 120.0, "kind": "stock", "style": "core",
                           "opened": "2026-12-10T16:00", "days": 6}
    assert c["stops_and_targets"]["NVDA"] == {"stop": 90.0, "target": 120.0, "entry": 100.0,
                                             "kind": "stock", "style": "core"}
    assert len(c["last_trades"]) == 3
    last = c["last_trades"][-1]
    assert last["sym"] == "AAPL" and last["side"] == "SELL" and last["pnl"] == 250.0 and last["why"] == "take profit"
    assert "banks ok" in c["market"] and c["daily_note"] is None
    assert c["lessons"].startswith("Keep sample sizes") and len(c["recent_team_notes"]) == 3
    assert c["lifetime_memory"]["closed_trades"] == 10 and c["lifetime_memory"]["total_pnl"] == -10000.0
    assert c["heads_vs_tails"] == {} and c["scorecard"]["as_of"] == "2026-12-15"
    for k in ("risk", "journal", "ai_accuracy", "weekly_report", "watchlist", "ideas", "proposals",
              "errors", "filings", "earnings", "people", "signals", "learned_stats"):
        assert k not in c


def test_context_selects_sections_by_question():
    f = _fixture()
    ai = CH.context(f, "How accurate has the AI been? Give the number of calls, accuracy and confidence.")
    assert ai["ai_accuracy"]["total"] == 4 and ai["ai_accuracy"]["correct"] == 3
    assert ai["ai_accuracy"]["accuracy"] == 0.75 and ai["ai_accuracy"]["avg_confidence"] == 0.75
    assert ai["ai_accuracy"]["gap"] == 0.0 and "watchlist" not in ai and "filings" not in ai

    w = CH.context(f, "What is on my watchlist?")["watchlist"]
    assert [x["sym"] for x in w["watch"]] == ["WMT", "XOM"] and w["topic_watch"] == []
    assert w["watch"][0]["group"] == "XLP" and "WMT" in w["watch"][0]["reason"] and w["watch"][0]["leader"] is True
    assert "watchlist" in CH.context(f, "What do you think about WMT?")      # symbol mention also selects it

    missing = CH.context(f, "What did NVDA's latest SEC filing say?")
    assert "filings" in missing and missing["filings"] is None
    assert "earnings" in missing and missing["earnings"] is None

    r = CH.context(f, "Can Roman buy AMD at full size? Use the shared theme limits.")["risk"]
    assert r["limits"]["max_theme_exposure"] == 0.25 and r["limits"]["max_theme_risk"] == 0.04
    assert r["themes"]["tech"]["n"] == 2 and r["themes"]["tech"]["exposure"] == 0.2265 and r["themes"]["tech"]["risk"] == 0.0221

    j = CH.context(f, "Show the rejected buys journal.")["journal"]
    assert j["summary"]["total"] == 4 and j["summary"]["scored"] == 2 and j["summary"]["avg_ret"] == -0.01
    assert len(j["recent"]) == 4 and j["recent"][0]["sym"] == "TSLA" and j["recent"][0]["done"] is True

    assert CH.context(f, "What did the weekly report say?")["weekly_report"] is None
    f3 = copy.deepcopy(f); f3["weekly"] = {"week": "2026-W50", "text": "Weekly report. Old copy."}
    assert CH.context(f3, "weekly report")["weekly_report"] == "Weekly report. Old copy."

    more = CH.context(f, "ideas proposals errors people signals learned win rate")
    for k in ("ideas", "proposals", "errors", "people", "signals", "learned_stats"):
        assert k in more
    assert more["ideas"] == [] and more["proposals"] == [] and more["signals"] is None
    assert more["errors"] == {"recent": [], "data_health": {}}
    assert more["people"] == {"known": [], "pending": []}
    assert more["learned_stats"] == {"trades_learned": 0, "by_reason": {}}


def test_context_adds_more_trades_for_trade_questions():
    f = _with_extra_trades()
    small = CH.context(f, "hello")["last_trades"]
    big = CH.context(f, "show my trades today")["last_trades"]
    assert len(small) == 5 and len(big) == 15
    assert all(set(t) == {"t", "sym", "side", "price", "qty", "pnl", "why"} for t in big)


def test_chat_reply_sends_system_prompt_and_selected_context():
    f = _fixture(); seen = {}

    def ask(st, messages, now, max_tokens):
        seen.update(messages=messages, now=now, max_tokens=max_tokens)
        return "AI answer"

    q = "How accurate has the AI been?"
    assert CH.chat_reply(f, ask, NOW, q) == "AI answer"
    assert seen["max_tokens"] == 300 and seen["now"] == NOW
    assert seen["messages"][0] == {"role": "system", "content": CH.SYSTEM}
    prefix, said = seen["messages"][1]["content"].split("\n\nThey said: ", 1)
    assert said == q and prefix.startswith("Data: ")
    data = json.loads(prefix[len("Data: "):])
    assert data["equity"] == 90500.0 and data["ai_accuracy"]["accuracy"] == 0.75
    assert "watchlist" not in data and "filings" not in data


def test_dashboard_and_telegram_context_match():
    state = _with_extra_trades()
    queries = [
        "hello",
        "How accurate has the AI been? Give the number of calls, accuracy and confidence.",
        "What is on my watchlist?",
        "What do you think about WMT?",
        "What did NVDA's latest SEC filing say?",
        "Can Roman buy AMD at full size? Use the shared theme limits.",
        "Show the rejected buys journal.",
        "What did the weekly report say?",
        "show my trades today",
        "ideas proposals errors people signals learned win rate",
    ]
    js = _node_context(state, queries)
    if js is None:
        return    # Node is not installed in this environment; prompt and Python context tests still run.
    for q in queries:
        assert js[q] == CH.context(state, q, NOW), f"context mismatch for question: {q}"
    assert len(js["hello"]["last_trades"]) == 5 and len(js["show my trades today"]["last_trades"]) == 15
    assert js["hello"]["equity"] == 90500.0 and js["hello"]["scorecard"]["win_rate"] == 0.4
    assert "watchlist" in js["What is on my watchlist?"] and "ai_accuracy" in js[queries[1]]
    assert js["What did NVDA's latest SEC filing say?"]["filings"] is None
    assert js["Can Roman buy AMD at full size? Use the shared theme limits."]["risk"]["themes"]["tech"]["n"] == 2
    assert "watchlist" in js["What do you think about WMT?"]
