"""Tests for Phase 3: pure-Python BM25 search and schema-checked read-only lookup helpers."""
import copy
import datetime as dt
import json

import pytest

from roman import chat as CH, lookup as LK, run, search as SR

NOW = dt.datetime(2026, 12, 16, 15, 0)


def _state():
    st = run.new_state()
    st["cash"] = 90000.0
    st["trades"] = [
        {"t": "2026-12-01T10:00", "sym": "AAPL", "side": "BUY", "price": 100.0, "qty": 10, "why": "breakout"},
        {"t": "2026-12-05T10:00", "sym": "NVDA", "side": "SELL", "price": 120.0, "qty": 5, "pnl": 100.0, "why": "take profit momentum"},
        {"t": "2026-12-06T10:00", "sym": "MSFT", "side": "SELL", "price": 90.0, "qty": 5, "pnl": -50.0, "why": "stop loss"},
    ]
    st["journal"] = [
        {"t": "2026-12-07T11:00", "sym": "TSLA", "px": 250.0, "why": "AI veto (90%): pump risk", "kind": "ai", "done": True, "ret": 0.03},
        {"t": "2026-12-08T11:00", "sym": "AMD", "px": 150.0, "why": "theme cap blocked", "kind": "risk", "done": False, "ret": None},
    ]
    st["log"] = [
        "2026-12-01T10:00 Bought AAPL",
        "2026-12-09T12:00 data source timeout recovered",
    ]
    st["lessons"] = "- Keep sample sizes large.\n- Cut losses when thesis breaks."
    st["weekly"] = {"week": "2026-W50", "t": "2026-12-14T14:00",
                    "text": "Weekly report. Benchmark gap narrowed after energy theme worked."}
    st["equity_daily"] = [["2026-12-08", 90000.0], ["2026-12-15", 90500.0]]
    st["lifetime"].update({"closed": 2, "wins": 1, "pnl": -50.0, "win_sum": 100.0, "loss_sum": -150.0})
    return st


def test_search_finds_all_five_sources_and_never_changes_state():
    st = _state()
    before = copy.deepcopy(st)
    cases = [
        ("NVDA momentum", "trade"),
        ("TSLA pump risk", "journal"),
        ("timeout recovered", "log"),
        ("sample sizes", "lesson"),
        ("benchmark gap", "weekly"),
    ]
    for query, kind in cases:
        hits = SR.search(st, query, limit=5)
        assert hits, query
        assert hits[0]["kind"] == kind, (query, hits)
        assert set(hits[0]) == {"kind", "sym", "t", "text", "score"}
        assert hits[0]["score"] > 0 and 0 < len(hits[0]["text"]) <= SR.MAX_TEXT
    assert st == before
    assert SR.search(st, "trades NVDA")[0]["kind"] == "trade"
    assert SR.search(st, "rejected buys")[0]["kind"] == "journal"
    assert SR.search(st, "logs timeout")[0]["kind"] == "log"
    assert SR.search(st, "lessons sample")[0]["kind"] == "lesson"
    assert SR.search(st, "weekly reports benchmark")[0]["kind"] == "weekly"
    assert all(h["kind"] == "journal" for h in SR.search(st, "theme cap", kinds=["journal"]))
    assert all(h["kind"] in ("trade", "log") for h in SR.search(st, "price", kinds=["trade", "log"]))
    assert len(SR.search(st, "trade", limit=1)) == 1
    assert SR.search(st, "", limit=5) == []
    assert SR.search(st, "NVDA", limit="2") == []
    assert SR.search(st, "NVDA", kinds=["not-a-kind"]) == []
    assert SR.search(st, "NVDA", kinds="trade") == []
    assert SR.search("not a state", "NVDA") == []
    # Broken old-save entries are skipped, not crashed on.
    bad = {"trades": [None, "x", 5], "journal": "no", "log": [None, {}], "lessons": 7, "weekly": ["x"]}
    assert SR.search(bad, "anything") == []


def test_bm25_prefers_a_rare_term_over_a_common_term():
    st = run.new_state()
    st["log"] = [f"common update {i}" for i in range(6)] + ["rare plutonium signal"]
    hits = SR.search(st, "common plutonium", limit=5)
    assert "rare plutonium signal" in hits[0]["text"]
    assert hits[0]["score"] > hits[-1]["score"]


def test_read_only_lookups_return_bounded_data_and_copy_values():
    st = _state()
    before = copy.deepcopy(st)
    r = LK.search_records(st, "TSLA pump risk")
    assert r["ok"] is True and r["result"][0]["kind"] == "journal"
    tr = LK.get_trades(st, symbol="nvda")
    assert tr["ok"] is True and len(tr["result"]) == 1
    assert tr["result"][0]["side"] == "SELL" and tr["result"][0]["pnl"] == 100.0
    assert [x["sym"] for x in LK.get_trades(st, limit=2)["result"]] == ["MSFT", "NVDA"]
    js = LK.get_journal(st, kind="risk")
    assert js["ok"] is True and [x["sym"] for x in js["result"]] == ["AMD"]
    assert LK.get_journal(st, symbol="TSLA")["result"][0]["done"] is True
    assert LK.get_logs(st, limit=1)["result"] == ["2026-12-09T12:00 data source timeout recovered"]
    wk = LK.get_weekly(st)
    assert wk["ok"] is True and wk["result"]["week"] == "2026-W50" and "Benchmark gap" in wk["result"]["text"]
    sc = LK.get_scorecard(st)
    assert sc["ok"] is True and sc["result"]["equity"] == 90000.0 and sc["result"]["days"] == 2
    assert "cash" not in sc["result"]
    assert LK.get_weekly(run.new_state()) == {"ok": True, "result": None}
    # Changing a returned copy cannot change state.
    tr["result"][0]["why"] = "changed"
    wk["result"]["text"] = "changed"
    assert st == before


def test_lookup_schema_checks_reject_bad_arguments_and_results_are_closed():
    st = _state()
    before = copy.deepcopy(st)
    bad_calls = [
        lambda: LK.search_records(st, ""),
        lambda: LK.search_records(st, "x" * 201),
        lambda: LK.search_records(st, "TSLA", kinds=["nope"]),
        lambda: LK.search_records(st, "TSLA", limit=0),
        lambda: LK.search_records(st, "TSLA", limit=21),
        lambda: LK.search_records(st, "TSLA", limit=True),
        lambda: LK.get_trades(st, side="HOLD"),
        lambda: LK.get_trades(st, symbol="BAD SYMBOL!"),
        lambda: LK.get_journal(st, kind="weird"),
        lambda: LK.get_logs(st, limit="2"),
    ]
    for call in bad_calls:
        r = call()
        assert r["ok"] is False and isinstance(r["error"], str) and r["error"]
    assert LK.call_tool(st, "search_records", {"query": "TSLA", "extra": 1})["ok"] is False
    assert LK.call_tool(st, "search_records", ["TSLA"])["ok"] is False
    assert LK.call_tool(st, "search_records")["ok"] is False
    assert LK.call_tool("not a state", "get_logs", {})["ok"] is False
    with pytest.raises(LK.SchemaError):
        LK.check_schema(True, {"type": "integer"})
    with pytest.raises(LK.SchemaError):
        LK.check_schema("x", {"type": "string", "maxLength": 1, "pattern": r"[A-Z]+"})
    assert st == before


def test_trade_and_control_paths_are_closed():
    st = _state()
    st["paused"] = False
    before = copy.deepcopy(st)
    assert set(LK.TOOLS) == {"search_records", "get_trades", "get_journal", "get_logs", "get_weekly", "get_scorecard"}
    for name in ("buy", "sell", "trade", "close_all", "close all", "pause", "resume", "report", "menu",
                 "status", "set_cash", "update_state", "execute"):
        r = LK.call_tool(st, name, {"query": "NVDA"})
        assert r["ok"] is False
    assert LK.search_records(st, "pause buying")["ok"] is True
    assert st["paused"] is False and st["positions"] == {}
    assert st == before


def test_chat_reply_adds_relevant_records_without_changing_shared_context():
    st = _state()
    seen = {}

    def ask(st_, messages, now, n=0):
        seen["messages"] = messages
        return "AI answer"

    q = "Tell me about the TSLA rejected buy and pump risk"
    assert CH.chat_reply(st, ask, NOW, q) == "AI answer"
    assert "relevant_records" not in CH.context(st, q, NOW)
    prefix, said = seen["messages"][1]["content"].split("\n\nThey said: ", 1)
    assert said == q and prefix.startswith("Data: ")
    data = json.loads(prefix[len("Data: "):])
    assert data["equity"] == 90000.0
    assert any(r["kind"] == "journal" and "TSLA" in r["text"] for r in data["relevant_records"])
    assert len(data["relevant_records"]) <= 3
