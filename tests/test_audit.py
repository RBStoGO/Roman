"""Tests for the heartbeat account check and old save files. No network."""
import copy
import datetime as dt
import json
from pathlib import Path

from roman import agents as A, audit as AUD, config as C, controls as CTL, run

NOW = dt.datetime(2026, 12, 16, 15, 0)
SAVES = Path(__file__).resolve().parent / "fixtures" / "old_saves"


def _traded_state():
    st = run.new_state()
    st["cash"] = 10000.0
    st["start"] = 10000.0
    st["peak"] = 10000.0
    plan = {"sl": 9.0, "tp": 12.0, "kind": "stock", "style": "standard"}
    A.trader_buy(st, "AAA", 10.0, 1000.0, "2026-12-10T10:00", ["flow_in"], plan)
    A.trader_buy(st, "BBB", 20.0, 500.0, "2026-12-11T10:00", [])
    pnl = A.trader_sell(st, "AAA", 12.0, "2026-12-12T10:00", "take profit")
    run.record_close(st, "AAA", pnl, "2026-12-12T10:00", {"kind": "stock", "style": "standard"}, "take profit")
    return st


def test_check_passes_for_clean_trading_and_manual_close():
    st = run.new_state()
    assert AUD.check(st) == []
    st = _traded_state()
    before = copy.deepcopy(st)
    assert AUD.check(st) == []
    assert st == before                                    # read-only
    reply = CTL.close_all(st, NOW)
    assert "Closed 1 position" in reply
    assert AUD.check(st) == []
    assert st["lifetime"]["closed"] == 2 and st["positions"] == {}


def test_check_handles_trimmed_trade_history():
    st = run.new_state()
    st["cash"] = 1e9
    st["start"] = 1e9
    for i in range(160):
        A.trader_buy(st, "AAA", 10.0, 100.0, f"t{i}b", [])
        pnl = A.trader_sell(st, "AAA", 11.0, f"t{i}s", "take profit")
        run.record_close(st, "AAA", pnl, f"t{i}s")
        st["trades"] = st["trades"][-C.TRADES_KEPT:]
    assert len(st["trades"]) == C.TRADES_KEPT
    assert st["lifetime"]["closed"] == 160
    assert AUD.check(st) == []


def test_old_save_files_load_and_pass_check(tmp_path, monkeypatch):
    for name in ("v1_first_save.json", "old_buy_without_levels.json", "old_closed_without_sums.json"):
        target = tmp_path / name
        target.write_text((SAVES / name).read_text())
        monkeypatch.setattr(run, "STATE", str(target))
        st = run.load()
        assert AUD.check(st) == [], name
        assert st["audit"] == {} and st["journal"] == [] and st["ai_calls"] == []
        if name == "v1_first_save.json":
            assert st["lifetime"]["win_sum"] == 0.0 and st["lifetime"]["loss_sum"] == 0.0
            assert st["brain"]["features"] == {}
        elif name == "old_buy_without_levels.json":
            assert st["positions"]["AAA"]["qty"] == 10.0 and "sl" not in st["positions"]["AAA"]
            assert st["lifetime"]["win_sum"] == 0.0
        else:
            assert st["lifetime"]["closed"] == 1 and st["lifetime"]["win_sum"] == 19.78
            assert st["lifetime"]["loss_sum"] == 0.0 and st["positions"] == {}


def test_old_save_with_bad_cash_is_reported(tmp_path, monkeypatch):
    data = json.loads((SAVES / "old_closed_without_sums.json").read_text())
    data["cash"] += 25.0
    target = tmp_path / "state.json"
    target.write_text(json.dumps(data))
    monkeypatch.setattr(run, "STATE", str(target))
    problems = AUD.check(run.load())
    assert problems and any("cash" in p for p in problems), problems


def test_check_reports_each_kind_of_mismatch():
    base = _traded_state()
    assert AUD.check(base) == []

    def set_closed(s):
        s["lifetime"]["closed"] = 2

    cases = [
        ("cash", lambda s: s.__setitem__("cash", s["cash"] - 50), "cash"),
        ("position qty", lambda s: s["positions"]["BBB"].__setitem__("qty", s["positions"]["BBB"]["qty"] + 1), "qty"),
        ("ghost position", lambda s: s["positions"].__setitem__("ZZZ", {"qty": 1.0, "entry": 5.0, "last": 5.0}), "no trade record"),
        ("open buy trade", lambda s: s["trades"].append({"sym": "ZZZ", "side": "BUY", "qty": 1.0, "price": 5.0}), "no open position"),
        ("trade count", lambda s: s.__setitem__("trades", [t for t in s["trades"] if t["side"] != "SELL"]), "trade count"),
        ("closed count", set_closed, "closed"),
        ("wins", lambda s: s["lifetime"].__setitem__("wins", 2), "wins"),
        ("win sum", lambda s: s["lifetime"].__setitem__("win_sum", s["lifetime"]["win_sum"] + 50), "win_sum"),
        ("by symbol", lambda s: s["lifetime"]["by_sym"]["AAA"].__setitem__("n", 2), "by_sym"),
        ("damaged position", lambda s: s["positions"].__setitem__("AAA", []), "position AAA is not an object"),
        ("damaged trade", lambda s: s["trades"].append("junk"), "trade record"),
    ]
    for name, mutate, needle in cases:
        st = copy.deepcopy(base)
        mutate(st)
        problems = AUD.check(st)
        assert problems, name
        assert any(needle in p for p in problems), (name, problems)


def test_check_does_not_crash_on_damaged_input():
    for bad in (None, [], {}, {"cash": "x", "start": None, "positions": [], "trades": "no", "lifetime": []}):
        problems = AUD.check(bad)
        assert isinstance(problems, list) and problems


def test_check_account_alerts_once_and_records_audit():
    sent = []
    def notify_fn(msg, important=False):
        sent.append((msg, important))

    st = run.new_state()
    st["cash"] -= 10.0
    problems = run.check_account(st, "2026-12-16T15:00", notify_fn)
    assert problems and any("cash" in p for p in problems)
    assert st["audit"] == {"at": "2026-12-16T15:00", "ok": False, "problems": problems}
    assert len(sent) == 1 and sent[0][1] is True and "Account check failed" in sent[0][0]
    entry = next(e for e in st["errors"] if e["w"] == "account check")
    assert entry["n"] == 1
    # The same problem next heartbeat is counted in the error list but does not alert again.
    run.check_account(st, "2026-12-16T15:05", notify_fn)
    assert len(sent) == 1 and entry["n"] == 2
    # Fixed: no alert, audit is clean.
    st["cash"] += 10.0
    assert run.check_account(st, "2026-12-16T15:10", notify_fn) == []
    assert st["audit"] == {"at": "2026-12-16T15:10", "ok": True, "problems": []}
    assert len(sent) == 1
    # A new problem alerts again.
    st["lifetime"]["closed"] = 2
    assert run.check_account(st, "2026-12-16T15:15", notify_fn)
    assert len(sent) == 2 and sent[1][1] is True


def test_heartbeat_runs_account_check(monkeypatch):
    from roman import filings as F, guard as G
    st = run.new_state()
    st["cash"] -= 5.0
    saved, sent = [], []
    monkeypatch.setattr(run, "load", lambda: st)
    monkeypatch.setattr(run, "save", lambda s: saved.append(s))
    monkeypatch.setattr(run, "step", lambda *a, **k: st)
    monkeypatch.setattr(run, "notify", lambda m, important=False: sent.append((m, important)) or True)
    monkeypatch.setattr(run.D, "history", lambda *a, **k: [(100.0, 1.0)])
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setattr(G, "update_earnings", lambda *a, **k: None)
    monkeypatch.setattr(G, "scoreboard", lambda *a, **k: None)
    monkeypatch.setattr(F, "update", lambda *a, **k: None)
    monkeypatch.setattr(F, "record_and_alert", lambda *a, **k: None)
    run.main()
    assert saved == [st] and st["audit"]["ok"] is False
    assert any(important and "Account check failed" in m for m, important in sent)
