"""Tests for stock splits and cash dividends on open positions. No network."""
import datetime as dt
import random

import pytest
import requests

from roman import agents as A, audit as AUD, config as C, corporate as CORP, data as D, exits as XT, run

NOW = dt.datetime(2026, 12, 16, 15, 0)


class Resp:
    def __init__(self, code=200, js=None):
        self.status_code, self._j = code, js

    def json(self):
        if self._j is None:
            raise ValueError("no json")
        return self._j

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


def _boom(*a):
    raise RuntimeError("down")


def _plan(sl=90.0, tp=120.0):
    return {"sl": sl, "tp": tp, "sl0": sl, "rr": 2.0, "risk": 0.10, "kind": "stock", "style": "standard", "be_r": 1.0}


def _fetch(aapl_last=51.295):
    """Prices for one heartbeat: AAPL around $51 after a 2-for-1 split, other symbols drift down so nothing is bought."""
    def f(sym, period):
        if sym == "^VIX":
            return [(15.0, 1_000_000.0)] * 300
        if sym == "AAPL":
            n = 1000 if period == "max" else 260
            return [(50.0 + i * 0.005, 1_000_000.0) for i in range(n)]
        n = 1000 if period == "max" else 260
        return [(100.0 - i * 0.01, 1_000_000.0) for i in range(n)]
    return f


def test_split_adjusts_position_and_avoids_fake_stop_loss(monkeypatch):
    monkeypatch.setattr(run, "notify", lambda m, important=False: True)
    monkeypatch.setattr(C, "LIVE_FLIP", False)
    st = run.new_state()
    st["weekly"] = {"week": run.J.week_key(NOW)}
    A.trader_buy(st, "AAPL", 100.0, 10000.0, "2026-12-15T15:00", [], _plan())
    qty = st["positions"]["AAPL"]["qty"]
    assert AUD.check(st) == []
    calls = []

    def act(sym):
        calls.append(sym)
        return [{"type": "split", "date": "2026-12-16", "ratio": 2.0}]

    out = run.step(st, _fetch(), NOW, random.Random(3), actions_fn=act)
    p = out["positions"]["AAPL"]
    assert "AAPL" in calls
    assert p["qty"] == pytest.approx(qty * 2)
    assert p["entry"] == pytest.approx(50.0)
    assert p["sl"] == pytest.approx(45.0) and p["sl0"] == pytest.approx(45.0)
    assert p["tp"] == pytest.approx(60.0)
    assert p["last"] == pytest.approx(51.295)
    assert not any(t["side"] == "SELL" and t["sym"] == "AAPL" for t in out["trades"])
    assert any("stock split" in line.lower() for line in out["log"])
    buy = [t for t in out["trades"] if t["sym"] == "AAPL" and t["side"] == "BUY"][-1]
    assert buy["qty"] == pytest.approx(qty * 2) and buy["price"] == pytest.approx(50.0)
    assert buy["sl"] == pytest.approx(45.0) and buy["tp"] == pytest.approx(60.0)
    assert AUD.check(out) == []
    # The adjusted levels still work: a drop to $44 is a stop, a move to $55 is not.
    assert XT.check(dict(p), 44.0, 1) == "stop loss"
    assert XT.check(dict(p), 55.0, 1) is None

    # A later heartbeat the same day does not fetch the actions again or adjust twice.
    t2 = NOW + dt.timedelta(minutes=5)
    out2 = run.step(out, _fetch(), t2, random.Random(4), actions_fn=act)
    assert out2["corporate"]["checked"]["AAPL"]["day"] == "2026-12-16"
    assert out2["positions"]["AAPL"]["qty"] == pytest.approx(qty * 2)
    assert out2["cash"] == pytest.approx(out["cash"])


def test_dividend_adds_cash_once_and_keeps_audit_clean():
    st = run.new_state()
    A.trader_buy(st, "MSFT", 100.0, 10000.0, "2026-12-15T15:00", [], _plan())
    qty = st["positions"]["MSFT"]["qty"]
    cash0 = st["cash"]
    calls = []

    def act(sym):
        calls.append(sym)
        return [{"type": "dividend", "date": "2026-12-16", "amount": 0.5}]

    assert CORP.update_actions(st, NOW, act) == 1
    assert CORP.apply_pending(st, NOW) == []
    paid = round(qty * 0.5, 2)
    assert st["cash"] == pytest.approx(cash0 + paid)
    assert st["lifetime"]["dividends"] == pytest.approx(paid)
    assert st["dividends"][-1]["amount"] == paid
    assert AUD.check(st) == []

    # Same day again: no second fetch and no second payment.
    CORP.update_actions(st, NOW + dt.timedelta(minutes=5), act)
    CORP.apply_pending(st, NOW + dt.timedelta(minutes=5))
    assert calls == ["MSFT"] and st["cash"] == pytest.approx(cash0 + paid)

    # Next day: the same event comes back from the source but is remembered as already paid.
    CORP.update_actions(st, NOW + dt.timedelta(days=1), act)
    CORP.apply_pending(st, NOW + dt.timedelta(days=1))
    assert st["cash"] == pytest.approx(cash0 + paid) and st["lifetime"]["dividends"] == pytest.approx(paid)


def test_actions_before_opening_or_in_the_future_are_not_applied():
    st = run.new_state()
    A.trader_buy(st, "AAPL", 100.0, 10000.0, "2026-12-16T15:00", [], _plan())
    qty = st["positions"]["AAPL"]["qty"]
    cash0 = st["cash"]
    st["corporate"]["events"]["AAPL"] = [
        {"type": "split", "date": "2026-12-16", "ratio": 2.0},        # same day as the buy: bought after the split
        {"type": "dividend", "date": "2026-12-17", "amount": 0.5},     # not due yet
    ]
    assert CORP.apply_pending(st, NOW) == []
    assert st["positions"]["AAPL"]["qty"] == qty and st["positions"]["AAPL"]["entry"] == 100.0
    assert st["cash"] == cash0

    tomorrow = NOW + dt.timedelta(days=1)
    assert CORP.apply_pending(st, tomorrow) == []
    assert st["positions"]["AAPL"]["qty"] == qty
    assert st["cash"] == pytest.approx(cash0 + round(qty * 0.5, 2))


def test_yahoo_actions_parse_splits_and_dividends(monkeypatch):
    epoch = int(NOW.replace(tzinfo=dt.timezone.utc).timestamp())
    body = {"chart": {"result": [{
        "events": {
            "splits": {str(epoch): {"date": epoch, "numerator": 4, "denominator": 1}},
            "dividends": {str(epoch - 86400): {"date": epoch - 86400, "amount": 0.25}},
        },
        "indicators": {"quote": [{"close": [10, 11], "volume": [1, 2]}]},
    }]}}
    seen = []
    monkeypatch.setattr(requests, "get", lambda url, **kw: seen.append(url) or Resp(200, body))
    evs = D.actions("AAPL")
    assert any(e["type"] == "split" and e["date"] == "2026-12-16" and e["ratio"] == 4.0 for e in evs)
    assert any(e["type"] == "dividend" and e["date"] == "2026-12-15" and e["amount"] == 0.25 for e in evs)
    assert "events=div%2Csplit" in seen[0]
    assert D.actions("BAD SYMBOL!") == []


def test_actions_fallback_and_yfinance_actions_table(monkeypatch):
    class Actions:
        empty = False

        def iterrows(self):
            yield dt.datetime(2026, 12, 16), {"Dividends": 0.3, "Stock Splits": 2.0}
            yield dt.datetime(2026, 12, 15), {"Dividends": 0.0, "Stock Splits": 0.0}

    evs = CORP.yf_events(Actions())
    assert evs == [
        {"type": "split", "date": "2026-12-16", "ratio": 2.0},
        {"type": "dividend", "date": "2026-12-16", "amount": 0.3},
    ]
    monkeypatch.setattr(D, "_yahoo_actions", _boom)
    monkeypatch.setattr(D, "_yf_actions", lambda sym: [{"type": "split", "date": "2026-12-16", "ratio": 2.0}])
    assert D.actions("AAPL") == [{"type": "split", "date": "2026-12-16", "ratio": 2.0}]
    monkeypatch.setattr(D, "_yf_actions", _boom)
    with pytest.raises(RuntimeError):
        D.actions("AAPL")


def test_split_with_cached_pre_split_bars_reloads_history_and_does_not_sell(monkeypatch):
    monkeypatch.setattr(run, "notify", lambda m, important=False: True)
    monkeypatch.setattr(C, "LIVE_FLIP", False)
    st = run.new_state()
    st["weekly"] = {"week": run.J.week_key(NOW)}
    A.trader_buy(st, "AAPL", 100.0, 10000.0, "2026-12-15T15:00", [], _plan())
    qty0 = st["positions"]["AAPL"]["qty"]
    st["price_history"] = {"date": "2026-12-16", "rows": {"AAPL": [[100.0, 1000]] * 6}}
    base = _fetch()

    def fetch(sym, period):
        if sym == "AAPL" and period == "quote":
            return [(50.0, 1_000_000.0)]
        return base(sym, period)

    def act(sym):
        return [{"type": "split", "date": "2026-12-16", "ratio": 2.0}]

    out = run.step(st, fetch, NOW, random.Random(3), actions_fn=act)
    p = out["positions"]["AAPL"]
    assert p["qty"] == pytest.approx(qty0 * 2)
    assert p["sl"] == pytest.approx(45.0) and p["tp"] == pytest.approx(60.0)
    assert not any(t["side"] == "SELL" and t["sym"] == "AAPL" for t in out["trades"])
    assert "AAPL" not in out["price_history"]["rows"]      # cached pre-split bars were dropped for a fresh load
    assert AUD.check(out) == []

    # The next heartbeat loads fresh split-adjusted bars and checks exits normally.
    t2 = NOW + dt.timedelta(minutes=5)
    out2 = run.step(out, _fetch(), t2, random.Random(4), actions_fn=act)
    p2 = out2["positions"]["AAPL"]
    assert p2["qty"] == pytest.approx(qty0 * 2)
    assert p2["last"] == pytest.approx(51.295)
    assert not any(t["side"] == "SELL" and t["sym"] == "AAPL" for t in out2["trades"])
    assert AUD.check(out2) == []
