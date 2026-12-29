"""Tests for daily price-history caching and latest-price-only heartbeat fetches."""
import datetime as dt
import random

import requests

from roman import config as C, data as D, run

NOW = dt.datetime(2026, 12, 16, 15, 0)


class Resp:
    def __init__(self, code=200, js=None):
        self.status_code, self._j = code, js

    def json(self):
        return self._j

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


def _stats(monkeypatch):
    monkeypatch.setattr(D, "STATS", {"yfinance": 0, "yahoo_direct": 0, "stooq": 0, "stockanalysis": 0, "quotes": 0, "failed": 0})


def _bars(n):
    return [(round(90 + i * 0.1, 4), 1_000_000 + i) for i in range(n)]


def _fetch_factory(calls, quote_price):
    def fetch(sym, period):
        calls.append((sym, period))
        if period == "max":
            return _bars(500)
        if period == "quote":
            return [((quote_price[0] if sym == "AAPL" else 119.9), 1_000_000)]
        return _bars(300)
    return fetch


def test_step_saves_history_once_per_day_and_uses_latest_quote_after(monkeypatch):
    monkeypatch.setattr(C, "LIVE_FLIP", False)
    st = run.new_state()
    st["positions"]["AAPL"] = {"qty": 1.0, "entry": 119.9, "last": 119.9, "opened": (NOW - dt.timedelta(days=1)).isoformat(timespec="minutes"),
                               "days": 1, "feats": [], "sl": 1.0, "tp": 1000.0, "kind": "stock", "style": "standard", "be_r": None}
    st["cash"] -= 119.9
    calls1, price = [], [120.0]
    out = run.step(st, _fetch_factory(calls1, price), NOW, random.Random(3))
    assert ("AAPL", "1y") in calls1 and ("AAPL", "quote") not in calls1
    cache = out["price_history"]
    assert cache["date"] == "2026-12-16"
    saved = cache["rows"]["AAPL"]
    assert len(saved) == C.PRICE_HISTORY_KEEP and saved[-1] == [119.9, 1_000_299]
    assert out["positions"]["AAPL"]["last"] == 119.9

    calls2, price2 = [], [120.55]
    t2 = NOW + dt.timedelta(minutes=5)
    out2 = run.step(out, _fetch_factory(calls2, price2), t2, random.Random(4))
    assert not any(period == "1y" for _, period in calls2)
    assert ("AAPL", "quote") in calls2
    assert out2["positions"]["AAPL"]["last"] == 120.55
    assert out2["data_guard"]["quotes"]["AAPL"]["at"] == t2.isoformat(timespec="minutes")
    assert out2["price_history"]["rows"]["AAPL"] == saved              # daily history is saved, not rewritten

    calls3, price3 = [], [121.0]
    out3 = run.step(out2, _fetch_factory(calls3, price3), NOW + dt.timedelta(days=1), random.Random(5))
    assert ("AAPL", "1y") in calls3                                   # a new day loads the daily history again
    assert out3["price_history"]["date"] == "2026-12-17"
    assert out3["positions"]["AAPL"]["last"] == 119.9


def test_latest_quote_fetches_one_day_from_yahoo_and_records_it(monkeypatch):
    _stats(monkeypatch)
    seen = []
    epoch = int(NOW.replace(tzinfo=dt.timezone.utc).timestamp())
    body = {"chart": {"result": [{"meta": {"regularMarketPrice": 123.4, "regularMarketTime": epoch, "regularMarketVolume": 500},
                                  "indicators": {"quote": [{"close": [120, 121], "volume": [1, 2]}]}}]}}

    def get(url, **kw):
        seen.append(url)
        return Resp(200, body)
    monkeypatch.setattr(requests, "get", get)
    st = run.new_state()
    rows = D.fetcher(st, NOW)("AAPL", "quote")
    assert rows == [(123.4, 500.0)] and len(seen) == 1
    assert "range=1d" in seen[0] and "interval=5m" in seen[0]
    assert st["data_guard"]["quotes"]["AAPL"] == {
        "at": NOW.isoformat(timespec="minutes"), "src": "yahoo_direct", "run": NOW.isoformat(timespec="minutes")}
    assert D.STATS["quotes"] == 1 and D.STATS["yahoo_direct"] == 0

    body2 = {"chart": {"result": [{"meta": {}, "indicators": {"quote": [{"close": [120, 121.5]}]}}]}}
    monkeypatch.setattr(requests, "get", lambda url, **kw: Resp(200, body2))
    D._LOCAL.as_of = None
    assert D._yahoo_quote("AAPL") == (121.5, 0.0)                    # last close is the fallback price

    body3 = {"chart": {"result": [{"meta": {"regularMarketPrice": 100.0, "regularMarketTime": epoch - 3600},
                                    "timestamp": [epoch - 3600, epoch - 300],
                                    "indicators": {"quote": [{"close": [100.0, 105.0]}]}}]}}
    monkeypatch.setattr(requests, "get", lambda url, **kw: Resp(200, body3))
    D._LOCAL.as_of = None
    assert D._yahoo_quote("AAPL") == (105.0, 0.0)                    # newer extended-hours bar wins
    assert D._LOCAL.as_of == dt.datetime.fromtimestamp(epoch - 300, dt.timezone.utc).replace(tzinfo=None)


def test_latest_quote_uses_yfinance_backup_when_yahoo_fails(monkeypatch):
    _stats(monkeypatch)
    monkeypatch.setattr(D, "_yahoo_quote", lambda sym: (_ for _ in ()).throw(RuntimeError("blocked")))
    monkeypatch.setattr(D, "_yf_latest", lambda sym: (77.0, 100.0))
    st = run.new_state()
    assert D.latest("AAPL", state=st, now=NOW) == [(77.0, 100.0)]
    assert st["data_guard"]["quotes"]["AAPL"]["src"] == "yfinance"


def test_cached_price_with_a_huge_jump_is_rejected_not_treated_as_fresh(monkeypatch):
    monkeypatch.setattr(C, "LIVE_FLIP", False)
    st = run.new_state()
    st["price_history"] = {"date": "2026-12-16", "rows": {"AAPL": [[100.0, 1000]] * 6}}
    st["positions"]["AAPL"] = {"qty": 1.0, "entry": 100.0, "last": 100.0, "opened": (NOW - dt.timedelta(days=1)).isoformat(timespec="minutes"),
                               "days": 1, "feats": [], "sl": 90.0, "tp": 200.0, "kind": "stock", "style": "standard", "be_r": None}
    st["cash"] -= 100.0
    calls = []
    base = _fetch_factory(calls, [100.0])

    def fetch(sym, period):
        if sym == "AAPL" and period == "quote":
            return [(250.0, 1000.0)]
        return base(sym, period)
    out = run.step(st, fetch, NOW, random.Random(3))
    assert out["positions"]["AAPL"]["last"] == 100.0
    assert any("latest price jump is too large" in e["m"] for e in out["errors"])
    assert not D.breaker_open(out, NOW)
