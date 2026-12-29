"""Tests for the backup price source, ticker validation and the data failure circuit breaker."""
import datetime as dt
import random

import pytest
import requests

from roman import config as C, data as D, run

NOW = dt.datetime(2026, 12, 16, 15, 0)
GOOD = [(float(i + 1), 10.0) for i in range(30)]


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


def _stats(monkeypatch):
    monkeypatch.setattr(D, "STATS", {"yfinance": 0, "yahoo_direct": 0, "stooq": 0, "stockanalysis": 0, "quotes": 0, "failed": 0})


def _sa_rows(n=8):
    rows = [{"t": f"2026-12-{d:02d}", "c": 10.0 + d, "v": 100 * d} for d in range(1, n + 1)]
    return list(reversed(rows))       # StockAnalysis sends newest first


class _NotFound(Exception):
    response = Resp(404)


def _fake_fetch():
    def base(sym, period):
        p, h, r = 100.0, [], random.Random(sum(map(ord, sym)))
        for _ in range(4000):
            p *= 1 + 0.0008 + r.gauss(0, 0.006)
            h.append((p, 1e6 * (1 + r.random())))
        return [(15.0, 1e6)] * 300 if sym == "^VIX" else (h if period == "max" else h[-260:])
    return base


def test_stockanalysis_parser_and_urls(monkeypatch):
    monkeypatch.setattr(D, "_now", lambda now=None: NOW)
    seen = []

    def get(url, **kw):
        seen.append(url)
        if "/s/spy/" in url:
            return Resp(404)
        rows = _sa_rows()
        if "/s/aapl/" in url and "range=1Y" in url:
            rows = [{"t": NOW.date().isoformat(), "c": 19.0, "v": 900}] + rows[:-1]
        return Resp(200, {"status": 200, "data": rows})

    monkeypatch.setattr(requests, "get", get)
    rows = D._stockanalysis("AAPL", "1y")
    assert rows[0] == (12.0, 200.0) and rows[-1] == (19.0, 900.0)
    assert seen[-1] == "https://stockanalysis.com/api/symbol/s/aapl/history?range=1Y"
    assert D._LOCAL.as_of is None                             # a bar from today is usable now
    rows = D._stockanalysis("AAPL", "max")
    assert seen[-1] == "https://stockanalysis.com/api/symbol/s/aapl/history?range=5Y"
    assert rows[-1] == (18.0, 800.0) and D._LOCAL.as_of == dt.datetime(2026, 12, 8)   # old bar is stale
    D._stockanalysis("BRK-B", "max")
    assert "/s/brk.b/history?" in seen[-1]
    etf = D._stockanalysis("SPY", "1y")
    assert etf and seen[-1].endswith("/e/spy/history?range=1Y")
    assert len(D._stockanalysis("AAPL", "1y")) == 8


def test_stockanalysis_skips_non_stock_symbols_and_rejects_bad_replies(monkeypatch):
    def get(url, **kw):
        raise AssertionError("no web call expected")
    monkeypatch.setattr(requests, "get", get)
    for sym in ("BTC-USD", "ES=F", "^VIX"):
        assert D._stockanalysis(sym, "max") == []
    monkeypatch.setattr(requests, "get", lambda url, **kw: Resp(200, {"data": "junk"}))
    with pytest.raises(RuntimeError):
        D._stockanalysis("AAPL", "1y")


def test_history_falls_back_to_stockanalysis_and_records_fresh_quote(monkeypatch):
    _stats(monkeypatch)
    for name in ("_yf", "_yahoo_direct", "_stooq"):
        monkeypatch.setattr(D, name, _boom)
    monkeypatch.setattr(D, "_stockanalysis", lambda s, p: GOOD)
    st = run.new_state()
    rows = D.fetcher(st, NOW)("AAPL", "1y")
    assert rows == GOOD and D.STATS["stockanalysis"] == 1
    assert st["data_guard"]["quotes"]["AAPL"]["src"] == "stockanalysis"
    assert st["data_guard"]["quotes"]["AAPL"]["at"] == NOW.isoformat(timespec="minutes")
    assert D.price_problem(st, "AAPL", NOW) == ""


def test_valid_symbol_and_invalid_ticker_costs_no_source_call(monkeypatch):
    for sym in ("AAPL", "BRK-B", "BTC-USD", "NQ=F", "^VIX", "BRK.B"):
        assert D.valid_symbol(sym), sym
    for sym in ("", "aapl", "BAD SYMBOL!", "TOO-LONG-SYMBOL", None, 123):
        assert not D.valid_symbol(sym), sym
    _stats(monkeypatch)
    called = []

    def no_call(*a):
        called.append(1)
        raise AssertionError("no web call expected")
    for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
        monkeypatch.setattr(D, name, no_call)
    st = run.new_state()
    with pytest.raises(D.SymbolProblem):
        D.fetcher(st, NOW)("BAD SYMBOL!", "1y")
    assert called == [] and D.STATS["failed"] == 0
    assert st["data_guard"]["sources"] == {} and st["data_guard"]["breaker"] == {}


def test_404_ticker_is_remembered_then_rechecked_later(monkeypatch):
    _stats(monkeypatch)
    called = []

    def missing(*a):
        called.append(1)
        raise _NotFound()
    for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
        monkeypatch.setattr(D, name, missing)
    st = run.new_state()
    with pytest.raises(D.SymbolProblem):
        D.fetcher(st, NOW)("NOPE", "1y")
    assert len(called) == 4 and D.symbol_missing(st, "NOPE", NOW)
    assert st["data_guard"]["sources"] == {} and st["data_guard"]["breaker"] == {}
    assert D.STATS["failed"] == 0
    with pytest.raises(D.SymbolProblem):
        D.fetcher(st, NOW + dt.timedelta(minutes=5))("NOPE", "1y")
    assert len(called) == 4                              # no web calls while the "not found" note is fresh
    later = NOW + dt.timedelta(hours=C.MISSING_SYMBOL_RECHECK_HOURS + 1)
    with pytest.raises(D.SymbolProblem):
        D.fetcher(st, later)("NOPE", "1y")
    assert len(called) == 8                              # checked again after the recheck window


def test_step_skips_invalid_and_known_missing_tickers_without_error_noise(monkeypatch):
    base = _fake_fetch()
    calls = []

    def raw(sym, period):
        calls.append(sym)
        if sym in ("BAD SYMBOL!", "NOPE"):
            raise AssertionError("validation should stop this web call")
        return base(sym, period)

    st = run.new_state()
    st["watch"] = {"BAD SYMBOL!": {"group": "x", "peers": [], "leader": False}, "NOPE": {"group": "x", "peers": [], "leader": False}}
    st["data_guard"]["symbols"]["NOPE"] = {"missing": True, "last": NOW.isoformat(timespec="minutes")}
    out = run.step(st, raw, NOW, random.Random(3))
    assert "BAD SYMBOL!" not in calls and "NOPE" not in calls
    assert not any("BAD SYMBOL!" in e["m"] or "NOPE" in e["m"] for e in out["errors"])
    assert D.symbol_missing(out, "NOPE", NOW)


def test_circuit_breaker_trips_after_repeated_failures_and_recovers(monkeypatch):
    _stats(monkeypatch)
    monkeypatch.setattr(C, "DATA_BREAKER_FAILURES", 3)
    for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
        monkeypatch.setattr(D, name, _boom)
    st = run.new_state()
    for i, sym in enumerate(("AAPL", "MSFT", "NVDA")):
        with pytest.raises(RuntimeError):
            D.fetcher(st, NOW)(sym, "1y")
        assert D.breaker_open(st, NOW) == (i == 2)
    assert D.breaker_until(st, NOW) == "2026-12-16 16:00 UTC"   # sources rest for 60 min, so the breaker does too
    assert "3 price fetches failed in a row" in D.breaker_reason(st, NOW)
    until = st["data_guard"]["breaker"]["until"]
    with pytest.raises(RuntimeError):
        D.fetcher(st, NOW + dt.timedelta(minutes=1))("TSLA", "1y")
    assert st["data_guard"]["breaker"]["until"] == until       # already open: end time stays fixed
    later = NOW + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES + 1)
    assert not D.breaker_open(st, later) and D.breaker_until(st, later) == ""

    def good(s, p):
        D._LOCAL.as_of = later
        return GOOD
    monkeypatch.setattr(D, "_yf", good)
    assert D.fetcher(st, later)("AAPL", "1y") == GOOD
    assert st["data_guard"]["breaker"] == {}


def test_missing_tickers_and_single_success_do_not_trip_the_breaker(monkeypatch):
    _stats(monkeypatch)
    monkeypatch.setattr(C, "DATA_BREAKER_FAILURES", 3)
    for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
        monkeypatch.setattr(D, name, lambda *a: (_ for _ in ()).throw(_NotFound()))
    st = run.new_state()
    with pytest.raises(D.SymbolProblem):
        D.fetcher(st, NOW)("NOPE", "1y")
    assert not D.breaker_open(st, NOW) and st["data_guard"]["breaker"] == {}

    for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
        monkeypatch.setattr(D, name, _boom)
    for sym in ("AAPL", "MSFT"):
        with pytest.raises(RuntimeError):
            D.fetcher(st, NOW)(sym, "1y")
    assert not D.breaker_open(st, NOW)
    monkeypatch.setattr(D, "_yf", lambda s, p: (_ for _ in ()).throw(RuntimeError("down")))
    monkeypatch.setattr(D, "_yahoo_direct", lambda s, p: GOOD)
    assert D.fetcher(st, NOW)("NVDA", "1y") == GOOD
    assert st["data_guard"]["breaker"] == {}                 # a success resets the failure streak
    monkeypatch.setattr(D, "_yahoo_direct", _boom)
    for sym in ("TSLA", "GOOGL"):
        with pytest.raises(RuntimeError):
            D.fetcher(st, NOW)(sym, "1y")
    assert not D.breaker_open(st, NOW)
    with pytest.raises(RuntimeError):
        D.fetcher(st, NOW)("AMZN", "1y")
    assert D.breaker_open(st, NOW)


def test_step_pauses_new_buys_when_breaker_is_open(monkeypatch):
    _stats(monkeypatch)
    C.LIVE_FLIP = False
    try:
        monkeypatch.setattr(C, "DATA_BREAKER_FAILURES", 2)
        for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
            monkeypatch.setattr(D, name, _boom)
        st = run.new_state()
        for sym in ("AAPL", "MSFT"):
            with pytest.raises(RuntimeError):
                D.fetcher(st, NOW)(sym, "1y")
        assert D.breaker_open(st, NOW)
        out = run.step(st, _fake_fetch(), NOW + dt.timedelta(minutes=1), random.Random(3))
        assert not any(t["side"] == "BUY" for t in out["trades"])
        assert "circuit breaker" in out["daily"]["note"]
        assert any(e["w"] == "price data" and "circuit breaker" in e["m"] for e in out["errors"])
        after = NOW + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES + 2)
        out2 = run.step(out, _fake_fetch(), after, random.Random(3))
        assert any(t["side"] == "BUY" for t in out2["trades"])
    finally:
        C.LIVE_FLIP = True


def test_breaker_trip_and_clear_send_one_alert_each_with_reason_and_end_time(monkeypatch):
    _stats(monkeypatch)
    C.LIVE_FLIP = False
    try:
        monkeypatch.setattr(C, "DATA_BREAKER_FAILURES", 2)
        for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
            monkeypatch.setattr(D, name, _boom)
        sent = []
        monkeypatch.setattr(run, "notify", lambda m, important=False: sent.append((m, important)) or True)
        st = run.new_state()
        st["weekly"] = {"week": run.J.week_key(NOW)}              # keep the weekly report out of this alert test
        out = run.step(st, D.fetcher(st, NOW), NOW, random.Random(3))
        assert D.breaker_open(out, NOW)
        assert len(sent) == 1 and sent[0][1] is True
        trip = sent[0][0]
        assert "Trading paused by the data circuit breaker until 2026-12-16 16:00 UTC" in trip
        assert "2 price fetches failed in a row" in trip
        assert "yfinance: down" in trip and "stockanalysis: down" in trip
        assert out["data_guard"]["breaker_alert"]["open"] is True

        # While the same pause is active, no second alert goes out.
        t2 = NOW + dt.timedelta(minutes=5)
        out = run.step(out, D.fetcher(out, t2), t2, random.Random(4))
        assert len(sent) == 1

        # After the pause, good data clears the breaker and sends one clear alert.
        for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
            monkeypatch.setattr(D, name, lambda s, p: GOOD)
        after = NOW + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES + 2)   # sources finish their longer rest too
        out = run.step(out, D.fetcher(out, after), after, random.Random(5))
        assert not D.breaker_open(out, after) and out["data_guard"]["breaker"] == {}
        assert len(sent) == 2 and sent[1][1] is True
        clear = sent[1][0]
        assert "Data circuit breaker cleared" in clear and "Trading can resume now" in clear
        assert "2026-12-16 16:00 UTC" in clear and "2 price fetches failed in a row" in clear
        assert out["data_guard"]["breaker_alert"]["open"] is False

        # Later heartbeats do not send the clear alert again.
        t3 = after + dt.timedelta(minutes=5)
        out = run.step(out, D.fetcher(out, t3), t3, random.Random(6))
        assert len(sent) == 2
    finally:
        C.LIVE_FLIP = True


def test_breaker_trip_alert_retries_after_a_failed_send(monkeypatch):
    _stats(monkeypatch)
    C.LIVE_FLIP = False
    try:
        monkeypatch.setattr(C, "DATA_BREAKER_FAILURES", 2)
        for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
            monkeypatch.setattr(D, name, _boom)
        st = run.new_state()
        st["weekly"] = {"week": run.J.week_key(NOW)}
        for sym in ("AAPL", "MSFT"):
            with pytest.raises(RuntimeError):
                D.fetcher(st, NOW)(sym, "1y")
        calls = []
        result = [False]
        monkeypatch.setattr(run, "notify", lambda m, important=False: calls.append((m, important)) or result[0])
        out = run.step(st, _fake_fetch(), NOW + dt.timedelta(minutes=1), random.Random(3))
        assert len(calls) == 1 and out["data_guard"]["breaker_alert"] == {}
        result[0] = True
        out = run.step(out, _fake_fetch(), NOW + dt.timedelta(minutes=2), random.Random(4))
        assert len(calls) == 2 and out["data_guard"]["breaker_alert"]["open"] is True
        out = run.step(out, _fake_fetch(), NOW + dt.timedelta(minutes=3), random.Random(5))
        assert len(calls) == 2                              # delivered once: no repeat while still open
    finally:
        C.LIVE_FLIP = True


def test_breaker_retrip_in_the_same_outage_keeps_one_trip_alert(monkeypatch):
    _stats(monkeypatch)
    C.LIVE_FLIP = False
    try:
        monkeypatch.setattr(C, "DATA_BREAKER_FAILURES", 2)
        for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
            monkeypatch.setattr(D, name, _boom)
        sent = []
        monkeypatch.setattr(run, "notify", lambda m, important=False: sent.append(m) or True)
        st = run.new_state()
        st["weekly"] = {"week": run.J.week_key(NOW)}
        out = run.step(st, D.fetcher(st, NOW), NOW, random.Random(3))
        assert len(sent) == 1
        assert out["data_guard"]["breaker_alert"]["until"] == "2026-12-16 16:00 UTC"

        # Data is still down when the sources and breaker resume at 16:00. The breaker trips again,
        # but it is the same outage, so the owner gets no second trip alert.
        t2 = NOW + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES + 2)
        out = run.step(out, D.fetcher(out, t2), t2, random.Random(4))
        assert D.breaker_open(out, t2)
        assert D.breaker_until(out, t2) == "2026-12-16 17:02 UTC"
        assert len(sent) == 1
        assert out["data_guard"]["breaker_alert"]["open"] is True
        assert out["data_guard"]["breaker_alert"]["until"] == "2026-12-16 17:02 UTC"
        assert out["data_guard"]["breaker_alert"]["at"] == "2026-12-16T15:00"
    finally:
        C.LIVE_FLIP = True


def test_source_paused_while_breaker_is_open_extends_breaker_end(monkeypatch):
    _stats(monkeypatch)
    for name in ("_yf", "_yahoo_direct", "_stooq", "_stockanalysis"):
        monkeypatch.setattr(D, name, _boom)
    st = run.new_state()
    st["data_guard"]["breaker"] = {"fails": 3, "since": NOW.isoformat(timespec="minutes"),
                                  "last": NOW.isoformat(timespec="minutes"), "why": "3 price fetches failed in a row",
                                  "until": (NOW + dt.timedelta(minutes=10)).isoformat(timespec="minutes")}
    assert D.breaker_until(st, NOW) == "2026-12-16 15:10 UTC"
    for sym in ("AAPL", "MSFT", "NVDA"):
        with pytest.raises(RuntimeError):
            D.fetcher(st, NOW)(sym, "1y")
    # The third failure pauses each source for 60 min, past the old breaker end, so the breaker extends too.
    assert st["data_guard"]["sources"]["yfinance"]["paused_until"] == (NOW + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES)).isoformat(timespec="minutes")
    assert D.breaker_until(st, NOW) == "2026-12-16 16:00 UTC"

    # A source pause that ends sooner does not shorten the breaker.
    st2 = run.new_state()
    st2["data_guard"]["breaker"] = {"fails": 3, "since": NOW.isoformat(timespec="minutes"),
                                   "last": NOW.isoformat(timespec="minutes"), "why": "3 price fetches failed in a row",
                                   "until": (NOW + dt.timedelta(minutes=90)).isoformat(timespec="minutes")}
    for sym in ("AAPL", "MSFT", "NVDA"):
        with pytest.raises(RuntimeError):
            D.fetcher(st2, NOW)(sym, "1y")
    assert D.breaker_until(st2, NOW) == "2026-12-16 16:30 UTC"
