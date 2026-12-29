import random, datetime as dt, pytest
from roman import run, agents as A, config as C, data as D, exits as XT

NOW = dt.datetime(2026, 12, 16, 15, 0)     # Wednesday, stocks open
LATE = dt.datetime(2026, 12, 16, 18, 0)    # 1pm New York: daily trade window is open

def _up(sym, period):
    r = random.Random(sum(map(ord, sym)))
    p, h = 100.0, []
    for _ in range(5000):
        p *= 1 + 0.0008 + r.gauss(0, 0.006)
        h.append((p, 1e6 * (1 + r.random())))
    return h if period == "max" else h[-260:]

def fake_fetch(kind="up"):
    def f(sym, period):
        if sym == "^VIX": return [(15.0, 1e6)] * 300
        return _up(sym, period)
    return f

def _reset_stats(monkeypatch):
    monkeypatch.setattr(D, "STATS", {"yfinance": 0, "yahoo_direct": 0, "stooq": 0, "stockanalysis": 0, "quotes": 0, "failed": 0})

def _boom(*a): raise RuntimeError("down")
GP = [(float(i + 1), 10.0) for i in range(30)]


def test_stale_quote_blocks_buys_and_daily_trade(monkeypatch):
    _reset_stats(monkeypatch)
    C.LIVE_FLIP = False
    try:
        base = fake_fetch("up")
        def old_yf(sym, period):
            D._LOCAL.as_of = NOW - dt.timedelta(hours=2)
            return base(sym, period)
        monkeypatch.setattr(D, "_yf", old_yf)
        monkeypatch.setattr(D, "_yahoo_direct", _boom)
        monkeypatch.setattr(D, "_stooq", _boom)
        monkeypatch.setattr(D, "_stockanalysis", _boom)
        st = run.new_state()
        out = run.step(st, D.fetcher(st, LATE), LATE, random.Random(3))
        assert out["trades"] == [] and not any(t["side"] == "BUY" for t in out["trades"])
        assert out["data_guard"]["quotes"]["AAPL"]["at"] < LATE.isoformat(timespec="minutes")
        assert any(t["blocked"] == "stale price data" for t in out["daily"]["top"])
    finally:
        C.LIVE_FLIP = True


def test_sell_waits_for_a_fresh_quote(monkeypatch):
    _reset_stats(monkeypatch)
    C.LIVE_FLIP = False
    try:
        st = run.new_state()
        sym = "AAPL"
        plan = XT.plan(sym, 100.0, [100.0 + i * 0.1 for i in range(100)], "standard")
        A.trader_buy(st, sym, 100.0, 10000.0, (NOW - dt.timedelta(days=1)).isoformat(timespec="minutes"), [], plan)
        stop = st["positions"][sym]["sl"]
        t2 = NOW + dt.timedelta(minutes=5)
        base = fake_fetch("up")
        def crash(s, period):
            h = base(s, period)
            return h[:-1] + [(stop * 0.98, h[-1][1])] if s == sym and period != "max" else h
        def old_yf(s, period):
            D._LOCAL.as_of = t2 - dt.timedelta(hours=2)
            return crash(s, period)
        monkeypatch.setattr(D, "_yf", old_yf)
        monkeypatch.setattr(D, "_yahoo_direct", _boom)
        monkeypatch.setattr(D, "_stooq", _boom)
        monkeypatch.setattr(D, "_stockanalysis", _boom)
        st = run.step(st, D.fetcher(st, t2), t2, random.Random(1))
        assert sym in st["positions"] and not any(t["side"] == "SELL" for t in st["trades"])
        assert any("sell checks skipped" in e["m"] for e in st["errors"] if e["w"] == "price data")
        assert st["positions"][sym]["last"] == 100.0          # stale price did not overwrite the last good price
        # A fresh quote lets the same stop sell go through.
        t3 = t2 + dt.timedelta(minutes=5)
        st = run.step(st, crash, t3, random.Random(1))
        assert sym not in st["positions"] and any(t["side"] == "SELL" and t["sym"] == sym for t in st["trades"])
    finally:
        C.LIVE_FLIP = True


def test_symbol_pause_threshold_and_expiry():
    st = run.new_state()
    assert not D.note_symbol_fail(st, "AAPL", NOW, "timeout")
    assert not D.note_symbol_fail(st, "AAPL", NOW, "timeout")
    assert D.note_symbol_fail(st, "AAPL", NOW, "timeout")       # third starts the pause
    assert D.symbol_paused(st, "AAPL", NOW)
    assert D.symbol_paused(st, "AAPL", NOW + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES - 1))
    assert not D.symbol_paused(st, "AAPL", NOW + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES + 1))
    later = NOW + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES + 1)
    assert D.note_symbol_fail(st, "AAPL", later, "timeout")     # first failure after pause starts a new pause
    assert D.symbol_paused(st, "AAPL", later)
    D.note_symbol_ok(st, "AAPL")
    assert "AAPL" not in st["data_guard"]["symbols"]


def test_step_pauses_failing_symbol_logs_once_and_skips_next_fetch(monkeypatch):
    st = run.new_state()
    st["data_guard"]["symbols"]["AAPL"] = {"fails": 2, "last": NOW.isoformat(timespec="minutes")}
    calls = []
    base = fake_fetch("up")
    def flaky(sym, period):
        calls.append(sym)
        if sym == "AAPL": raise RuntimeError("bad symbol data")
        return base(sym, period)
    out = run.step(st, flaky, NOW, random.Random(1))
    assert D.symbol_paused(out, "AAPL", NOW) and calls.count("AAPL") == 1
    pause_err = next(e for e in out["errors"] if e["w"] == "price data" and "AAPL: paused" in e["m"])
    assert pause_err["n"] == 1 and str(C.DATA_PAUSE_MINUTES) in pause_err["m"]
    calls.clear()
    t2 = NOW + dt.timedelta(minutes=5)
    out = run.step(out, base, t2, random.Random(1))
    assert "AAPL" not in calls and D.symbol_paused(out, "AAPL", t2)
    assert any(e["w"] == "price data" and "AAPL: paused" in e["m"] and e["n"] == 1 for e in out["errors"])


def test_stale_source_is_paused_then_retried(monkeypatch):
    _reset_stats(monkeypatch)
    calls = {"yf": 0, "y": 0}
    def bad_yf(s, p): calls["yf"] += 1; raise RuntimeError("timeout")
    def good_yahoo(s, p):
        calls["y"] += 1
        D._LOCAL.as_of = NOW
        return GP
    monkeypatch.setattr(D, "_yf", bad_yf)
    monkeypatch.setattr(D, "_yahoo_direct", good_yahoo)
    monkeypatch.setattr(D, "_stooq", _boom)
    monkeypatch.setattr(D, "_stockanalysis", _boom)
    st = run.new_state()
    fetch = D.fetcher(st, NOW)
    for _ in range(C.DATA_FAIL_LIMIT):
        assert fetch("AAPL", "1y") == GP
    assert calls == {"yf": 3, "y": 3}
    src = st["data_guard"]["sources"]["yfinance"]
    until = NOW + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES)
    assert src["fails"] == C.DATA_FAIL_LIMIT and src["paused_until"] == until.isoformat(timespec="minutes")
    assert st["data_guard"]["quotes"]["AAPL"]["src"] == "yahoo_direct"
    # While paused the bad source is skipped for every symbol.
    assert fetch("MSFT", "1y") == GP
    assert calls == {"yf": 3, "y": 4}
    # After the pause, the source is tried again; a success clears the pause.
    later = NOW + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES + 1)
    def good_yf(s, p):
        D._LOCAL.as_of = later
        return GP
    monkeypatch.setattr(D, "_yf", good_yf)
    assert D.fetcher(st, later)("AAPL", "1y") == GP
    assert "yfinance" not in st["data_guard"]["sources"]


def test_source_success_clears_failures_and_404_does_not_pause(monkeypatch):
    _reset_stats(monkeypatch)
    attempts = []
    def flaky(s, p):
        attempts.append(1)
        if len(attempts) <= 2: raise RuntimeError("down")
        D._LOCAL.as_of = NOW
        return GP
    monkeypatch.setattr(D, "_yf", flaky)
    monkeypatch.setattr(D, "_yahoo_direct", _boom)
    monkeypatch.setattr(D, "_stooq", _boom)
    monkeypatch.setattr(D, "_stockanalysis", _boom)
    st = run.new_state(); fetch = D.fetcher(st, NOW)
    for _ in range(2):
        with pytest.raises(RuntimeError): fetch("AAPL", "1y")
    assert st["data_guard"]["sources"]["yfinance"]["fails"] == 2
    assert fetch("AAPL", "1y") == GP and "yfinance" not in st["data_guard"]["sources"]

    class NotFound(Exception):
        response = type("Resp", (), {"status_code": 404})()
    def missing(*a): raise NotFound()
    monkeypatch.setattr(D, "_yf", missing)
    monkeypatch.setattr(D, "_yahoo_direct", missing)
    monkeypatch.setattr(D, "_stooq", missing)
    monkeypatch.setattr(D, "_stockanalysis", missing)
    st2 = run.new_state()
    fetch2 = D.fetcher(st2, NOW)
    for _ in range(C.DATA_FAIL_LIMIT + 1):
        with pytest.raises(RuntimeError): fetch2("NOPE", "1y")
    assert st2["data_guard"]["sources"] == {}       # a missing symbol must not pause a source


def test_yahoo_direct_quote_time_marks_old_data_stale(monkeypatch):
    _reset_stats(monkeypatch)
    import requests
    old = NOW - dt.timedelta(hours=2)
    epoch = int(old.replace(tzinfo=dt.timezone.utc).timestamp())
    yahoo = {"chart": {"result": [{"meta": {"regularMarketTime": epoch},
              "indicators": {"quote": [{"close": [10, 11, 12, 13, 14, 15], "volume": [1] * 6}]}}]}}
    class Resp:
        def raise_for_status(self): pass
        def json(self): return yahoo
    monkeypatch.setattr(requests, "get", lambda url, **k: Resp())
    monkeypatch.setattr(D, "_yf", _boom)
    monkeypatch.setattr(D, "_stooq", _boom)
    st = run.new_state()
    assert len(D.fetcher(st, NOW)("AAPL", "1y")) == 6
    assert D.price_problem(st, "AAPL", NOW).startswith("stale price data")


def test_stooq_daily_date_marks_quote_stale(monkeypatch):
    _reset_stats(monkeypatch)
    import requests
    csv = "Date,Open,High,Low,Close,Volume\n" + "\n".join(
        f"2026-12-{d:02d},1,1,1,{d}.5,{d*100}" for d in range(10, 17))
    class Resp:
        text = csv
        def raise_for_status(self): pass
    monkeypatch.setattr(requests, "get", lambda url, **k: Resp())
    monkeypatch.setattr(D, "_yf", _boom)
    monkeypatch.setattr(D, "_yahoo_direct", _boom)
    st = run.new_state()
    assert len(D.fetcher(st, NOW)("AAPL", "1y")) == 7
    assert st["data_guard"]["quotes"]["AAPL"]["at"] == "2026-12-16T00:00"
    assert D.price_problem(st, "AAPL", NOW).startswith("stale price data")
