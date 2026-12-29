import datetime as dt, re, threading, xml.etree.ElementTree as ET
from . import config as C, corporate as CORP

SYMBOL_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.=^-]{0,11}$")

class SymbolProblem(RuntimeError):
    """A ticker with a bad format or a known missing symbol. This is not a data-source outage."""

def valid_symbol(sym):
    """True when sym looks like a real ticker (for example AAPL, BRK-B, BTC-USD, NQ=F or ^VIX)."""
    return isinstance(sym, str) and bool(SYMBOL_RE.match(sym))

def with_latest(rows, price):
    """Swap the newest bar's close for a fresher price (e.g. overnight). Ignores crazy jumps (bad data)."""
    if not rows or not price or price <= 0: return rows
    c, v = rows[-1]
    if abs(price / c - 1) > 0.25: return rows
    return rows[:-1] + [(price, v)]

STATS = {"yfinance": 0, "yahoo_direct": 0, "stooq": 0, "stockanalysis": 0, "quotes": 0, "failed": 0}   # which source answered (shown on the dashboard)
_LOCK = threading.Lock()          # guards data_guard while fetch_many uses worker threads
_LOCAL = threading.local()        # quote time from the source call on this thread

# ---------- price guard: quote times, pauses, freshness ----------
def _as_utc(d):
    if not isinstance(d, dt.datetime): return None
    return d.astimezone(dt.timezone.utc).replace(tzinfo=None) if d.tzinfo else d

def _parse_ts(v):
    if isinstance(v, dt.datetime): return _as_utc(v)
    if not isinstance(v, str) or not v.strip(): return None
    try: return _as_utc(dt.datetime.fromisoformat(v.strip().replace("Z", "+00:00")))
    except ValueError: return None

def _now(now=None):
    d = _parse_ts(now) if now is not None else None
    return d or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)

def _iso(d): return _as_utc(d).isoformat(timespec="minutes")

def _guard(st):
    if not isinstance(st, dict): return None
    g = st.setdefault("data_guard", {})
    if not isinstance(g, dict): g = {}; st["data_guard"] = g
    for k in ("sources", "symbols", "quotes", "breaker"):
        if not isinstance(g.get(k), dict): g[k] = {}
    if not isinstance(g.get("breaker_history"), list): g["breaker_history"] = []
    return g

def _guard_read(st):
    g = st.get("data_guard") if isinstance(st, dict) else None
    return g if isinstance(g, dict) else {}

def _record_quote(g, sym, src, as_of, run_at):
    if g is None: return
    at = _as_utc(as_of) or run_at
    with _LOCK:
        g["quotes"][sym] = {"at": _iso(at), "src": src, "run": _iso(run_at)}

def note_quote(st, sym, now):
    """Fallback for a fetcher that gives no quote time: mark this quote as fetched now."""
    g = _guard(st)
    if g is None: return
    t = _now(now); mark = _iso(t)
    with _LOCK:
        q = g["quotes"].get(sym)
        if isinstance(q, dict) and q.get("run") == mark: return    # source already gave its own time
        g["quotes"][sym] = {"at": mark, "src": "fetch", "run": mark}

def prune_quotes(st, keep):
    g = _guard_read(st); quotes = g.get("quotes") if isinstance(g.get("quotes"), dict) else None
    if not quotes: return
    with _LOCK:
        for s in list(quotes):
            if s not in keep: quotes.pop(s, None)

def price_problem(st, sym, now):
    """Why a quote cannot be used for a trade, or '' when it is fresh enough."""
    g = _guard_read(st); quotes = g.get("quotes") if isinstance(g.get("quotes"), dict) else {}
    q = quotes.get(sym) if isinstance(quotes, dict) else None
    at = _parse_ts(q.get("at")) if isinstance(q, dict) else None
    if at is None: return "no quote time for this symbol"
    t = _now(now); age = (t - at).total_seconds()
    if age < -300: return f"quote time is in the future ({q.get('at')})"
    if age > C.MAX_PRICE_AGE_MINUTES * 60:
        return f"stale price data (last quote {q.get('at')}, {int(age // 60)} min old)"
    return ""

def symbol_paused(st, sym, now):
    g = _guard_read(st); syms = g.get("symbols") if isinstance(g.get("symbols"), dict) else {}
    e = syms.get(sym) if isinstance(syms, dict) else None
    until = _parse_ts(e.get("paused_until")) if isinstance(e, dict) else None
    return bool(until and _now(now) < until)

def note_symbol_ok(st, sym):
    g = _guard(st)
    if g is None: return
    with _LOCK: g["symbols"].pop(sym, None)

def symbol_missing(st, sym, now=None):
    """True when every price source said this ticker does not exist, checked recently."""
    g = _guard_read(st); syms = g.get("symbols") if isinstance(g.get("symbols"), dict) else {}
    e = syms.get(sym) if isinstance(syms, dict) else None
    if not isinstance(e, dict) or not e.get("missing"): return False
    last = _parse_ts(e.get("last"))
    return bool(last and _now(now) < last + dt.timedelta(hours=C.MISSING_SYMBOL_RECHECK_HOURS))

def _note_symbol_missing(g, sym, now, msg=""):
    """Remember a 404 ticker so the next runs do not call every price source again."""
    if g is None: return
    with _LOCK:
        g["symbols"][sym] = {"missing": True, "last": _iso(now), "msg": str(msg)[:120]}

def note_symbol_fail(st, sym, now, msg=""):
    """Count one failed fetch. Returns True when this failure starts a new pause."""
    g = _guard(st)
    if g is None: return False
    t = _now(now); mark = _iso(t)
    with _LOCK:
        e = g["symbols"].setdefault(sym, {"fails": 0})
        e.pop("missing", None)
        e["fails"] = int(e.get("fails") or 0) + 1
        e["last"] = mark; e["msg"] = str(msg)[:120]
        if e["fails"] >= C.DATA_FAIL_LIMIT:
            prev = _parse_ts(e.get("paused_until"))
            e["paused_until"] = _iso(t + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES))
            return not (prev and prev > t)
        return False

def breaker_open(st, now=None):
    """True when repeated price fetch failures paused new trades."""
    g = _guard_read(st); e = g.get("breaker") if isinstance(g.get("breaker"), dict) else None
    until = _parse_ts(e.get("until")) if isinstance(e, dict) else None
    return bool(until and _now(now) < until)

def breaker_reason(st, now=None):
    """Why new trades are paused, or '' when the circuit breaker is closed."""
    if not breaker_open(st, now): return ""
    e = _guard_read(st).get("breaker") or {}
    return str(e.get("why") or "repeated price data failures")

def breaker_until(st, now=None):
    """When the circuit breaker ends, as UTC text, or '' when it is closed."""
    if not breaker_open(st, now): return ""
    e = _guard_read(st).get("breaker") or {}
    until = _parse_ts(e.get("until"))
    return until.strftime("%Y-%m-%d %H:%M UTC") if until else ""

def _utc_text(d):
    return d.strftime("%Y-%m-%d %H:%M UTC") if d else ""

def _breaker_hist(g):
    hist = g.get("breaker_history") if isinstance(g.get("breaker_history"), list) else []
    g["breaker_history"] = hist
    return hist

def _hist_close(g, now):
    hist = g.get("breaker_history") if isinstance(g.get("breaker_history"), list) else None
    if not hist: return
    for e in hist:
        if isinstance(e, dict) and e.get("open"):
            e["open"] = False
            e["cleared"] = _iso(now)

def _hist_trip(g, now, end, why):
    hist = _breaker_hist(g)
    active = next((e for e in reversed(hist) if isinstance(e, dict) and e.get("open")), None)
    until = _iso(end) if isinstance(end, dt.datetime) else str(end or "")
    if active is not None:
        active["until"] = until                                   # retrip in the same outage stays one entry
        active["why"] = str(why)[:200]
        return
    hist.append({"start": _iso(now), "until": until, "why": str(why)[:200], "open": True})
    del hist[:-C.DATA_BREAKER_HISTORY_KEPT]

def _hist_extend(g, rest):
    hist = g.get("breaker_history") if isinstance(g.get("breaker_history"), list) else None
    if not hist: return
    for e in reversed(hist):
        if isinstance(e, dict) and e.get("open"):
            e["until"] = _iso(rest)
            return

def breaker_history(st, limit=None):
    """Recent circuit breaker outages, oldest first. Each entry has start, until, why, open and cleared times."""
    g = _guard_read(st)
    hist = g.get("breaker_history") if isinstance(g.get("breaker_history"), list) else []
    out = [dict(e) for e in hist if isinstance(e, dict)]
    n = C.DATA_BREAKER_HISTORY_KEPT if limit is None else limit
    return out[-n:] if n else []

def sync_breaker_history(st, now=None):
    """Keep the recent-outage list in step with an open breaker, including saves from older versions."""
    if not breaker_open(st, now): return
    g = _guard(st)
    if g is None: return
    t = _now(now)
    b = g.get("breaker") if isinstance(g.get("breaker"), dict) else {}
    until = _parse_ts(b.get("until"))
    why = str(b.get("why") or "repeated price data failures")[:200]
    with _LOCK:
        _hist_trip(g, t, until, why)

def close_breaker_history(st, now=None):
    """Mark an open outage in the recent history as cleared when the pause ends by time."""
    g = _guard(st)
    if g is None: return
    t = _now(now)
    with _LOCK:
        _hist_close(g, t)

def breaker_status(st, now=None):
    """Dashboard snapshot: breaker state, reason, resume time and the recent outages (newest first)."""
    t = _now(now)
    opened = breaker_open(st, t)
    g = _guard_read(st)
    b = g.get("breaker") if isinstance(g.get("breaker"), dict) else {}
    why = breaker_reason(st, t) if opened else ""
    until = breaker_until(st, t) if opened else ""
    recent = []
    for e in breaker_history(st):
        recent.append({"start": _utc_text(_parse_ts(e.get("start"))),
                       "until": _utc_text(_parse_ts(e.get("until"))),
                       "cleared": _utc_text(_parse_ts(e.get("cleared"))),
                       "why": str(e.get("why") or "repeated price data failures")[:200],
                       "open": bool(e.get("open"))})
    if opened and not any(e["open"] for e in recent):
        recent.append({"start": _utc_text(_parse_ts(b.get("since"))) or _utc_text(t),
                       "until": until, "cleared": "", "why": why, "open": True})
    recent.reverse()
    fails = b.get("fails") if isinstance(b.get("fails"), (int, float)) and not isinstance(b.get("fails"), bool) else 0
    return {"open": opened, "state": "open" if opened else "closed", "reason": why, "until": until,
            "since": _utc_text(_parse_ts(b.get("since"))) if opened else "",
            "fails": int(fails), "recent": recent[:C.DATA_BREAKER_HISTORY_KEPT]}

def _breaker_success(g, now):
    if g is None: return
    with _LOCK:
        e = g.get("breaker") if isinstance(g.get("breaker"), dict) else {}
        until = _parse_ts(e.get("until"))
        if not (until and until > now):
            g["breaker"] = {}
            _hist_close(g, now)

def _breaker_fail(g, now, sym, msg):
    """Count one failed price fetch. Opens the breaker after too many in a row."""
    if g is None: return
    with _LOCK:
        e = g.get("breaker") if isinstance(g.get("breaker"), dict) else {}
        until = _parse_ts(e.get("until"))
        if until and until > now: return                         # already paused: keep the end time
        n = int(e.get("fails") or 0) + 1
        since = e.get("since") if isinstance(e.get("since"), str) else _iso(now)
        reason = f"{n} price fetches failed in a row ({sym}: {str(msg)[:80]})"
        e = {"fails": n, "since": since, "last": _iso(now), "why": reason}
        if n >= C.DATA_BREAKER_FAILURES:
            end = now + dt.timedelta(minutes=max(C.DATA_BREAKER_PAUSE_MINUTES, C.DATA_PAUSE_MINUTES))
            for src in (g.get("sources") or {}).values():       # never resume trading before the paused sources do
                rest = _parse_ts(src.get("paused_until")) if isinstance(src, dict) else None
                if rest and rest > end: end = rest
            e["until"] = _iso(end)
            _hist_trip(g, now, end, reason)
        g["breaker"] = e

def _source_paused(g, name, now):
    if g is None: return False
    e = g["sources"].get(name)
    until = _parse_ts(e.get("paused_until")) if isinstance(e, dict) else None
    return bool(until and now < until)

def _source_ok(g, name):
    if g is None: return
    with _LOCK: g["sources"].pop(name, None)

def _source_fail(g, name, now, msg=""):
    if g is None: return
    with _LOCK:
        e = g["sources"].setdefault(name, {"fails": 0})
        e["fails"] = int(e.get("fails") or 0) + 1
        e["last"] = _iso(now); e["msg"] = str(msg)[:120]
        if e["fails"] >= C.DATA_FAIL_LIMIT:
            rest = now + dt.timedelta(minutes=C.DATA_PAUSE_MINUTES)
            e["paused_until"] = _iso(rest)
            b = g.get("breaker") if isinstance(g.get("breaker"), dict) else None
            buntil = _parse_ts(b.get("until")) if isinstance(b, dict) else None
            if buntil and buntil > now and rest > buntil:
                b["until"] = _iso(rest)                           # keep the breaker open while the source rests
                _hist_extend(g, rest)

def _missing_symbol(e):
    """A bad or delisted symbol is not a data-source outage."""
    if getattr(getattr(e, "response", None), "status_code", None) in (400, 404): return True
    name = type(e).__name__.lower()
    return "missing" in name or "notfound" in name or "not_found" in name

def _bar_time(v):
    try: v = v.to_pydatetime()
    except Exception: pass
    return _as_utc(v) if isinstance(v, dt.datetime) else None

def _yf(sym, period):
    import yfinance as yf
    t = yf.Ticker(sym)
    df = t.history(period=period, auto_adjust=True).dropna(subset=["Close"])
    rows = [(float(c), float(v)) for c, v in zip(df["Close"], df["Volume"])]
    at = _bar_time(df.index[-1]) if len(df) else None
    if period != "max" and rows:
        try:
            q = t.history(period="1d", interval="5m", prepost=True).dropna(subset=["Close"])
            if len(q):
                fresh = with_latest(rows, float(q["Close"].iloc[-1]))
                if fresh is not rows:
                    rows = fresh; at = _bar_time(q.index[-1]) or at
        except Exception:
            pass
    _LOCAL.as_of = at
    return rows

def _yahoo_direct(sym, period):
    """Backup 1: Yahoo's chart web address called directly (does not use the yfinance library)."""
    import requests
    from urllib.parse import quote
    last = None
    for host in ("query1", "query2"):
        try:
            r = requests.get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{quote(sym)}?range={'max' if period == 'max' else '1y'}&interval=1d",
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            r.raise_for_status()
            res = r.json()["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            meta = res.get("meta") or {}
            stamp = meta.get("regularMarketTime") or meta.get("postMarketTime")
            if not isinstance(stamp, (int, float)):
                stamps = res.get("timestamp") or []
                stamp = next((x for x in reversed(stamps) if isinstance(x, (int, float))), None)
            try:
                _LOCAL.as_of = dt.datetime.fromtimestamp(float(stamp), dt.timezone.utc).replace(tzinfo=None) if stamp else None
            except (TypeError, ValueError, OSError, OverflowError):
                _LOCAL.as_of = None
            return [(float(c), float(v or 0)) for c, v in zip(q["close"], q["volume"]) if c is not None]
        except Exception as e:
            last = e
    raise last

def _yahoo_quote(sym):
    """Latest price only: one small Yahoo chart call with today's 5-minute bars (all asset kinds)."""
    import requests
    from urllib.parse import quote
    last = None
    for host in ("query1", "query2"):
        try:
            r = requests.get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{quote(sym)}?range=1d&interval=5m&includePrePost=true",
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            r.raise_for_status()
            res = r.json()["chart"]["result"][0]
            meta = res.get("meta") or {}
            q = (res.get("indicators", {}).get("quote") or [{}])[0]
            closes = [c for c in (q.get("close") or []) if isinstance(c, (int, float)) and c > 0]
            pairs = [(t, c) for t, c in zip(res.get("timestamp") or [], q.get("close") or [])
                     if isinstance(t, (int, float)) and isinstance(c, (int, float)) and c > 0]
            last_ts, last_close = max(pairs, key=lambda x: x[0]) if pairs else (None, closes[-1] if closes else None)
            price = meta.get("regularMarketPrice")
            if not isinstance(price, (int, float)) or price <= 0:
                price = meta.get("postMarketPrice")
            stamp = meta.get("regularMarketTime") or meta.get("postMarketTime")
            if last_close and (not isinstance(stamp, (int, float)) or (last_ts or 0) > stamp):
                price, stamp = last_close, last_ts                # newer pre/post-market 5-minute bar
            if not isinstance(price, (int, float)) or price <= 0:
                price = last_close
            if not isinstance(stamp, (int, float)):
                stamp = last_ts
            if not isinstance(price, (int, float)) or price <= 0:
                raise RuntimeError("no latest price in Yahoo reply")
            try:
                _LOCAL.as_of = dt.datetime.fromtimestamp(float(stamp), dt.timezone.utc).replace(tzinfo=None) if stamp else None
            except (TypeError, ValueError, OSError, OverflowError):
                _LOCAL.as_of = None
            vol = meta.get("regularMarketVolume")
            vol = float(vol) if isinstance(vol, (int, float)) and not isinstance(vol, bool) else 0.0
            return (float(price), vol)
        except Exception as e:
            last = e
    raise last

def _yf_latest(sym):
    """Fallback latest price: yfinance for one day only (not a full history download)."""
    import yfinance as yf
    df = yf.Ticker(sym).history(period="1d", interval="5m", prepost=True).dropna(subset=["Close"])
    if df.empty: raise RuntimeError("no latest price from yfinance")
    _LOCAL.as_of = _bar_time(df.index[-1])
    try:
        vol = df["Volume"].iloc[-1]
        vol = float(vol) if vol == vol else 0.0
    except (TypeError, ValueError):
        vol = 0.0
    return (float(df["Close"].iloc[-1]), vol)

def latest(sym, state=None, now=None):
    """Fetch only the latest price for one ticker. Returns [(close, volume)].
    Uses the fast Yahoo chart call first, then one-day yfinance as a backup. Records quote time and source health."""
    tnow = _now(now); g = _guard(state)
    if not valid_symbol(sym):
        raise SymbolProblem(f"invalid ticker symbol: {str(sym)[:20]}")
    if symbol_missing(state, sym, tnow):
        raise SymbolProblem(f"unknown ticker symbol: {sym} (checked recently)")
    errs, all_missing = [], True
    for name, fn in (("yahoo_direct", _yahoo_quote), ("yfinance", _yf_latest)):
        if _source_paused(g, name, tnow):
            errs.append(f"{name}: paused"); all_missing = False
            continue
        _LOCAL.as_of = None
        try:
            row = fn(sym)
            if row and row[0] > 0:
                STATS["quotes"] = STATS.get("quotes", 0) + 1
                _source_ok(g, name)
                _breaker_success(g, tnow)
                _record_quote(g, sym, name, getattr(_LOCAL, "as_of", None), tnow)
                return [(float(row[0]), float(row[1] or 0))]
            all_missing = False
        except Exception as e:
            errs.append(f"{name}: {str(e)[:60]}")
            if not _missing_symbol(e):
                all_missing = False
                _source_fail(g, name, tnow, str(e))
    if all_missing:
        _note_symbol_missing(g, sym, tnow, "; ".join(errs))
        raise SymbolProblem(f"unknown ticker symbol: {sym} (not found)")
    STATS["failed"] = STATS.get("failed", 0) + 1
    _breaker_fail(g, tnow, sym, "; ".join(errs))
    raise RuntimeError("latest price failed (" + "; ".join(errs) + ")")

def _stooq(sym, period):
    """Backup 2: Stooq's free daily price files (US stocks and ETFs only)."""
    import requests
    if sym.endswith("=F") or "-USD" in sym or sym.startswith("^"): return []
    r = requests.get(f"https://stooq.com/q/d/l/?s={sym.lower().replace('-', '.')}.us&i=d", timeout=20)
    r.raise_for_status()
    rows, at = [], None
    for line in r.text.splitlines()[1:]:
        p = line.split(",")
        if len(p) >= 6:
            try:
                rows.append((float(p[4]), float(p[5])))
                d = dt.date.fromisoformat(p[0].strip()[:10])
                at = dt.datetime(d.year, d.month, d.day)
            except ValueError: continue
    _LOCAL.as_of = at
    return rows if period == "max" else rows[-260:]

def _stockanalysis(sym, period):
    """Backup 3: StockAnalysis.com free daily history for US stocks and ETFs (no key needed)."""
    import requests
    if sym.startswith("^") or sym.endswith("=F") or "-USD" in sym: return []      # stocks and ETFs only
    name = sym.replace("-", ".").lower()                  # BRK-B is listed as BRK.B there
    rng = "5Y" if period == "max" else "1Y"
    last = None
    for kind in ("s", "e"):                               # stocks use /s/, ETFs use /e/
        try:
            r = requests.get(f"https://stockanalysis.com/api/symbol/{kind}/{name}/history?range={rng}",
                             headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"}, timeout=20)
            r.raise_for_status()
            body = r.json()
            data = body.get("data") if isinstance(body, dict) else None
            if isinstance(data, dict): data = data.get("data")
            if not isinstance(data, list): raise RuntimeError("bad reply from StockAnalysis")
            rows, newest = [], None
            for x in reversed(data):
                if not isinstance(x, dict): continue
                try:
                    close = float(x["c"])
                    day = dt.date.fromisoformat(str(x.get("t", ""))[:10])
                    vol = float(x.get("v") or 0)
                except (KeyError, TypeError, ValueError): continue
                newest = day if newest is None or day > newest else newest
                rows.append((close, vol))
            if rows:
                # No intraday timestamp from this source. A bar from today is usable now; an older bar is stale.
                today = _now().date()
                _LOCAL.as_of = None if newest == today else dt.datetime(newest.year, newest.month, newest.day)
                return rows if period == "max" else rows[-260:]
            last = RuntimeError("empty reply from StockAnalysis")
        except Exception as e:
            last = e
            if getattr(getattr(e, "response", None), "status_code", None) != 404: break
    raise last if last else RuntimeError("no data from StockAnalysis")

def history(sym, period="max", state=None, now=None):
    """Returns list of (close, volume). Tries yfinance, Yahoo directly, Stooq and StockAnalysis,
    so one source going down doesn't blind Roman. Bad or missing tickers are rejected before any call.
    With state and now it records quote times, pauses failing sources, skips known 404 tickers and
    pauses new trades after repeated data failures. period="quote" fetches only the latest price."""
    if period == "quote":
        return latest(sym, state=state, now=now)
    tnow = _now(now); g = _guard(state)
    if not valid_symbol(sym):
        raise SymbolProblem(f"invalid ticker symbol: {str(sym)[:20]}")
    if symbol_missing(state, sym, tnow):
        raise SymbolProblem(f"unknown ticker symbol: {sym} (checked recently)")
    errs, all_missing = [], True
    for name, fn in (("yfinance", _yf), ("yahoo_direct", _yahoo_direct), ("stooq", _stooq), ("stockanalysis", _stockanalysis)):
        if _source_paused(g, name, tnow):
            errs.append(f"{name}: paused"); all_missing = False
            continue
        _LOCAL.as_of = None
        try:
            rows = fn(sym, period)
            if rows and len(rows) >= 5:
                STATS[name] += 1
                _source_ok(g, name)
                _breaker_success(g, tnow)
                if period != "max":
                    _record_quote(g, sym, name, getattr(_LOCAL, "as_of", None), tnow)
                return rows
            all_missing = False                              # empty answer counts as down, not as a missing ticker
        except Exception as e:
            errs.append(f"{name}: {str(e)[:60]}")
            if not _missing_symbol(e):
                all_missing = False
                _source_fail(g, name, tnow, str(e))
    if all_missing:
        _note_symbol_missing(g, sym, tnow, "; ".join(errs))
        raise SymbolProblem(f"unknown ticker symbol: {sym} (not found)")
    STATS["failed"] += 1
    _breaker_fail(g, tnow, sym, "; ".join(errs))
    raise RuntimeError("all data sources failed (" + "; ".join(errs) + ")")

def fetcher(st, now=None):
    """Bind fetch(sym, period) to a state so quote times and source pauses are saved with it.
    period="quote" fetches only the latest price; other periods fetch daily history."""
    fixed = _now(now) if now is not None else None
    def fetch(sym, period="max"):
        return history(sym, period, state=st, now=fixed)
    return fetch

def _yahoo_actions(sym):
    """Recent stock splits and cash dividends from Yahoo's chart events (one small call)."""
    import requests
    from urllib.parse import quote
    last = None
    for host in ("query1", "query2"):
        try:
            r = requests.get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{quote(sym)}?range=1y&interval=1d&events=div%2Csplit",
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            r.raise_for_status()
            res = r.json()["chart"]["result"][0]
            return CORP.yahoo_events(res.get("events"))
        except Exception as e:
            last = e
    raise last

def _yf_actions(sym):
    """Backup split and dividend list from yfinance."""
    import yfinance as yf
    return CORP.yf_events(yf.Ticker(sym).actions)

def actions(sym):
    """Recent stock splits and cash dividends for one ticker, oldest first. Returns [] when none are known."""
    if not valid_symbol(sym): return []
    last = None
    for fn in (_yahoo_actions, _yf_actions):
        try:
            evs = fn(sym)
            if isinstance(evs, list): return evs
        except Exception as e:
            last = e
    if last: raise last
    return []

def news(sym, limit=10):
    import requests
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={sym}&region=US&lang=en-US"
    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        root = ET.fromstring(r.content)
        return [i.findtext("title") or "" for i in root.iter("item")][:limit]
    except Exception:
        return []
GOOD = ("beat", "surge", "record", "growth", "upgrade", "profit", "gain", "strong", "wins", "expands")
BAD = ("miss", "plunge", "lawsuit", "probe", "downgrade", "loss", "strike", "recall", "fraud", "resigns", "cuts")
def headline_score(titles):
    s = 0
    for t in titles:
        t = t.lower()
        s += sum(w in t for w in GOOD) - sum(w in t for w in BAD)
    return s

def holdings(etf):
    """Top holdings of a group (sector ETF) as {symbol: weight}. Empty dict if Yahoo says no."""
    try:
        import yfinance as yf
        fd = yf.Ticker(etf).funds_data
        df = fd.top_holdings if fd is not None else None
        if df is None or getattr(df, "empty", True): return {}
        out = {}
        for i, r in df.iterrows():
            v = r.get("Holding Percent")
            if isinstance(v, dict): v = v.get("raw", 0)      # newer yfinance can wrap numbers as {raw, fmt}
            out[str(i)] = float(v)
        return out
    except Exception:
        return {}

def screener(name="most_actives", n=25):
    """Yahoo's own market-wide lists (most active, day gainers...). Empty list if unavailable."""
    try:
        import yfinance as yf
        res = yf.screen(name, count=n)
        return [q["symbol"] for q in res.get("quotes", []) if q.get("symbol", "").isalpha()]
    except Exception:
        return []

def institutional_change(sym):
    """Sum of the % change in big institutions' positions (whales buying > 0, selling < 0)."""
    try:
        import yfinance as yf
        df = yf.Ticker(sym).institutional_holders
        if df is None or getattr(df, "empty", True) or "pctChange" not in df: return 0.0
        return float(df["pctChange"].dropna().sum())
    except Exception:
        return 0.0

def person_news(query, limit=15):
    """Last 3 days of Google News headlines about a person (free RSS, public news only)."""
    import requests
    from urllib.parse import quote
    url = f"https://news.google.com/rss/search?q={quote(query)}+when:3d&hl=en-US&gl=US&ceid=US:en"
    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        return [i.findtext("title") or "" for i in ET.fromstring(r.content).iter("item")][:limit]
    except Exception:
        return []

def insider_net(sym):
    """Net direction of recent public insider filings (Form 4) via Yahoo: >0 insiders buying, <0 selling."""
    try:
        import yfinance as yf
        df = yf.Ticker(sym).insider_transactions
        if df is None or getattr(df, "empty", True): return 0.0
        tot = 0.0
        for _, r in df.head(20).iterrows():
            t = str(r.get("Text", "")).lower() + str(r.get("Transaction", "")).lower()
            sh = float(r.get("Shares", 0) or 0)
            tot += sh if "purchase" in t or "buy" in t else -sh if "sale" in t or "sell" in t else 0
        return tot
    except Exception:
        return 0.0
