import json, os, random, datetime as dt
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo
from . import traders as T, config as C, exits as XT, agents as A, data as D, signals as S, learn as L, discovery as X, people as P, llm as LLM, chat as CH, telegram as TG, scorecard as SC, journal as J, risk as RK, controls as CTL, audit as AUD, corporate as CORP
from .ideas import add_idea
from .universe import UNIVERSE, all_symbols

STATE = os.path.join(os.path.dirname(__file__), "..", "docs", "state.json")

def new_state():
    return {"cash": C.START_CASH, "start": C.START_CASH, "positions": {}, "trades": [], "log": [],
            "dead": False, "bt": {}, "charts": {}, "peak": C.START_CASH, "equity_curve": [], "updated": None,
            "watch": {}, "groups": [], "climate": {}, "discovery_date": None,
            "learn": {}, "learn_total": 0, "experiment": {}, "shadow": [],
            "people": {"pending": [], "track": {}, "seen": [], "scan_at": None},
            "brain": LLM.new_brain(), "lessons": "", "lessons_date": None, "tg_offset": 0,
            "signals": {}, "quant": {}, "ideas": [], "ideas_date": None, "heavy_at": None, "people_extra": {}, "people_date": None,
            "lifetime": {"since": None, "closed": 0, "wins": 0, "pnl": 0.0, "win_sum": 0.0, "loss_sum": 0.0, "dividends": 0.0, "by_sym": {}, "exits": {}, "by_model": {}}, "equity_daily": [], "day_start": {},
            "topic_watch": {}, "topics": [], "topics_date": None, "proposals": [], "proposals_date": None, "proposal_seq": 0,
            "desk": {"record": {}, "talk": []}, "errors": [], "data_health": {}, "alerts": [], "alert_channels": {}, "data_guard": {"sources": {}, "symbols": {}, "quotes": {}, "breaker": {}, "breaker_alert": {}, "breaker_history": []}, "price_history": {"date": None, "rows": {}}, "corporate": {"events": {}, "checked": {}}, "dividends": [], "ai_alert": {}, "bot_username": None, "seen_release": None, "daily": {}, "scorecard": {}, "journal": [], "ai_calls": [], "weekly": {}, "journal_summary": {}, "paused": False, "paused_at": None, "exit_rules": {}, "audit": {}}

def load():
    """A missing file = first ever run (start fresh). A file that exists but can't be read is NEVER replaced
    with a fresh $100,000 Roman (that would wipe his history and bring a dead Roman back): the run stops instead."""
    base = new_state()
    if not os.path.exists(STATE): return base
    try:
        with open(STATE) as f: saved = json.load(f)
    except Exception as e:
        raise RuntimeError(f"Roman's save file exists but could not be read ({e}). Stopping so nothing is wiped.")
    if not isinstance(saved, dict): raise RuntimeError("Roman's save file is not a valid save. Stopping so nothing is wiped.")
    _backfill_win_sums(saved)
    return _merge(base, saved)

def _backfill_win_sums(saved):
    """Old saves kept win/loss counts but not the dollar sums. Rebuild them once from the closed trades still on file."""
    lt = saved.get("lifetime")
    closed = lt.get("closed") if isinstance(lt, dict) else 0
    if not isinstance(closed, (int, float)) or closed <= 0 or "win_sum" in lt: return
    trades = saved.get("trades")
    sells = [t.get("pnl") for t in (trades if isinstance(trades, list) else [])
             if isinstance(t, dict) and t.get("side") == "SELL" and isinstance(t.get("pnl"), (int, float))]
    lt["win_sum"] = round(sum(p for p in sells if p > 0), 2)
    lt["loss_sum"] = round(sum(p for p in sells if p <= 0), 2)

def _merge(base, saved):
    """Fill in any new keys added by an update, even inside a partial old sub-section (e.g. lifetime, people)."""
    for k, v in saved.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = _merge(dict(base[k]), v)
        else:
            base[k] = v
    return base

def save(st):
    tmp = STATE + ".tmp"          # write to a temp file first, so a crash can't leave half a save behind
    with open(tmp, "w") as f: json.dump(st, f)
    os.replace(tmp, STATE)

ALERT_LOG_KEPT = C.ALERT_LOG_KEPT
_ACTIVE_ALERT_STATE = None
_ACTIVE_ALERT_NOW = None
LAST_ALERT = {}                   # last alert delivery record, even when no state is attached

def alert_channels():
    """Which alert channels are configured right now: Telegram needs bot token and chat id; ntfy needs a topic."""
    tok, owner = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    return {"telegram": bool(tok and owner), "ntfy": bool(C.NTFY_TOPIC)}

def _alert_stamp(now=None):
    if isinstance(now, dt.datetime):
        d = now
    elif isinstance(now, str):
        try: d = dt.datetime.fromisoformat(now.strip().replace("Z", "+00:00"))
        except ValueError: d = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    else:
        d = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    if d.tzinfo is not None: d = d.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return d.isoformat(timespec="minutes")

def _log_alert(st, rec):
    global LAST_ALERT
    LAST_ALERT = rec
    if not isinstance(st, dict): return
    rows = st.get("alerts")
    if not isinstance(rows, list): rows = []; st["alerts"] = rows
    rows.append(rec)
    del rows[:-ALERT_LOG_KEPT]
    st["alert_channels"] = alert_channels()

def notify(msg, important=False, state=None, now=None):
    """Print and send on every configured channel, and record what each channel did.
    Returns True if at least one channel took it, False if a send was tried and none succeeded
    (including when no channel is configured: it warns and returns False), and None if quiet mode skipped it."""
    print("NOTIFY:", msg)
    if not important and C.NOTIFY != "all": return None      # quiet mode: Roman doesn't talk unless it matters
    tok, owner = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    chans = alert_channels()
    tg_on, ntfy_on = chans["telegram"], chans["ntfy"]
    target = state if isinstance(state, dict) else (_ACTIVE_ALERT_STATE if isinstance(_ACTIVE_ALERT_STATE, dict) else None)
    stamp = _alert_stamp(now if now is not None else _ACTIVE_ALERT_NOW)
    text = str(msg)
    if not (tg_on or ntfy_on):
        warning = ("WARNING: no alert channel is configured. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID, "
                   "or NTFY_TOPIC. Alert not sent: " + text)
        print(warning)
        _log_alert(target, {"t": stamp, "at": stamp, "msg": text[:300], "message": text[:300], "important": bool(important),
                            "sent": False, "status": "no_channel",
                            "channels": {"telegram": "not configured", "ntfy": "not configured"},
                            "delivered": {"telegram": False, "ntfy": False}, "warn": warning[:300]})
        return False
    tg_sent = False
    if tg_on:
        try: tg_sent = TG.send(tok, owner, "Roman: " + text) is not False
        except Exception as e: print("notify failed: telegram", e)
    ntfy_sent = False
    if ntfy_on:
        try:
            import requests
            r = requests.post(f"https://ntfy.sh/{C.NTFY_TOPIC}", data=text.encode(), headers={"Title": "Roman"}, timeout=10)
            if r.status_code < 400: ntfy_sent = True
            else: print("notify failed: ntfy answered", r.status_code)
        except Exception as e:
            print("notify failed", e)
    sent = tg_sent or ntfy_sent
    channels = {"telegram": ("sent" if tg_sent else "failed") if tg_on else "not configured",
                "ntfy": ("sent" if ntfy_sent else "failed") if ntfy_on else "not configured"}
    _log_alert(target, {"t": stamp, "at": stamp, "msg": text[:300], "message": text[:300], "important": bool(important),
                        "sent": bool(sent), "status": "sent" if sent else "failed", "channels": channels,
                        "delivered": {"telegram": bool(tg_sent), "ntfy": bool(ntfy_sent)}})
    return sent

def _notify_for(st, msg, important=False, now=None):
    """Call notify() with state attached so the per-channel delivery record goes into st["alerts"]."""
    global _ACTIVE_ALERT_STATE, _ACTIVE_ALERT_NOW
    old_s, old_n = _ACTIVE_ALERT_STATE, _ACTIVE_ALERT_NOW
    _ACTIVE_ALERT_STATE, _ACTIVE_ALERT_NOW = (st if isinstance(st, dict) else old_s), now
    try:
        return notify(msg, important=important)
    finally:
        _ACTIVE_ALERT_STATE, _ACTIVE_ALERT_NOW = old_s, old_n

def _alert_breaker(st, now=None):
    """Tell the owner once when the data circuit breaker trips and once when it clears.
    Trip alerts say why trading paused and when it will resume. Failed sends are retried next heartbeat."""
    if not isinstance(st, dict): return
    t = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    ts = t.isoformat(timespec="minutes")
    g = st.setdefault("data_guard", {})
    if not isinstance(g, dict): g = {}; st["data_guard"] = g
    info = g.get("breaker_alert") if isinstance(g.get("breaker_alert"), dict) else {}
    was_open = bool(info.get("open"))
    if D.breaker_open(st, t):
        D.sync_breaker_history(st, t)
        until, why = D.breaker_until(st, t), D.breaker_reason(st, t)
        if was_open:                                                     # same outage: keep the one trip alert
            if info.get("until") != until or info.get("why") != why:
                info.update({"until": until, "why": why})
                g["breaker_alert"] = info
            return
        msg = f"Trading paused by the data circuit breaker until {until}. Why: {why}."
        try: res = _notify_for(st, msg, important=True, now=t)
        except Exception as e: print("breaker alert failed:", e); res = False
        if res is not False:
            g["breaker_alert"] = {"open": True, "until": until, "why": why, "at": ts}
        return
    D.close_breaker_history(st, t)
    if was_open:
        until = str(info.get("until") or "unknown time")
        why = str(info.get("why") or "repeated price data failures")
        msg = f"Data circuit breaker cleared. Trading can resume now (it was paused until {until} because {why})."
        try: res = _notify_for(st, msg, important=True, now=t)
        except Exception as e: print("breaker alert failed:", e); res = False
        if res is not False:
            info.update({"open": False, "cleared": ts})
            g["breaker_alert"] = info

def _alert_ai(st, now=None):
    """Tell the owner once when no AI route can answer, with why and when it may return, and once when it recovers.
    Failed sends are retried next heartbeat. A long outage keeps one trip alert and updates its stored end time."""
    if not isinstance(st, dict): return
    t = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    ts = t.isoformat(timespec="minutes")
    info = st.get("ai_alert") if isinstance(st.get("ai_alert"), dict) else {}
    was_open = bool(info.get("open"))
    av = LLM.availability(st, t)
    if av.get("configured") and not av.get("ok"):
        why = str(av.get("why") or "all AI routes are unavailable")[:300]
        until = str(av.get("until") or "the next check")
        if was_open:
            if info.get("until") != until or info.get("why") != why:
                info.update({"until": until, "why": why})
                st["ai_alert"] = info
            return
        msg = f"Roman's AI brain is unavailable until {until}. Why: {why}."
        try: res = _notify_for(st, msg, important=True, now=t)
        except Exception as e: print("AI alert failed:", e); res = False
        if res is not False:
            st["ai_alert"] = {"open": True, "until": until, "why": why, "at": ts}
        return
    if was_open and av.get("ok"):
        until = str(info.get("until") or "an unknown time")
        why = str(info.get("why") or "all AI routes were unavailable")
        msg = f"Roman's AI brain is back. It was unavailable until {until} because {why}."
        try: res = _notify_for(st, msg, important=True, now=t)
        except Exception as e: print("AI alert failed:", e); res = False
        if res is not False:
            info.update({"open": False, "cleared": ts})
            st["ai_alert"] = info

# NYSE full-day holidays and 1pm early closes (from NYSE's published calendar). Add 2029 before it starts.
HOLIDAYS = {dt.date.fromisoformat(d) for d in (
    "2026-12-25 2027-01-01 2027-01-18 2027-02-15 2027-03-26 2027-05-31 2027-06-18 2027-07-05 2027-09-06 2027-11-25 2027-12-24 "
    "2028-01-17 2028-02-21 2028-04-14 2028-05-29 2028-06-19 2028-07-04 2028-09-04 2028-11-23 2028-12-25").split()}
EARLY_CLOSES = {dt.date.fromisoformat(d) for d in "2026-12-24 2027-11-26 2028-07-03 2028-11-24".split()}

def market_open(now):
    """US stocks, New York time (handles summer/winter). `now` is UTC.
    23x5: Sunday 9pm -> Friday 8pm, with a pause 8-9pm Monday-Thursday. 'regular': 9:30am-4pm Mon-Fri."""
    et = now.replace(tzinfo=dt.timezone.utc).astimezone(ZoneInfo("America/New_York"))
    wd, m = et.weekday(), et.hour * 60 + et.minute
    day, early = et.date(), et.date() in EARLY_CLOSES
    if C.STOCK_HOURS == "regular":
        return day not in HOLIDAYS and wd < 5 and 9 * 60 + 30 <= m < (13 if early else 16) * 60
    # overnight trading: nothing from the evening before a holiday until 9pm on the holiday itself
    if day in HOLIDAYS and not (m >= 21 * 60 and wd != 4): return False
    if m >= 20 * 60 and day + dt.timedelta(days=1) in HOLIDAYS: return False
    if early and 17 * 60 <= m < 21 * 60: return False
    if wd == 6: return m >= 21 * 60                       # Sunday: opens 9pm
    if wd <= 3: return not (20 * 60 <= m < 21 * 60)       # Mon-Thu: nightly 8-9pm pause
    if wd == 4: return m < 20 * 60                        # Friday: closes 8pm
    return False                                          # Saturday

def trading_allowed(sym, now):
    kind = UNIVERSE.get(sym, ("stock",))[0]
    if kind == "crypto": return True
    if kind == "future":
        et = now.replace(tzinfo=dt.timezone.utc).astimezone(ZoneInfo("America/New_York"))
        return et.weekday() < 5 and et.date() not in HOLIDAYS
    return market_open(now)

def log(st, msg):
    st["log"] = [str(x)[:700] for x in (st["log"] + [msg])[-40:]]

def err(st, ts, where, msg):
    """Error log shown on the dashboard. The same problem repeating is counted instead of filling the list."""
    msg = str(msg)[:200]
    e = st["errors"]
    old = next((x for x in e if x["w"] == where and x["m"] == msg), None)
    if old:
        e.remove(old); old["n"] += 1; old["t"] = ts; e.append(old)
    else:
        e.append({"t": ts, "w": where, "m": msg, "n": 1})
    st["errors"] = e[-60:]

def check_account(st, ts, notify_fn=None):
    """Heartbeat account check: cash, positions, trade count and lifetime totals must agree.
    Records the result in st["audit"] and sends one important alert when a problem is new or changes."""
    try:
        problems = AUD.check(st)
    except Exception as e:
        problems = [f"account check failed: {e}"]
    prev = st.get("audit") if isinstance(st.get("audit"), dict) else {}
    same = prev.get("ok") is False and prev.get("problems") == problems
    st["audit"] = {"at": ts, "ok": not problems, "problems": problems}
    if problems:
        msg = "Account check failed: " + "; ".join(problems)
        err(st, ts, "account check", msg)
        if not same:
            if notify_fn: notify_fn(msg[:700], important=True)
            else: _notify_for(st, msg[:700], important=True, now=ts)
    return problems

def merge_topic_watch(st):
    for k, v in st["topic_watch"].items(): st["watch"].setdefault(k, v)

def to_fetch(st):
    s = set(all_symbols()) | set(X.MACRO) | set(X.SECTOR_ETFS)
    for k, w in st["watch"].items():
        s.add(k); s.update(w["peers"])
    return sorted(s)

def fetch_many(fetch, syms, period, workers=8):
    """Downloads many symbols at once (8 at a time) so a run stays fast however many stocks Roman is watching."""
    def one(s):
        try: return s, fetch(s, period), None
        except Exception as e: return s, None, e
    out, errs = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for s, r, e in ex.map(one, list(syms)):
            if e is not None: errs[s] = e
            elif r: out[s] = r
    return out, errs

def exit_reason(r, days):
    """The old fixed 8% / 16% rule. Still used for any trade that has no planned levels."""
    return "stop loss" if r <= -C.STOP_LOSS else "take profit" if r >= C.TAKE_PROFIT else "time exit" if days >= C.MAX_HOLD_DAYS else None

def manage_shadows(st, live, now):
    """Tails trades: no money, but Roman still watches how they would have ended and learns from them."""
    keep = []
    for s in st["shadow"]:
        h = live.get(s["sym"])
        if not h or D.price_problem(st, s["sym"], now): keep.append(s); continue
        r = h[-1][0] / s["entry"] - 1
        if XT.check(s, h[-1][0], (now - dt.datetime.fromisoformat(s["opened"])).days):
            net = r - 2 * C.FEE
            L.update(st, s["feats"], net > 0, "shadow", net)
            T.score(st, s.get("votes"), net > 0)
        else:
            keep.append(s)
    st["shadow"] = keep

NY = ZoneInfo("America/New_York")
def to_et(ts):
    """ts: naive-UTC datetime or ISO string -> New York datetime."""
    d = ts if isinstance(ts, dt.datetime) else dt.datetime.fromisoformat(ts)
    return d.replace(tzinfo=dt.timezone.utc).astimezone(NY)

def record_close(st, sym, pnl, ts, p=None, why=None):
    """Lifetime memory: totals and per-stock track record are kept forever (the trade list itself is trimmed).
    Also keeps score of which kind of stop/target works for which kind of trade (shown on the dashboard)."""
    lt = st["lifetime"]
    lt["closed"] += 1; lt["wins"] += int(pnl > 0); lt["pnl"] = round(lt["pnl"] + pnl, 2)
    if pnl > 0: lt["win_sum"] = round(lt.setdefault("win_sum", 0.0) + pnl, 2)
    else: lt["loss_sum"] = round(lt.setdefault("loss_sum", 0.0) + pnl, 2)
    if p and p.get("kind") and why:
        e = lt.setdefault("exits", {}).setdefault(f"{p['kind']}|{p.get('style', 'standard')}",
                                                   {"n": 0, "w": 0, "pnl": 0.0, "stop": 0, "be": 0, "trail": 0, "tp": 0, "time": 0})
        e["n"] += 1; e["w"] += int(pnl > 0); e["pnl"] = round(e["pnl"] + pnl, 2)
        key = {"stop loss": "stop", "breakeven stop": "be", "trailing stop": "trail", "take profit": "tp"}.get(why, "time")
        e[key] = e.get(key, 0) + 1
    b = lt["by_sym"].setdefault(sym, {"n": 0, "w": 0, "pnl": 0.0})
    b["n"] += 1; b["w"] += int(pnl > 0); b["pnl"] = round(b["pnl"] + pnl, 2)

def memory_mult(st, sym):
    """What Roman remembers about this exact stock: a poor record with him means smaller bets."""
    b = st["lifetime"]["by_sym"].get(sym)
    return (0.6, f"poor record with {sym} ({b['w']}/{b['n']} won)") if b and b["n"] >= 5 and b["w"] / b["n"] < 0.3 else (1.0, "")

def vol_scale(q):
    return max(0.3, min(1.0, C.TARGET_VOL / max(q["vol"], 0.05))) if q else 1.0

def block_reason(c):
    """Why a stock can never be the daily trade. Empty text = allowed. Everything else (weak trend, nervous market) only makes the bet smaller."""
    if c.get("stale"): return "stale price data"
    r2 = c["r2"]
    if not r2.get("liquid"): return "too thinly traded"
    if r2.get("whale") == "out": return "a whale is selling"
    if r2.get("people") == "out": return "a proven person is selling"
    return ""

def explore_ok(c):
    return not block_reason(c)

def make_bt(full, today, sym):
    c, v = [x[0] for x in full], [x[1] for x in full]
    rets = XT.replay(sym, c, v)
    sample = [round(r, 4) for r in rets[::max(1, len(rets) // 40)][:40]]      # small, evenly spread sample of past trades
    return {"v": 2, "date": today, "stats": S.backtest_stats(rets), "rets": sample, "years": round(len(full) / 252, 1)}

def step(st, fetch, now, rng, titles_fn=lambda s: [], holdings_fn=lambda e: {}, screener_fn=lambda n: [], inst_fn=lambda s: 0.0, person_news_fn=lambda q: [], insider_fn=lambda s: 0.0, ask_fn=None, actions_fn=None):
    """One 5-minute heartbeat. `fetch(sym, period)` returns [(close, volume)]."""
    if st["dead"]: return st
    ts = now.isoformat(timespec="minutes")
    today = now.date().isoformat()
    merge_topic_watch(st)
    raw_fetch, paused_events, used_cache = fetch, [], set()
    hist_cache = st.get("price_history")
    if not isinstance(hist_cache, dict) or hist_cache.get("date") != today or not isinstance(hist_cache.get("rows"), dict):
        hist_cache = {"date": today, "rows": {}}
        st["price_history"] = hist_cache
    hist_rows = hist_cache["rows"]
    def _raw(sym, period):
        """Validate tickers, skip paused or known missing symbols, count price failures, and keep quote times."""
        if not D.valid_symbol(sym): raise D.SymbolProblem(f"invalid ticker symbol: {str(sym)[:20]}")
        if D.symbol_missing(st, sym, now): raise D.SymbolProblem(f"unknown ticker symbol: {sym} (checked recently)")
        if D.symbol_paused(st, sym, now): raise RuntimeError("paused after repeated price failures")
        try:
            rows = raw_fetch(sym, period)
        except D.SymbolProblem:
            raise                                   # bad or missing ticker: no source failure, no error log
        except Exception as e:
            if D.note_symbol_fail(st, sym, now, str(e)): paused_events.append(sym)
            raise
        if not rows:
            if D.note_symbol_fail(st, sym, now, "empty price data"): paused_events.append(sym)
            return rows
        D.note_symbol_ok(st, sym)
        if period != "max": D.note_quote(st, sym, now)
        return rows
    def fetch(sym, period="max"):
        """Daily history is saved once per day. Later heartbeats fetch only the latest price for 1y requests."""
        if period != "1y":
            return _raw(sym, period)
        cached = hist_rows.get(sym)
        if isinstance(cached, list) and len(cached) >= 5:
            try:
                rows = [(float(c), float(v)) for c, v in cached]
            except (TypeError, ValueError):
                rows = []
            if rows:
                used_cache.add(sym)
                quote = _raw(sym, "quote")
                if not quote: raise RuntimeError("no latest price")
                fresh = D.with_latest(rows, float(quote[-1][0]))
                if fresh is rows:
                    if D.note_symbol_fail(st, sym, now, "latest price jump is too large"): paused_events.append(sym)
                    raise RuntimeError("latest price jump is too large")
                return fresh
        rows = _raw(sym, "1y")
        if rows and len(rows) >= 5:
            try:
                keep = [[round(float(c), 4), int(round(float(v)))] for c, v in rows[-C.PRICE_HISTORY_KEEP:]]
            except (TypeError, ValueError, IndexError):
                keep = []
            if len(keep) >= 5: hist_rows[sym] = keep
        return rows
    live, errs = fetch_many(fetch, [s for s in to_fetch(st) if not D.symbol_paused(st, s, now)], "1y")
    for s, e in [(s, e) for s, e in errs.items() if not isinstance(e, D.SymbolProblem)][:5]: err(st, ts, "price data", f"{s}: {e}")
    # Researcher 1 hunts for new stocks once a day (no permission needed)
    try:
        new = X.discover(st, live, fetch, holdings_fn, screener_fn, today)
        for k, w in new.items(): add_idea(st, ts, "found", k, w["reason"])
        merge_topic_watch(st)
        if ask_fn:    # Roman searches the news for new themes and adds stocks himself, no permission needed
            def exists(s):
                try: return len(fetch(s, "1y")) >= 130
                except Exception: return False
            try: LLM.research_topics(st, ask_fn, now, person_news_fn, exists)
            except Exception as e: err(st, ts, "news search", e)
            merge_topic_watch(st)
        need = {s for k, w in st["watch"].items() for s in [k] + w["peers"]
                if s not in live and not D.symbol_paused(st, s, now)}
        more, _ = fetch_many(fetch, need, "1y"); live.update(more)
    except Exception as e:
        err(st, ts, "stock discovery", e)
    for sym in list(dict.fromkeys(paused_events))[:5]:
        err(st, ts, "price data", f"{sym}: paused for {C.DATA_PAUSE_MINUTES} min after repeated failures")
    if actions_fn:
        CORP.update_actions(st, now, actions_fn, lambda where, msg: err(st, ts, where, msg))
    split_syms = CORP.apply_pending(st, now, lambda msg: log(st, msg))
    for s in split_syms:
        if s in used_cache:                  # cached bars were pre-split: reload them next heartbeat
            live.pop(s, None)
            hist_rows.pop(s, None)
    D.prune_quotes(st, set(live))
    climate = A.money_climate(live)
    st["climate"] = climate
    try:
        P.update(st, live, now, person_news_fn)
    except Exception as e:
        err(st, ts, "people watch", e)
    # trader: manage exits
    for sym, p in list(st["positions"].items()):
        if sym in live:
            price = live[sym][-1][0]
            stale_note = D.price_problem(st, sym, now)
            if stale_note:
                err(st, ts, "price data", f"{sym}: {stale_note}; sell checks skipped")
                continue
            p["last"] = price
            p["days"] = (now - dt.datetime.fromisoformat(p["opened"])).days
            if p.get("sl") is None:      # a trade bought before stops existed: give it planned levels now, measured from its entry price
                XT.attach(p, XT.plan(sym, p["entry"], [c for c, _ in live[sym]], XT.style_for(p.get("feats", []), 0.5)))
                log(st, f"{ts} {sym}: added stop/target to a trade that had none ({XT.levels_text(p)})")
            why = XT.check(p, price, p["days"])
            if why:
                feats = p.get("feats", [])
                closed = dict(p)
                pnl = A.trader_sell(st, sym, price, ts, why)
                L.update(st, feats, pnl > 0, "real", pnl / (p["qty"] * p["entry"]))
                record_close(st, sym, pnl, ts, closed, why)
                T.score(st, closed.get("votes"), pnl > 0)
                _notify_for(st, f"Sold {sym} ({why}) {'gain' if pnl > 0 else 'loss'} ${pnl:,.2f}", now=now)
    manage_shadows(st, live, now)
    past = {s: h[-1][0] for s, h in live.items() if h}
    due = [s for s in J.due_symbols(st, now)
           if s not in live and D.valid_symbol(s) and not D.symbol_paused(st, s, now) and not D.symbol_missing(st, s, now)]
    if due:
        more, _ = fetch_many(fetch, due, "quote")       # score stocks that left the watchlist
        for s, rows in more.items():
            if rows:
                try: past[s] = rows[-1][0]
                except (TypeError, IndexError): pass
    J.update(st, past, now)
    if ask_fn:
        for job in (LLM.lessons, LLM.ideas, LLM.discover_people, LLM.proposals):
            try: job(st, ask_fn, now)
            except Exception as e: err(st, ts, "AI " + job.__name__, e)
    ai_budget = [C.MAX_VERDICTS_PER_RUN]
    eq = A.equity(st)
    st["peak"] = max(st["peak"], eq)
    st["lifetime"]["since"] = st["lifetime"]["since"] or ts
    et = to_et(now); et_day = et.date().isoformat()
    if st["day_start"].get("date") != et_day: st["day_start"] = {"date": et_day, "eq": eq}
    loss_hit = eq < st["day_start"]["eq"] * (1 - C.DAILY_LOSS_LIMIT)
    if loss_hit: log(st, f"{ts} daily loss limit reached: no new buys until tomorrow (New York time)")
    if eq <= 0:
        st["dead"] = True; st["positions"] = {}; st["cash"] = 0; st["updated"] = ts
        _notify_for(st, "Roman has died. Account hit zero. He will not come back.", important=True, now=now)
        return st
    # entries: the whole universe plus everything Roman found himself
    candidates = [s for s in list(UNIVERSE) + [w for w in st["watch"] if w not in UNIVERSE] if s in live]
    stale = [s for s in candidates if (not st["bt"].get(s) or st["bt"][s].get("date") != today or st["bt"][s].get("v") != 2)
             and not D.symbol_paused(st, s, now)]
    fulls, herrs = fetch_many(fetch, stale, "max")
    for s, e in [(s, e) for s, e in herrs.items() if not isinstance(e, D.SymbolProblem)][:5]: err(st, ts, "history", f"{s}: {e}")
    for s, full in fulls.items(): st["bt"][s] = make_bt(full, today, s)
    heavy = st.get("heavy_at") is None or (now - dt.datetime.fromisoformat(st["heavy_at"])).total_seconds() >= 1800
    sig, quant, cands, passed = {}, {}, [], 0
    taken = {s["sym"] for s in st["shadow"]}
    breaker = D.breaker_open(st, now)
    _alert_breaker(st, now)
    paused = bool(st.get("paused")) or breaker
    if breaker:
        err(st, ts, "price data", f"Trading paused by the data circuit breaker until {D.breaker_until(st, now)}: {D.breaker_reason(st, now)}")
    for sym in candidates:
        bt = st["bt"].get(sym)
        if not bt: continue
        hist = live[sym]
        price = hist[-1][0]
        r1 = A.researcher_supply_chain(sym, live, st["watch"])
        psig = P.signal(st, sym, now)
        r2 = A.researcher_flow_news(sym, hist, titles_fn(sym), climate, psig)
        c1 = A.checker_history(bt["rets"], rng, bt["stats"])
        q = S.quant([c for c, _ in hist], [v for _, v in hist])
        if heavy:
            if q: quant[sym] = q
            sig[sym] = {"r1": r1["ok"], "r2": r2["ok"], "c1": c1["ok"], "whale": r2.get("whale"), "n": (r1["note"] + " | " + r2["note"])[:200]}
        stale_price = D.price_problem(st, sym, now)
        can_trade = sym not in st["positions"] and trading_allowed(sym, now) and not stale_price
        if sym not in st["positions"] and trading_allowed(sym, now):   # soft score (0-5) used only for the one-trade-a-day rule
            soft = int(r1["ok"]) + int(r2["score"] > 0) + int(bt["stats"]["n"] >= C.MIN_PAST_TRADES and bt["stats"]["avg"] > 0) + int(r2.get("news", 0) >= 0) + int(bool(r2.get("risk_on")))
            cands.append({"sym": sym, "soft": soft, "price": price, "r1": r1, "r2": r2, "c1": c1, "q": q, "stale": stale_price})
        if not (r1["ok"] and r2["ok"] and c1["ok"]): continue
        passed += 1
        add_idea(st, ts, "trade", sym, f"passes all team checks. {r1['note']}")
        if sym in taken or not can_trade: continue
        if paused: continue
        if loss_hit:
            J.record_reject(st, sym, price, "today's 3% loss limit is hit, so no new buys until tomorrow", now, "loss_limit")
            continue
        f = L.feats(r1, r2, st["watch"].get(sym, {}).get("leader", False))
        if not L.allowed(st, f):
            J.record_reject(st, sym, price, f"past results vetoed these reasons (won {L.score(st, f):.0%} before)", now, "learn")
            log(st, f"{ts} {sym} vetoed: reasons {f} mostly lost before (score {L.score(st, f):.0%})")
            continue
        ai = None
        ai_provider = ai_model = None
        if ask_fn:
            try:
                packet = {"symbol": sym, "price": round(price, 2), "team_notes": [r1["note"], r2["note"], c1["note"]], "headlines": titles_fn(sym)[:6], "roman_lessons": st.get("lessons", "")[:400]}
                ai = LLM.verdict(st, ask_fn, now, sym, packet, ai_budget)
            except Exception as e:
                err(st, ts, "AI opinion (carried on without it)", e)
        if ai:
            src = LLM.verdict_source(st, sym)
            J.record_ai(st, sym, price, ai["action"], ai["confidence"], ai.get("reason", ""), now,
                        provider=src.get("provider"), model=src.get("model"))
            if ai["action"] == "buy":
                ai_provider, ai_model = src.get("provider"), src.get("model")
        if ai and ai["action"] == "skip" and ai["confidence"] >= C.AI_VETO_CONFIDENCE:
            J.record_reject(st, sym, price, f"AI veto ({ai['confidence']:.0%}): {ai['reason']}", now, "ai")
            log(st, f"{ts} {sym} AI veto ({ai['confidence']:.0%}): {ai['reason']}")
            continue
        if ai and ai["action"] == "buy": f = f + ["ai_yes"]
        meeting = T.meet(st, sym, q, [x for x, _ in hist])
        if meeting and not meeting["ok"]:      # the office voted no: track it without money so the traders still learn
            st["shadow"].append(XT.attach({"sym": sym, "entry": price, "opened": ts, "feats": f, "votes": meeting["votes"]},
                                          XT.plan(sym, price, [x for x, _ in hist], XT.style_for(f, L.score(st, f)))))
            T.post(st, ts, meeting, "passed (tracking it)")
            J.record_reject(st, sym, price, f"trading office voted no ({meeting['support']:.0%} support)", now, "office")
            log(st, f"{ts} {sym}: trading office voted no ({meeting['support']:.0%} support)")
            continue
        learned = L.score(st, f)
        boss = A.boss_brief(sym, [r1, r2, c1], learned)
        inst = inst_fn(sym)
        ins = insider_fn(sym)
        if ai: boss["text"] += f" | AI says {ai['action']} ({ai['confidence']:.0%}): {ai['reason']}"
        boss["text"] += f" | big funds net change {inst:+.1%}, insiders {'buying' if ins > 0 else 'selling' if ins < 0 else 'quiet'}"
        pt = L.take_prob(learned)
        heads = (rng.random() < pt) if C.LIVE_FLIP else True
        if not heads:
            st["shadow"].append(XT.attach({"sym": sym, "entry": price, "opened": ts, "feats": f, "votes": meeting["votes"] if meeting else {}},
                                          XT.plan(sym, price, [x for x, _ in hist], XT.style_for(f, learned))))
            J.record_reject(st, sym, price, f"coin toss said no ({pt:.0%} chance of buying); tracked as a control trade", now, "coin")
            log(st, f"{ts} weighted coin ({pt:.0%} heads) came up TAILS on {sym}: tracking it without money as a control trade. {boss['text']}")
            continue
        mm, mnote = memory_mult(st, sym)
        if mnote: boss["text"] += " | " + mnote
        team = 0.5 + meeting["support"] / 2 if meeting else 1.0     # less agreement = smaller bet
        pl = XT.plan(sym, price, [x for x, _ in hist], XT.style_for(f, learned))
        c2 = A.checker_risk(st, sym, price, boss["size_mult"] * vol_scale(q) * mm * team, now=now, plan=pl)
        if not c2["ok"]:
            J.record_reject(st, sym, price, f"risk check: {c2['note']}", now, "risk")
            log(st, f"{ts} {sym} passed research but blocked: {c2['note']}"); continue
        A.trader_buy(st, sym, price, c2["spend"], ts, f, pl, provider=ai_provider, model=ai_model)
        J.bought(st, sym, now)
        if meeting:
            st["positions"][sym]["votes"] = meeting["votes"]; T.post(st, ts, meeting, "BOUGHT")
        log(st, f"{ts} weighted coin ({pt:.0%} heads) HEADS: BUY {sym} @ {price:.2f} ({c2['note']}) | {XT.levels_text(pl)} :: {boss['text']}")
        _notify_for(st, f"Bought {sym} at {price:.2f}. Stop {pl['sl']:.4g}, target {pl['tp']:.4g}", now=now)
    # one-trade-a-day rule: no buy yet today (New York day) by noon -> take the best available trade (small, no coin flip)
    daily_block = ""
    bought_today = any(t["side"] == "BUY" and to_et(t["t"]).date().isoformat() == et_day for t in st["trades"])
    if not bought_today and et.hour >= C.EXPLORE_HOUR_ET and not loss_hit and not paused and not st["dead"]:
        pool = [c for c in cands if explore_ok(c) and c["sym"] not in st["positions"]]
        lead = lambda c: st["watch"].get(c["sym"], {}).get("leader", False)
        pool.sort(key=lambda c: (c["soft"], L.score(st, L.feats(c["r1"], c["r2"], lead(c))), (c["q"] or {}).get("r60") or 0), reverse=True)
        done = False
        for c in pool[:5]:        # best first, no coin flip: this trade exists to collect real-world data
            mm, mnote = memory_mult(st, c["sym"])
            calm = 1.0 if c["r2"].get("risk_on") else 0.5      # nervous market: half of the half-size
            pl = XT.plan(c["sym"], c["price"], [x for x, _ in live[c["sym"]]], "explore")
            c2 = A.checker_risk(st, c["sym"], c["price"], C.EXPLORE_SIZE * vol_scale(c["q"]) * mm * calm, now=now, plan=pl)
            if not c2["ok"]:
                daily_block = c2["note"]
                J.record_reject(st, c["sym"], c["price"], f"risk check: {c2['note']}", now, "risk")
                continue
            f = L.feats(c["r1"], c["r2"], lead(c)) + ["explore"]
            A.trader_buy(st, c["sym"], c["price"], c2["spend"], ts, f, pl)
            J.bought(st, c["sym"], now)
            m = T.meet(st, c["sym"], c["q"], [x for x, _ in live[c["sym"]]])
            if m:
                st["positions"][c["sym"]]["votes"] = m["votes"]; T.post(st, ts, m, "BOUGHT (daily trade)")
            log(st, f"{ts} DAILY TRADE (no coin flip): BUY {c['sym']} @ {c['price']:.2f}, {'quarter' if calm < 1 else 'half'} size, best of {len(pool)} options (safety score {c['soft']}/5). {XT.levels_text(pl)}. {c['r1']['note']} | {c['r2']['note']}")
            _notify_for(st, f"Bought {c['sym']} at {c['price']:.2f} (daily trade). Stop {pl['sl']:.4g}, target {pl['tp']:.4g}", important=True, now=now)
            done = True; break
        if not done and not pool: daily_block = "nothing available passes the minimum safety rules"
    todays = [t for t in st["trades"] if t["side"] == "BUY" and to_et(t["t"]).date().isoformat() == et_day]
    if st.get("paused"): note = "Buying is paused by you. Open trades still have their stops and targets."
    elif breaker: note = f"Trading paused by the data circuit breaker until {D.breaker_until(st, now)}: {D.breaker_reason(st, now)}."
    elif todays: note = f"Bought {todays[-1]['sym']} today. Roman's daily trade is done."
    elif loss_hit: note = "Paused: today's 3% loss limit was hit, so no new buys until tomorrow (New York time)."
    elif et.hour < C.EXPLORE_HOUR_ET: note = f"No buy yet. If nothing better comes up, Roman takes the best available trade at {C.EXPLORE_HOUR_ET % 12 or 12} {'PM' if C.EXPLORE_HOUR_ET >= 12 else 'AM'} New York time."
    elif not cands: note = "Nothing tradable right now: no price data for anything that is open for trading."
    else: note = "Roman wants to trade but was blocked: " + (daily_block or "waiting for the next check") + "."
    st["daily"] = {"date": et_day, "bought": bool(todays), "options": len(cands), "passed_all": passed, "note": note,
                   "top": [{"s": c["sym"], "soft": c["soft"], "blocked": block_reason(c)} for c in sorted(cands, key=lambda c: -c["soft"])[:6]]}
    if heavy:   # the bigger tables are refreshed every 30 minutes (live prices come straight to the dashboard)
        st["signals"], st["quant"], st["heavy_at"] = sig, quant, now.isoformat(timespec="seconds")
        pick = list(st["positions"]) + sorted(quant, key=lambda k: abs(quant[k]["r60"] or 0), reverse=True)
        keep = list(dict.fromkeys(pick))[:10]
        st["charts"] = {s: {"close": [round(c, 2) for c, _ in live[s][-90:]], "vol": [int(v // 1000) for _, v in live[s][-90:]]} for s in keep if s in live}
    st["trades"] = st["trades"][-C.TRADES_KEPT:]
    SC.record(st, round(A.equity(st), 2), now)
    st["scorecard"] = SC.summary(st)
    J.weekly(st, lambda m, important=False: _notify_for(st, m, important, now), now)
    st["journal_summary"] = {"journal": J.summary(st), "ai": J.ai_summary(st)}
    curve = st["equity_curve"]
    if not curve or (now - dt.datetime.fromisoformat(curve[-1][0])).total_seconds() >= 840:
        st["equity_curve"] = (curve + [[ts, round(A.equity(st), 2)]])[-800:]
    st["log"] = [str(x)[:700] for x in st["log"][-40:]]       # also trims logs saved by older versions
    st["exit_rules"] = {"profiles": C.EXIT_PROFILES, "explore": {"sl_scale": C.EXPLORE_SL_SCALE, "rr": C.EXPLORE_RR}, "conviction": {"rr_bonus": C.CONVICTION_RR_BONUS},
                         "limits": {"max_positions": C.MAX_POSITIONS, "max_exposure": C.MAX_EXPOSURE, "max_theme_exposure": C.MAX_THEME_EXPOSURE, "max_theme_risk": C.MAX_THEME_RISK},
                         "themes": RK.usage(st)}
    _alert_ai(st, now)
    st["breaker_status"] = D.breaker_status(st, now)
    st["alert_channels"] = alert_channels()
    st["updated"] = ts
    return st

def check_release(st, path=None):
    """docs/releases.json is written by Claude with every update. A new entry = an update was installed: tell Rohan."""
    path = path or os.path.join(os.path.dirname(STATE), "releases.json")
    try:
        with open(path) as f: rel = json.load(f).get("releases", [])
    except Exception:
        return
    if not rel: return
    newest = rel[-1]
    if st.get("seen_release") is None:      # first run on this state: remember, don't announce
        st["seen_release"] = newest["version"]; return
    if newest["version"] != st["seen_release"]:
        st["seen_release"] = newest["version"]
        _notify_for(st, f"Update installed ({newest['version']}): {newest.get('notes', '')}", important=True)

def main():
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    st = load()
    from . import guard as G
    today = now.date().isoformat()
    G.update_earnings(st, list(st.get("positions", {})) + list(all_symbols()), today)
    price_fetch = D.fetcher(st, now)
    st = step(st, price_fetch, now, random.Random(), D.news, D.holdings, D.screener, D.institutional_change, D.person_news, D.insider_net, LLM.ask, actions_fn=D.actions)
    tok = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not tok: print("TELEGRAM: no bot token found (secret TELEGRAM_BOT_TOKEN missing or not passed in roman.yml)")
    if tok:
        def on_message(q):
            reply = CTL.handle_text(st, q, now)
            return reply if reply is not None else CH.chat_reply(st, LLM.ask, now, q)
        def on_button(data):
            return CTL.apply(st, data, now)
        TG.poll(st, tok, os.environ.get("TELEGRAM_CHAT_ID", ""), on_message, on_button)
        uname = TG.get_username(tok)
        if uname: st["bot_username"] = uname
    if isinstance(st.get("exit_rules"), dict):
        st["exit_rules"]["themes"] = RK.usage(st)      # Telegram controls may have closed positions above
    from . import filings as F
    F.update(st, all_symbols(), now)
    F.record_and_alert(st, now, lambda m, important=False: _notify_for(st, m, important, now))
    try: G.scoreboard(st, price_fetch("SPY", "quote")[-1][0], today)
    except Exception as e: print("scoreboard failed", e)
    _alert_breaker(st, now)          # catch a trip or clear caused by the extra quote fetches after step()
    _alert_ai(st, now)               # catch an AI outage or recovery caused by Telegram calls after step()
    st["scorecard"] = SC.summary(st)
    st["journal_summary"] = {"journal": J.summary(st), "ai": J.ai_summary(st)}
    st["breaker_status"] = D.breaker_status(st, now)
    st["alert_channels"] = alert_channels()
    st["brain_status"] = LLM.status(st)
    st["data_health"] = dict(D.STATS)
    check_account(st, now.isoformat(timespec="minutes"))
    check_release(st)
    save(st)

if __name__ == "__main__":
    main()
