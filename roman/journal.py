"""Decision journal and weekly report.

Roman passes on stocks all day. This module remembers the near-misses: every stock that got through his
team checks and was then turned down (by the AI, his learned rules, the trading office vote, the coin
toss, a risk check or the daily loss limit). Each entry keeps the reason, the price at the time, and what
the stock did over the next 5 days (filled in later by update()).

The AI's own verdicts (buy or skip, with the confidence it gave) are also kept and scored against the
same 5-day result. That shows whether the AI's confidence is worth trusting: how often it is right, and
how sure it said it was.

weekly() sends one plain-English summary each week (first heartbeat after Monday 9am New York time)
through Roman's normal alert channels, and keeps the text in state for the dashboard.
"""
import datetime as dt, math
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
HORIZON_DAYS = 5        # what the stock did "next" is measured 5 calendar days later
MAX_JOURNAL = 250       # recent rejected buys kept
MAX_AI = 250            # recent AI verdicts kept
MODEL_MIN_CALLS = 5     # rows with fewer scored calls than this are marked as too small to trust
REPORT_HOUR_NY = 9      # weekly report goes out after 9am New York time on Monday (or the next run after that)

REASON_LABELS = {
    "ai": "the AI said skip",
    "learn": "past results vetoed it",
    "office": "the trading office voted no",
    "coin": "the coin toss said no",
    "risk": "a risk rule blocked it",
    "loss_limit": "today's loss limit",
}
BANDS = ((0.0, 0.6, "under 60%"), (0.6, 0.8, "60-79%"), (0.8, 1.0001, "80% or more"))


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _r(x, places=4):
    return round(x, places) if _num(x) else None


def _utc(now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    return now.replace(tzinfo=dt.timezone.utc) if now.tzinfo is None else now.astimezone(dt.timezone.utc)


def _parse(ts):
    """Parse a saved timestamp into a naive UTC datetime; None if missing or bad."""
    if not isinstance(ts, str) or not ts.strip():
        return None
    try:
        d = dt.datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return d.replace(tzinfo=None) if d.tzinfo is None else d.astimezone(dt.timezone.utc).replace(tzinfo=None)


def _entry_day(ts):
    d = _parse(ts)
    return d.replace(tzinfo=dt.timezone.utc).astimezone(NY).date().isoformat() if d else None


def _stamp(now):
    return _utc(now).replace(tzinfo=None).isoformat(timespec="minutes")


def _due(now):
    return (_utc(now).replace(tzinfo=None) + dt.timedelta(days=HORIZON_DAYS)).isoformat(timespec="minutes")


def _equity(st):
    cash = st.get("cash", 0.0)
    cash = float(cash) if _num(cash) else 0.0
    total = cash
    for p in (st.get("positions") or {}).values():
        if not isinstance(p, dict):
            continue
        qty, px = p.get("qty", 0.0), p.get("last", p.get("entry", 0.0))
        if _num(qty) and _num(px):
            total += qty * px
    return round(total, 2)


def record_reject(st, sym, price, reason, now=None, kind="other"):
    """Add one rejected-buy entry per stock per New York day (a later run the same day does not add a second)."""
    if not isinstance(sym, str) or not sym or not _num(price) or price <= 0:
        return None
    now_u = _utc(now)
    journal = st.get("journal")
    if not isinstance(journal, list):
        journal = []
        st["journal"] = journal
    day = now_u.astimezone(NY).date().isoformat()
    for e in journal:
        if isinstance(e, dict) and e.get("sym") == sym and _entry_day(e.get("t")) == day:
            return e
    entry = {"t": _stamp(now_u), "sym": sym, "px": round(float(price), 4), "why": str(reason)[:180],
             "kind": kind if kind in REASON_LABELS else "other", "due": _due(now_u),
             "done": False, "ret": None, "px2": None}
    journal.append(entry)
    del journal[:-MAX_JOURNAL]
    return entry


def record_ai(st, sym, price, action, confidence, reason="", now=None, provider=None, model=None):
    """Keep one AI verdict per stock per New York day (the AI's answer is cached for the day anyway).
    provider/model = the AI provider and model that gave this verdict."""
    if not isinstance(sym, str) or not sym or not _num(price) or price <= 0 or action not in ("buy", "skip"):
        return None
    conf = min(1.0, max(0.0, float(confidence))) if _num(confidence) else 0.5
    provider = provider.strip()[:40] if isinstance(provider, str) and provider.strip() else None
    model = model.strip()[:120] if isinstance(model, str) and model.strip() else None
    now_u = _utc(now)
    calls = st.get("ai_calls")
    if not isinstance(calls, list):
        calls = []
        st["ai_calls"] = calls
    day = now_u.astimezone(NY).date().isoformat()
    for c in calls:
        if isinstance(c, dict) and c.get("sym") == sym and _entry_day(c.get("t")) == day:
            if provider and not c.get("provider"):
                c["provider"] = provider
            if model and not c.get("model"):
                c["model"] = model
            return c
    rec = {"t": _stamp(now_u), "sym": sym, "px": round(float(price), 4), "act": action, "conf": round(conf, 3),
           "why": str(reason or "")[:180], "provider": provider, "model": model,
           "due": _due(now_u), "done": False, "ret": None, "ok": None}
    calls.append(rec)
    _fold_models(st)                # save scored verdicts in the lifetime totals before old rows are trimmed
    del calls[:-MAX_AI]
    return rec


def bought(st, sym, now=None):
    """Roman bought the stock after all: drop today's rejected-buy note so the journal stays true."""
    day = _utc(now).astimezone(NY).date().isoformat()
    journal = st.get("journal")
    if isinstance(journal, list):
        st["journal"] = [e for e in journal
                         if not (isinstance(e, dict) and e.get("sym") == sym and _entry_day(e.get("t")) == day)]


def due_symbols(st, now=None, limit=20):
    """Symbols with an open journal entry or AI verdict whose 5-day check is due. Used to fetch prices
    for stocks that are no longer on the watchlist."""
    now_n = _utc(now).replace(tzinfo=None)
    out = []
    for key in ("journal", "ai_calls"):
        rows = st.get(key)
        if not isinstance(rows, list):
            continue
        for e in rows:
            if not isinstance(e, dict) or e.get("done"):
                continue
            due = _parse(e.get("due"))
            if due is None or now_n < due:
                continue
            sym, px0 = e.get("sym"), e.get("px")
            if not isinstance(sym, str) or not sym or sym in out:
                continue
            if not (_num(px0) and px0 > 0):
                continue
            out.append(sym)
            if limit and len(out) >= limit:
                return out
    return out


def update(st, prices, now=None):
    """Score open entries whose 5-day check is due. `prices` maps symbol -> current price. Returns how many were filled in."""
    now_n = _utc(now).replace(tzinfo=None)
    filled = 0
    for key in ("journal", "ai_calls"):
        rows = st.get(key)
        if not isinstance(rows, list):
            continue
        for e in rows:
            if not isinstance(e, dict) or e.get("done"):
                continue
            due = _parse(e.get("due"))
            if due is None or now_n < due:
                continue
            px0, sym = e.get("px"), e.get("sym")
            px = prices.get(sym) if isinstance(prices, dict) else None
            if not (_num(px) and px > 0 and _num(px0) and px0 > 0):
                continue
            ret = px / px0 - 1
            e["done"] = True
            e["px2"] = round(float(px), 4)
            e["ret"] = round(ret, 4)
            if key == "ai_calls":
                e["ok"] = bool(ret > 0) if e.get("act") == "buy" else bool(ret <= 0)
            filled += 1
    _fold_models(st)
    return filled


def summary(st):
    """Counts for the rejected-buy journal: how many, how many have a result, and what the stocks did next."""
    raw = st.get("journal")
    rows = [e for e in raw if isinstance(e, dict)] if isinstance(raw, list) else []
    scored = [e for e in rows if e.get("done") is True and _num(e.get("ret"))]
    rose = sum(1 for e in scored if e["ret"] > 0)
    avg = sum(e["ret"] for e in scored) / len(scored) if scored else None
    kinds = {}
    for e in rows:
        k = e.get("kind") if e.get("kind") in REASON_LABELS else "other"
        kinds[k] = kinds.get(k, 0) + 1
    return {"total": len(rows), "scored": len(scored), "pending": len(rows) - len(scored),
            "rose": rose, "fell": len(scored) - rose, "avg_ret": _r(avg), "by_kind": kinds}


def _ai_source(rec):
    p = rec.get("provider") if isinstance(rec, dict) else None
    m = rec.get("model") if isinstance(rec, dict) else None
    p = p.strip()[:40] if isinstance(p, str) and p.strip() else None
    m = m.strip()[:120] if isinstance(m, str) and m.strip() else None
    return p, m


def _ledger(st):
    """Lifetime per-model totals, kept in st["lifetime"]["by_model"] outside the trimmed lists."""
    lt = st.get("lifetime")
    if not isinstance(lt, dict):
        lt = {}
        st["lifetime"] = lt
    box = lt.get("by_model")
    if not isinstance(box, dict):
        box = {}
        lt["by_model"] = box
    return box


def _ledger_group(box, p, m):
    key = f"{p or ''}|{m or ''}"
    g = box.get(key)
    if not isinstance(g, dict):
        g = {"provider": p, "model": m, "n": 0, "correct": 0, "ret_sum": 0.0, "ret_n": 0,
             "trades": 0, "wins": 0, "pnl": 0.0, "trade_ret_sum": 0.0, "trade_ret_n": 0}
        box[key] = g
    return g


def _add_trade(box, t):
    if not isinstance(t, dict) or t.get("model_counted") or t.get("side") != "SELL" or not _num(t.get("pnl")):
        return False
    p, m = _ai_source(t)
    g = _ledger_group(box, p, m)
    g["trades"] += 1
    g["wins"] += int(t["pnl"] > 0)
    g["pnl"] += t["pnl"]
    if _num(t.get("ret")):
        g["trade_ret_sum"] += t["ret"]
        g["trade_ret_n"] += 1
    t["model_counted"] = True
    return True


def note_trade(st, rec):
    """Add one closed SELL trade to the lifetime per-model totals. Safe to call more than once."""
    if not isinstance(st, dict) or not isinstance(rec, dict):
        return False
    return _add_trade(_ledger(st), rec)


def _fold_models(st):
    """Move any scored verdicts or closed trades not yet counted into the lifetime per-model totals.
    Entries keep a model_counted flag so the same record is never counted twice."""
    box = _ledger(st)
    raw = st.get("ai_calls")
    if isinstance(raw, list):
        for c in raw:
            if not isinstance(c, dict) or c.get("model_counted"):
                continue
            if not (c.get("done") is True and isinstance(c.get("ok"), bool) and _num(c.get("conf"))):
                continue
            p, m = _ai_source(c)
            g = _ledger_group(box, p, m)
            g["n"] += 1
            g["correct"] += int(c["ok"])
            if _num(c.get("ret")):
                g["ret_sum"] += c["ret"]
                g["ret_n"] += 1
            c["model_counted"] = True
    trades = st.get("trades")
    if isinstance(trades, list):
        for t in trades:
            _add_trade(box, t)
    return box


def ai_summary(st):
    """Score the AI's calls against what the stock did 5 days later: right/wrong, confidence, and gaps by confidence band.
    by_model shows lifetime totals by AI provider/model from st["lifetime"]["by_model"], so rows stay complete after
    the recent ai_calls and trades lists are trimmed. Rows with fewer than MODEL_MIN_CALLS scored verdicts are
    marked low_sample. Old records with no saved provider/model go in an unknown group."""
    box = _fold_models(st)
    raw = st.get("ai_calls")
    calls = [c for c in raw if isinstance(c, dict) and c.get("done") is True
             and isinstance(c.get("ok"), bool) and _num(c.get("conf"))] if isinstance(raw, list) else []
    out = {"total": len(calls), "correct": 0, "accuracy": None, "avg_confidence": None, "gap": None,
           "buy": {"n": 0, "correct": 0, "avg_ret": None}, "skip": {"n": 0, "correct": 0, "avg_ret": None},
           "high": {"n": 0, "correct": 0, "accuracy": None}, "bands": [], "by_model": [],
           "min_calls": MODEL_MIN_CALLS}
    rows = []
    for g in box.values():
        if not isinstance(g, dict):
            continue
        p, m = _ai_source(g)
        n = int(g.get("n")) if _num(g.get("n")) and g.get("n") > 0 else 0
        correct = int(g.get("correct")) if _num(g.get("correct")) and g.get("correct") > 0 else 0
        ret_sum = g.get("ret_sum") if _num(g.get("ret_sum")) else 0.0
        ret_n = int(g.get("ret_n")) if _num(g.get("ret_n")) and g.get("ret_n") > 0 else 0
        trades_n = int(g.get("trades")) if _num(g.get("trades")) and g.get("trades") > 0 else 0
        wins = int(g.get("wins")) if _num(g.get("wins")) and g.get("wins") > 0 else 0
        pnl = g.get("pnl") if _num(g.get("pnl")) else 0.0
        trade_ret_sum = g.get("trade_ret_sum") if _num(g.get("trade_ret_sum")) else 0.0
        trade_ret_n = int(g.get("trade_ret_n")) if _num(g.get("trade_ret_n")) and g.get("trade_ret_n") > 0 else 0
        low = n < MODEL_MIN_CALLS
        rows.append({"provider": p, "model": m,
                     "label": f"{p}/{m}" if p and m else (p or m or "unknown"),
                     "n": n, "correct": correct, "accuracy": _r(correct / n) if n else None,
                     "avg_ret": _r(ret_sum / ret_n) if ret_n else None,
                     "trades": trades_n, "wins": wins, "win_rate": _r(wins / trades_n) if trades_n else None,
                     "avg_trade_ret": _r(trade_ret_sum / trade_ret_n) if trade_ret_n else None,
                     "pnl": round(pnl, 2), "low_sample": low, "trusted": not low})
    rows.sort(key=lambda g: (-g["n"], -g["trades"], -(g["accuracy"] if g["accuracy"] is not None else -1), g["label"]))
    out["by_model"] = rows
    if not calls:
        return out
    correct = sum(1 for c in calls if c["ok"])
    acc = correct / len(calls)
    avg_conf = sum(c["conf"] for c in calls) / len(calls)
    out.update({"correct": correct, "accuracy": _r(acc), "avg_confidence": _r(avg_conf), "gap": _r(avg_conf - acc)})
    for act in ("buy", "skip"):
        group = [c for c in calls if c.get("act") == act]
        rets = [c["ret"] for c in group if _num(c.get("ret"))]
        out[act] = {"n": len(group), "correct": sum(1 for c in group if c["ok"]),
                    "avg_ret": _r(sum(rets) / len(rets)) if rets else None}
    high = [c for c in calls if c["conf"] >= 0.8]
    out["high"] = {"n": len(high), "correct": sum(1 for c in high if c["ok"]),
                   "accuracy": _r(sum(1 for c in high if c["ok"]) / len(high)) if high else None}
    for lo, hi, label in BANDS:
        group = [c for c in calls if lo <= c["conf"] < hi]
        if not group:
            continue
        k = sum(1 for c in group if c["ok"])
        out["bands"].append({"label": label, "n": len(group), "correct": k, "accuracy": _r(k / len(group)),
                             "avg_confidence": _r(sum(c["conf"] for c in group) / len(group))})
    return out


def week_key(now=None):
    iso = _utc(now).astimezone(NY).date().isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def weekly_due(st, now=None):
    """True when this week's report has not gone out yet, and it is Monday 9am New York time or later this week."""
    ny = _utc(now).astimezone(NY)
    monday = ny.date() - dt.timedelta(days=ny.weekday())
    start = dt.datetime(monday.year, monday.month, monday.day, REPORT_HOUR_NY, 0, tzinfo=NY)
    if ny < start:
        return False
    wk = st.get("weekly") if isinstance(st.get("weekly"), dict) else {}
    return wk.get("week") != week_key(now)


def _money(x):
    return ("-$" if x < 0 else "$") + f"{abs(x):,.2f}"


def _signed(x):
    return f"{x * 100:+.2f}%"


def _whole(x):
    return f"{x * 100:.0f}%"


def _mv(x):
    if x > 0:
        return f"up {x * 100:.2f}%"
    if x < 0:
        return f"down {abs(x) * 100:.2f}%"
    return "unchanged"


def weekly_text(st, now=None):
    """The weekly report in plain English: account, trades, rejected buys and how they did, and the AI's score."""
    now_u = _utc(now)
    today = now_u.astimezone(NY).date()
    start_day = today - dt.timedelta(days=7)
    since_n = now_u.replace(tzinfo=None) - dt.timedelta(days=7)
    until_n = now_u.replace(tzinfo=None)

    def within(ts):
        d = _parse(ts)
        return d is not None and since_n <= d <= until_n + dt.timedelta(minutes=1)

    parts = []
    # --- account value ---
    eq = _equity(st)
    daily = [(r[0], r[1]) for r in (st.get("equity_daily") or [])
             if isinstance(r, list) and len(r) >= 2 and _num(r[1]) and isinstance(r[0], str)] if isinstance(st.get("equity_daily"), list) else []
    daily.sort(key=lambda r: r[0])
    past = [(d, v) for d, v in daily if d <= start_day.isoformat()]
    week = [(d, v) for d, v in daily if start_day.isoformat() < d <= today.isoformat()]
    if past:
        base_day, base = past[-1]
    elif len(week) >= 2:
        base_day, base = week[0]
    else:
        base_day, base = None, None
    account = f"Roman's account is {_money(eq)}"
    if _num(base) and base > 0:
        account += f", {_mv(eq / base - 1)} since {base_day}"
    parts.append(account + ".")
    bench = st.get("bench") if isinstance(st.get("bench"), dict) else {}
    if _num(bench.get("roman")) and _num(bench.get("spy")) and isinstance(bench.get("since"), str):
        parts.append(f"Since {bench['since']}, Roman is {_mv(bench['roman'])} and the S&P 500 is {_mv(bench['spy'])}.")
    # --- trades this week ---
    trades = [t for t in (st.get("trades") or []) if isinstance(t, dict)] if isinstance(st.get("trades"), list) else []
    buys = [t for t in trades if t.get("side") == "BUY" and within(t.get("t"))]
    sells = [t for t in trades if t.get("side") == "SELL" and within(t.get("t"))]
    if buys or sells:
        bits = []
        if buys:
            bits.append(f"bought {len(buys)} stock{'' if len(buys) == 1 else 's'}")
        if sells:
            bits.append(f"closed {len(sells)} trade{'' if len(sells) == 1 else 's'}")
        line = "He " + " and ".join(bits)
        if sells:
            won = sum(1 for t in sells if _num(t.get("pnl")) and t["pnl"] > 0)
            lost = len(sells) - won
            net = sum(t["pnl"] for t in sells if _num(t.get("pnl")))
            line += f": {won} won and {lost} lost"
            if abs(net) > 0.005:
                line += f", for a net {'gain' if net > 0 else 'loss'} of {_money(abs(net))}"
        parts.append(line + ".")
    else:
        parts.append("He made no trades this week.")
    # --- rejected buys and what the stocks did next ---
    raw = st.get("journal")
    rows = [e for e in raw if isinstance(e, dict)] if isinstance(raw, list) else []
    rej = [e for e in rows if within(e.get("t"))]
    if rej:
        line = f"He turned down {len(rej)} stock{'' if len(rej) == 1 else 's'} this week."
        scored = [e for e in rej if e.get("done") is True and _num(e.get("ret"))]
        if scored:
            avg = sum(e["ret"] for e in scored) / len(scored)
            rose = sum(1 for e in scored if e["ret"] > 0)
            line += f" The {len(scored)} with a result moved {_signed(avg)} on average 5 days later ({rose} rose, {len(scored) - rose} fell)."
            if avg > 0.0005:
                line += " So those 'no' calls passed up some gains."
            elif avg < -0.0005:
                line += " So those 'no' calls dodged some losses."
            else:
                line += " They were about flat."
        else:
            line += " Their 5-day results are not in yet."
        counts = {}
        for e in rej:
            k = e.get("kind") if e.get("kind") in REASON_LABELS else "other"
            counts[k] = counts.get(k, 0) + 1
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        if top:
            line += " Most common reasons: " + ", ".join(f"{REASON_LABELS.get(k, 'another reason')} ({n})" for k, n in top) + "."
        parts.append(line)
    else:
        parts.append("No rejected buys to report this week.")
    # --- AI confidence against results ---
    ai = ai_summary(st)
    if ai["total"]:
        line = (f"The AI has {ai['total']} call{'' if ai['total'] == 1 else 's'} with a result. "
                f"It was right {_whole(ai['accuracy'])} of the time and said it was {_whole(ai['avg_confidence'])} sure on average.")
        bands = " ".join(f"When it was {b['label']} sure, it was right {b['correct']} of {b['n']} times." for b in ai["bands"])
        if bands:
            line += " " + bands
        gap = ai["gap"]
        if _num(gap):
            line += " It is too sure of itself." if gap > 0.1 else " It is better than it thinks." if gap < -0.1 else " Its confidence is about right."
        parts.append(line)
    else:
        parts.append("No AI calls have a result yet.")
    return ("Weekly report. " + " ".join(parts))[:1500]


def weekly(st, notify_fn, now=None):
    """Send this week's report once (first run after Monday 9am New York time) and keep a copy in state.
    If the send fails (raises or returns False), the next heartbeat tries again."""
    now_u = _utc(now)
    wk = week_key(now_u)
    if not weekly_due(st, now_u):
        return {"sent": False, "week": wk}
    text = weekly_text(st, now_u)
    ok = True
    if notify_fn:
        try:
            ok = notify_fn(text, important=True) is not False
        except Exception as e:
            print("weekly report could not be sent:", e)
            ok = False
    if ok:
        st["weekly"] = {"week": wk, "t": _stamp(now_u), "text": text}
    return {"sent": ok, "week": wk, "text": text}
