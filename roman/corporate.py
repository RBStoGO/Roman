"""Stock splits and cash dividends for open positions.

A split changes the share price but not the value of a holding. Roman saves entry, stop and target in
dollars, so after a split the live price looks like a crash and can trigger a fake stop-loss sale.
This module fetches recent split and dividend events once per day for each open position, adjusts the
position's quantity, entry, stop, target and last price for splits, and adds cash dividends to the
paper account. Applied events are remembered on the position so they are never counted twice.
"""
import datetime as dt, math

KEEP_DAYS = 120               # how many days of past actions are kept in state
RETRY_MINUTES = 30            # wait this long before retrying a failed action fetch
MAX_EVENTS = 30               # recent events kept per symbol


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

def _float(x):
    if isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _utc(now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    return now.replace(tzinfo=dt.timezone.utc) if now.tzinfo is None else now.astimezone(dt.timezone.utc)


def _parse(ts):
    if isinstance(ts, dt.datetime):
        return ts.replace(tzinfo=None) if ts.tzinfo is None else ts.astimezone(dt.timezone.utc).replace(tzinfo=None)
    if not isinstance(ts, str) or not ts.strip():
        return None
    try:
        d = dt.datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return d.replace(tzinfo=None) if d.tzinfo is None else d.astimezone(dt.timezone.utc).replace(tzinfo=None)


def event_date(value):
    """Turn an event date (date, datetime, epoch seconds or ISO text) into a date, or None."""
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if _num(value):
        try:
            return dt.datetime.fromtimestamp(float(value), dt.timezone.utc).date()
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).date()
        except ValueError:
            try:
                return dt.date.fromisoformat(s[:10])
            except ValueError:
                return None
    return None


def event_key(ev):
    if ev.get("type") == "split":
        return f"split|{ev.get('date')}|{ev.get('ratio')}"
    return f"dividend|{ev.get('date')}|{ev.get('amount')}"


def normalize(events):
    """Keep valid split and dividend events, remove repeats, and sort them by date (split first on the same day)."""
    if not isinstance(events, list):
        return []
    found = {}
    for ev in events:
        if not isinstance(ev, dict):
            continue
        d = event_date(ev.get("date")) or event_date(ev)
        if d is None:
            continue
        day = d.isoformat()
        typ = ev.get("type")
        if typ == "split":
            ratio = ev.get("ratio")
            if not _num(ratio) or ratio <= 0 or abs(ratio - 1) < 1e-12:
                continue
            ev2 = {"type": "split", "date": day, "ratio": round(float(ratio), 8)}
        elif typ == "dividend":
            amount = ev.get("amount")
            if not _num(amount) or amount <= 0:
                continue
            ev2 = {"type": "dividend", "date": day, "amount": round(float(amount), 8)}
        else:
            continue
        found[event_key(ev2)] = ev2
    rows = list(found.values())
    rows.sort(key=lambda e: (e["date"], 0 if e["type"] == "split" else 1, event_key(e)))
    return rows


def yahoo_events(raw):
    """Read Yahoo chart `events` for splits and dividends into normal form."""
    out = []
    if not isinstance(raw, dict):
        return out
    splits = raw.get("splits")
    if isinstance(splits, dict):
        for v in splits.values():
            if not isinstance(v, dict):
                continue
            num, den = _float(v.get("numerator")), _float(v.get("denominator"))
            if (num is None or den is None) and isinstance(v.get("splitRatio"), str) and ":" in v["splitRatio"]:
                parts = v["splitRatio"].split(":", 1)
                num, den = _float(parts[0]), _float(parts[1])
            if num is not None and den is not None and num > 0 and den > 0 and num != den:
                out.append({"type": "split", "date": v.get("date"), "ratio": num / den})
    divs = raw.get("dividends")
    if isinstance(divs, dict):
        for v in divs.values():
            if not isinstance(v, dict):
                continue
            amount = _float(v.get("amount"))
            if amount is not None and amount > 0:
                out.append({"type": "dividend", "date": v.get("date"), "amount": amount})
    return normalize(out)


def yf_events(df):
    """Read a yfinance actions table (Dividends and Stock Splits columns) into normal form."""
    out = []
    if df is None or getattr(df, "empty", True):
        return out
    try:
        for idx, row in df.iterrows():
            div = _float(row.get("Dividends")) if hasattr(row, "get") else None
            split = _float(row.get("Stock Splits")) if hasattr(row, "get") else None
            if div is not None and div > 0:
                out.append({"type": "dividend", "date": idx, "amount": div})
            if split is not None and split > 0 and abs(split - 1) > 1e-12:
                out.append({"type": "split", "date": idx, "ratio": split})
    except Exception:
        return []
    return normalize(out)


def _box(st):
    box = st.get("corporate")
    if not isinstance(box, dict):
        box = {}
        st["corporate"] = box
    for k in ("events", "checked"):
        if not isinstance(box.get(k), dict):
            box[k] = {}
    return box


def update_actions(st, now, actions_fn, err_fn=None):
    """Fetch recent splits and dividends for open positions once per day. Returns how many symbols were fetched."""
    if not isinstance(st, dict) or not callable(actions_fn):
        return 0
    positions = st.get("positions") if isinstance(st.get("positions"), dict) else {}
    box = _box(st)
    events, checked = box["events"], box["checked"]
    t = _utc(now)
    today = t.date()
    stamp = t.replace(tzinfo=None).isoformat(timespec="minutes")
    fetched = 0
    for sym in list(positions):
        rec = checked.get(sym) if isinstance(checked.get(sym), dict) else {}
        if rec.get("day") == today.isoformat():
            if rec.get("ok"):
                continue
            last = _parse(rec.get("at"))
            if last and (t.replace(tzinfo=None) - last).total_seconds() < RETRY_MINUTES * 60:
                continue
        try:
            got = actions_fn(sym)
            evs = normalize(got if isinstance(got, list) else [])
            keep = [e for e in evs if event_date(e["date"])
                    and today - dt.timedelta(days=KEEP_DAYS) <= event_date(e["date"]) <= today + dt.timedelta(days=31)]
            events[sym] = keep[-MAX_EVENTS:]
            checked[sym] = {"day": today.isoformat(), "ok": True, "at": stamp}
            fetched += 1
        except Exception as e:
            checked[sym] = {"day": today.isoformat(), "ok": False, "at": stamp}
            if err_fn:
                err_fn("corporate actions", f"{sym}: {str(e)[:120]}")
    open_syms = set(positions)
    for s in list(events):
        if s not in open_syms:
            events.pop(s, None)
    for s in list(checked):
        if s not in open_syms:
            checked.pop(s, None)
    return fetched


def _opened_date(st, sym, p):
    d = event_date(p.get("opened"))
    if d:
        return d
    trades = st.get("trades")
    if isinstance(trades, list):
        for t in reversed(trades):
            if isinstance(t, dict) and t.get("sym") == sym and t.get("side") == "BUY":
                return event_date(t.get("t"))
    return None


def _scale_price(x, ratio):
    return x / ratio if _num(x) and x > 0 else x


def _apply_split(st, p, sym, ratio):
    """Scale a position for a split ratio (2 = 2-for-1 split) and keep its BUY record in step."""
    qty = p.get("qty")
    if _num(qty) and qty > 0:
        p["qty"] = qty * ratio
    for k in ("entry", "last", "sl", "sl0", "tp"):
        p[k] = _scale_price(p.get(k), ratio)
    trades = st.get("trades") if isinstance(st.get("trades"), list) else []
    for t in reversed(trades):
        if isinstance(t, dict) and t.get("sym") == sym and t.get("side") == "BUY":
            if _num(t.get("qty")) and t["qty"] > 0:
                t["qty"] = t["qty"] * ratio
            if _num(t.get("price")) and t["price"] > 0:
                t["price"] = t["price"] / ratio
            for k in ("sl", "tp"):
                if _num(t.get(k)) and t[k] > 0:
                    t[k] = t[k] / ratio
            break


def apply_pending(st, now, log_fn=None):
    """Apply due splits and cash dividends to open positions. Returns the symbols that had a split."""
    if not isinstance(st, dict):
        return []
    positions = st.get("positions") if isinstance(st.get("positions"), dict) else {}
    box = st.get("corporate")
    events_by = box.get("events") if isinstance(box, dict) else None
    if not positions or not isinstance(events_by, dict) or not events_by:
        return []
    t = _utc(now)
    today = t.date()
    ts = t.replace(tzinfo=None).isoformat(timespec="minutes")
    splits = []
    for sym, p in positions.items():
        if not isinstance(p, dict):
            continue
        evs = normalize(events_by.get(sym) or [])
        if not evs:
            continue
        opened = _opened_date(st, sym, p)
        if opened is None:
            continue
        done = p.get("corp_applied")
        if not isinstance(done, list):
            done = []
        for ev in evs:
            d = event_date(ev.get("date"))
            if d is None or d > today or d <= opened:
                continue
            key = event_key(ev)
            if key in done:
                continue
            if ev["type"] == "split":
                _apply_split(st, p, sym, ev["ratio"])
                splits.append(sym)
                done.append(key)
                if log_fn:
                    log_fn(f"{ts} {sym}: stock split {ev['ratio']:g}-for-1 adjusted the position "
                           f"to {p.get('qty', 0):g} shares at ${p.get('entry', 0):.2f} (stop and target adjusted too)")
            elif ev["type"] == "dividend":
                qty = p.get("qty")
                paid = round(float(qty) * ev["amount"], 2) if _num(qty) and qty > 0 else 0.0
                if paid > 0:
                    st["cash"] = float(st.get("cash") or 0.0) + paid
                    lt = st.get("lifetime")
                    if not isinstance(lt, dict):
                        lt = {}
                        st["lifetime"] = lt
                    lt["dividends"] = round(float(lt.get("dividends") or 0.0) + paid, 2)
                    rows = st.get("dividends")
                    if not isinstance(rows, list):
                        rows = []
                        st["dividends"] = rows
                    rows.append({"t": ts, "sym": sym, "qty": qty, "per_share": ev["amount"], "amount": paid})
                    del rows[:-50]
                    if log_fn:
                        log_fn(f"{ts} {sym}: cash dividend ${paid:.2f} ({qty:g} shares x ${ev['amount']:.4g}) added to cash")
                done.append(key)
        if done:
            p["corp_applied"] = done[-MAX_EVENTS:]
    return splits
