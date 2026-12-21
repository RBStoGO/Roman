"""Two guards: no new stock buy just before an earnings report, and an honest score against SPY."""
import re, datetime as dt

def next_earnings(sym):
    import yfinance as yf
    days = (yf.Ticker(sym).calendar or {}).get("Earnings Date") or []
    return min((d.isoformat() for d in days if d >= dt.date.today()), default="")

def update_earnings(st, symbols, today, lookup=next_earnings, per_run=8):
    box = st.setdefault("earnings", {})
    stocks = [s for s in dict.fromkeys(symbols) if not re.search(r"-USD|=|\^", s)]
    due = sorted((s for s in stocks if box.get(s, {}).get("checked") != today), key=lambda s: box.get(s, {}).get("checked", ""))
    for s in due[:per_run]:
        try: date = lookup(s)
        except Exception: date = box.get(s, {}).get("date", "")
        box[s] = {"date": date, "checked": today}

def earnings_soon(st, sym, today):
    """The report date if it is today or within 2 days, else empty. Unknown dates never block."""
    d = st.get("earnings", {}).get(sym, {}).get("date")
    return d if d and 0 <= (dt.date.fromisoformat(d) - dt.date.fromisoformat(today)).days <= 2 else ""

def scoreboard(st, spy, today):
    if not spy: return
    eq = st["cash"] + sum(p["qty"] * p["last"] for p in st["positions"].values())
    b = st.setdefault("bench", {"since": today, "spy0": spy, "eq0": eq})
    b.update({"roman": round(eq / b["eq0"] - 1, 4), "spy": round(spy / b["spy0"] - 1, 4)})
