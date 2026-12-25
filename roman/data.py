import xml.etree.ElementTree as ET
def with_latest(rows, price):
    """Swap the newest bar's close for a fresher price (e.g. overnight). Ignores crazy jumps (bad data)."""
    if not rows or not price or price <= 0: return rows
    c, v = rows[-1]
    if abs(price / c - 1) > 0.25: return rows
    return rows[:-1] + [(price, v)]

STATS = {"yfinance": 0, "yahoo_direct": 0, "stooq": 0, "failed": 0}   # which source answered (shown on the dashboard)

def _yf(sym, period):
    import yfinance as yf
    t = yf.Ticker(sym)
    df = t.history(period=period, auto_adjust=True).dropna(subset=["Close"])
    rows = [(float(c), float(v)) for c, v in zip(df["Close"], df["Volume"])]
    if period != "max" and rows:
        try:
            q = t.history(period="1d", interval="5m", prepost=True).dropna(subset=["Close"])
            if len(q): rows = with_latest(rows, float(q["Close"].iloc[-1]))
        except Exception:
            pass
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
            return [(float(c), float(v or 0)) for c, v in zip(q["close"], q["volume"]) if c is not None]
        except Exception as e:
            last = e
    raise last

def _stooq(sym, period):
    """Backup 2: Stooq's free daily price files (US stocks and ETFs only)."""
    import requests
    if sym.endswith("=F") or "-USD" in sym or sym.startswith("^"): return []
    r = requests.get(f"https://stooq.com/q/d/l/?s={sym.lower().replace('-', '.')}.us&i=d", timeout=20)
    r.raise_for_status()
    rows = []
    for line in r.text.splitlines()[1:]:
        p = line.split(",")
        if len(p) >= 6:
            try: rows.append((float(p[4]), float(p[5])))
            except ValueError: continue
    return rows if period == "max" else rows[-260:]

def history(sym, period="max"):
    """Returns list of (close, volume). Tries yfinance, then Yahoo directly, then Stooq, so one source going down doesn't blind Roman."""
    errs = []
    for name, fn in (("yfinance", _yf), ("yahoo_direct", _yahoo_direct), ("stooq", _stooq)):
        try:
            rows = fn(sym, period)
            if rows and len(rows) >= 5:
                STATS[name] += 1
                return rows
        except Exception as e:
            errs.append(f"{name}: {str(e)[:60]}")
    STATS["failed"] += 1
    raise RuntimeError("all data sources failed (" + "; ".join(errs) + ")")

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
