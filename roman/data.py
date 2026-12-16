import xml.etree.ElementTree as ET
def with_latest(rows, price):
    """Swap the newest bar's close for a fresher price (e.g. overnight). Ignores crazy jumps (bad data)."""
    if not rows or not price or price <= 0: return rows
    c, v = rows[-1]
    if abs(price / c - 1) > 0.25: return rows
    return rows[:-1] + [(price, v)]

def history(sym, period="max"):
    """Returns list of (close, volume). Needs internet + yfinance. For recent data, the last price includes
    pre-market, after-hours and overnight trading when Yahoo has it."""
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
        df = yf.Ticker(etf).funds_data.top_holdings
        return {str(i): float(r["Holding Percent"]) for i, r in df.iterrows()}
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
        tot = 0.0
        for _, r in df.head(20).iterrows():
            t = str(r.get("Text", "")).lower() + str(r.get("Transaction", "")).lower()
            sh = float(r.get("Shares", 0) or 0)
            tot += sh if "purchase" in t or "buy" in t else -sh if "sale" in t or "sell" in t else 0
        return tot
    except Exception:
        return 0.0
