"""Researcher 2's people watcher.
Uses only PUBLIC info (news headlines). A person's move is never a trade trigger by itself:
every signal is logged, followed for 5 days, and scored. Only people whose past signals really
predicted the stock are 'trusted', and only trusted signals can change a decision."""
import hashlib, datetime as dt

PEOPLE = {
    "Donald Trump":   {"last": "trump",   "tickers": ["DJT"],                 "query": "Donald Trump"},
    "Elon Musk":      {"last": "musk",    "tickers": ["TSLA", "DOGE-USD"],    "query": "Elon Musk"},
    "Warren Buffett": {"last": "buffett", "tickers": ["BRK-B"],               "query": "Warren Buffett"},
    "Cathie Wood":    {"last": "cathie wood", "tickers": ["ARKK", "TSLA"],    "query": "Cathie Wood ARK"},
    "Jensen Huang":   {"last": "huang",   "tickers": ["NVDA"],                "query": "Jensen Huang"},
    "Jerome Powell":  {"last": "powell",  "tickers": ["JPM"],                 "query": "Jerome Powell Fed"},
    "Jamie Dimon":    {"last": "dimon",   "tickers": ["JPM"],                 "query": "Jamie Dimon"},
    "Mark Zuckerberg": {"last": "zuckerberg", "tickers": ["META"],           "query": "Mark Zuckerberg"},
    "Jeff Bezos":     {"last": "bezos",   "tickers": ["AMZN"],                "query": "Jeff Bezos"},
}
BUY = ("buys", "buying", "bought", "invests", "investing", "backs", "endorses", "praises", "boosts", "acquires", "adds", "bullish", "rally", "soars")
SELL = ("sells", "selling", "sold", "dumps", "dumping", "cuts stake", "exits", "slams", "bans", "attacks", "warns", "probe", "bearish", "plunges", "tumbles")
HOLD_DAYS = 5
SCAN_MINUTES = 30   # headlines move slowly: searching every 5-minute heartbeat is wasteful and can get us rate-limited
MIN_EVENTS, MIN_WIN, SEEN_CAP = 10, 0.55, 800

def classify(title, p):
    t = title.lower()
    if p["last"] not in t: return 0
    b, s = sum(w in t for w in BUY), sum(w in t for w in SELL)
    return 1 if b > s else -1 if s > b else 0

def all_people(st=None):
    return {**PEOPLE, **((st or {}).get("people_extra") or {})}

def scan_all(news_fn, people=None):
    out = []
    for name, p in (people or PEOPLE).items():
        for title in news_fn(p["query"]):
            d = classify(title, p)
            if d:
                for sym in p["tickers"]:
                    out.append({"id": hashlib.sha1(f"{name}|{title}|{sym}".encode()).hexdigest()[:12], "person": name, "sym": sym, "dir": d, "title": title})
    return out

def update(st, live, now, news_fn):
    """Each heartbeat: log new signals, then score the ones that are 5 days old."""
    P = st["people"]
    last = P.get("scan_at")
    if not last or now - dt.datetime.fromisoformat(last) >= dt.timedelta(minutes=SCAN_MINUTES):
        P["scan_at"] = now.isoformat(timespec="minutes")
        seen = set(P["seen"])
        for e in scan_all(news_fn, all_people(st)):
            if e["id"] in seen or e["sym"] not in live: continue
            seen.add(e["id"]); P["seen"].append(e["id"])
            P["pending"].append({**e, "title": e["title"][:100], "t": now.isoformat(timespec="minutes"), "entry": live[e["sym"]][-1][0], "done": False})
        P["seen"] = P["seen"][-SEEN_CAP:]
    keep = []
    for e in P["pending"]:
        age = (now - dt.datetime.fromisoformat(e["t"])).days
        if age >= HOLD_DAYS and e["sym"] in live:
            signed = e["dir"] * (live[e["sym"]][-1][0] / e["entry"] - 1)   # a correct SELL call = stock fell
            k = P["track"].setdefault(f"{e['person']}|{e['sym']}", {"n": 0, "w": 0, "sum": 0.0})
            k["n"] += 1; k["w"] += int(signed > 0); k["sum"] += signed
        elif age < 30:
            keep.append(e)
    P["pending"] = keep[-150:]

def trusted(st, person, sym):
    k = st["people"]["track"].get(f"{person}|{sym}")
    return bool(k and k["n"] >= MIN_EVENTS and k["w"] / k["n"] >= MIN_WIN and k["sum"] > 0)

def signal(st, sym, now):
    """What the watched people are doing around this stock right now (last 3 days)."""
    total, trust_total, who = 0, 0, []
    for e in st["people"]["pending"]:
        if e["sym"] != sym or (now - dt.datetime.fromisoformat(e["t"])).days > 3: continue
        t = trusted(st, e["person"], sym)
        total += e["dir"]
        if t: trust_total += e["dir"]
        who.append(f"{e['person']} {'buy-ish' if e['dir'] > 0 else 'sell-ish'}{'' if t else ' (not proven yet)'}")
    return {"dir": (trust_total > 0) - (trust_total < 0), "trusted": trust_total != 0, "seen": total,
            "note": "; ".join(who[:3]) if who else "no signals"}
