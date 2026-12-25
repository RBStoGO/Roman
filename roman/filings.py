"""Filings reader: free public SEC EDGAR data. Information only, it never places or blocks a trade."""
import os, re, json, html, time, datetime as dt, urllib.request

UA = os.environ.get("SEC_USER_AGENT") or "Roman research RBStoGO@users.noreply.github.com"
FACTS = {"Revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
         "Profit": ["NetIncomeLoss"], "Profit per share": ["EarningsPerShareDiluted"],
         "Cash": ["CashAndCashEquivalentsAtCarryingValue"], "Long-term debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
         "Operating cash flow": ["NetCashProvidedByUsedInOperatingActivities"],
         "Contracted, not yet delivered": ["RevenueRemainingPerformanceObligation"],
         "Unsold inventory": ["InventoryNet"], "Shares (diluted)": ["WeightedAverageNumberOfDilutedSharesOutstanding"]}
FLAGS = ["going concern", "material weakness", "restatement", "subpoena", "wells notice", "covenant", "impairment", "class action", "cybersecurity incident", "customer concentration"]

def get(url):
    time.sleep(0.2)  # SEC limits how fast you may ask
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30) as r:
        return r.read().decode("utf-8", "replace")

def day(s): return dt.date.fromisoformat(s)

def compare(gaap, tags, today=None):
    """Newest reported value against the same-length period a year earlier."""
    rows = [x for t in tags for u in gaap.get(t, {}).get("units", {}).values() for x in u if x.get("form") in ("10-K", "10-Q")]
    if not rows: return None
    length = lambda x: (day(x["end"]) - day(x["start"])).days if x.get("start") else 0
    end = max(x["end"] for x in rows)
    now = min((x for x in rows if x["end"] == end), key=length)
    old = [x for x in rows if 350 <= (day(end) - day(x["end"])).days <= 380 and abs(length(x) - length(now)) <= 15]
    if not old or ((today or dt.date.today()) - day(end)).days > 500: return None
    b = old[-1]["val"]
    return {"now": now["val"], "before": b, "end": end, "was": old[-1]["end"], "chg": round((now["val"] - b) / abs(b), 3) if b else None}

def fine_print(page):
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))
    out = {}
    for s in re.split(r"(?<=[.;]) ", text):
        for f in FLAGS:
            if f in s.lower() and f not in out: out[f] = s.strip()[:300]
    return out

def read_company(cik, fetch=get, today=None):
    sub = json.loads(fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
    r = sub["filings"]["recent"]
    rows = [{"form": f, "date": d, "items": i, "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{a.replace('-', '')}/{p}"}
            for f, d, i, a, p in zip(r["form"], r["filingDate"], r["items"], r["accessionNumber"], r["primaryDocument"])]
    gaap = json.loads(fetch(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")).get("facts", {}).get("us-gaap", {})
    facts = [{"label": k, **c} for k, t in FACTS.items() if (c := compare(gaap, t, today))]
    flags, main = [], next((x for x in rows if x["form"] in ("10-K", "10-Q")), None)
    if main:
        prev = next((x for x in rows if x["form"] == main["form"] and x["date"] < main["date"]), None)
        new, old = fine_print(fetch(main["url"])), fine_print(fetch(prev["url"])) if prev else {}
        flags = [{"word": k, "text": v, "new": bool(prev) and k not in old, "url": main["url"]} for k, v in new.items()]
    return {"name": sub.get("name"), "facts": facts, "flags": flags,
            "news": [x for x in rows if x["form"] in ("10-K", "10-Q", "8-K")][:5],
            "insiders": [x for x in rows if x["form"] == "4"][:5]}

def update(st, symbols, now, fetch=get):
    """Read ONE stock per heartbeat, oldest first; each stock is re-read once a day."""
    box = st.setdefault("filings", {})
    syms = [s for s in dict.fromkeys(list(st.get("positions", {})) + list(symbols)) if not re.search(r"-USD|=|\^", s)]
    stale = (now - dt.timedelta(hours=24)).isoformat()
    due = sorted((s for s in syms if box.get(s, {}).get("checked", "") < stale), key=lambda s: box.get(s, {}).get("checked", ""))
    if not due: return
    sym = due[0]
    try:
        ids = {x["ticker"]: x["cik_str"] for x in json.loads(fetch("https://www.sec.gov/files/company_tickers.json")).values()}
        entry = read_company(ids[sym], fetch, now.date()) if sym in ids else {"facts": [], "name": "No company filings (fund or unlisted)"}
    except Exception as e:
        entry = {**box.get(sym, {}), "problem": str(e)[:120]}
    else:
        entry.pop("problem", None)
    box[sym] = {**entry, "checked": now.isoformat()}

SERIOUS = {"going concern", "material weakness", "restatement", "subpoena", "wells notice"}

def record_and_alert(st, now, notify):
    """Note what the filings showed on each new buy, and warn about new serious fine print on held stocks."""
    box = st.get("filings", {})
    for t in st.get("trades", []):
        c = box.get(t["sym"])
        if t["side"] != "BUY" or "filing_warnings" in t or not c or "flags" not in c: continue
        if now - dt.datetime.fromisoformat(str(t["t"])[:19]) <= dt.timedelta(days=2):
            t["filing_warnings"] = sorted(f["word"] for f in c["flags"] if f["word"] in SERIOUS)
    sent = st.setdefault("filings_alerted", [])
    for sym in st.get("positions", {}):
        for f in box.get(sym, {}).get("flags", []):
            key = f"{sym}|{f['word']}|{f['url']}"
            if f["new"] and f["word"] in SERIOUS and key not in sent:
                notify(f"Check {sym}: its latest report newly mentions '{f['word']}'. It may be harmless, read it: {f['url']}", important=True)
                sent.append(key)
    del sent[:-200]
