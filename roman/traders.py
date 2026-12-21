"""The trading office: several traders look at the same trade, talk it over and vote.
They share ONE memory (st["desk"]) and one account. Add a trader by adding one line to TRADERS."""

TRADERS = {  # name: (test, reason if yes, reason if no)
    "Momentum": (lambda q, c: (q["r20"] or 0) > 0 and (q["r60"] or 0) > 0, "it's been climbing", "it's losing steam"),
    "Trend":    (lambda q, c: (q["d50"] or 0) > 0, "above its 50-day average", "below its 50-day average"),
    "Dipper":   (lambda q, c: q["rsi"] < 65, "not overheated", "too hot to buy"),
    "Breakout": (lambda q, c: c[-1] >= 0.98 * max(c[-20:]), "near a 20-day high", "no breakout"),
    "Volume":   (lambda q, c: (q["vx"] or 0) >= 1, "plenty of buyers", "quiet volume"),
    "Careful":  (lambda q, c: q["vol"] <= 0.45, "calm enough", "too jumpy"),
}
PASS = 0.5  # share of the team's weighted vote needed to buy

def desk(st):
    d = st.setdefault("desk", {})
    d.setdefault("record", {}); d.setdefault("talk", [])
    return d

def weight(st, name):
    r = desk(st)["record"].get(name, {"n": 0, "w": 0})
    return (r["w"] + 1) / (r["n"] + 2)

def meet(st, sym, q, closes):
    """Round 1: everyone votes alone. Round 2: a trader with a poor record follows the best one."""
    if not q: return None
    votes, why = {}, {}
    for n, (test, yes, no) in TRADERS.items():
        votes[n] = bool(test(q, closes)); why[n] = yes if votes[n] else no
    own = dict(votes)                       # each trader is scored on their OWN call
    rec = desk(st)["record"]
    proven = [n for n in TRADERS if rec.get(n, {}).get("n", 0) >= 10]
    if proven:
        best = max(proven, key=lambda n: weight(st, n))
        for n in proven:
            if weight(st, n) < 0.45 and votes[n] != votes[best]:
                votes[n] = votes[best]; why[n] = f"going with {best}, better record than me"
    support = sum(weight(st, n) for n in TRADERS if votes[n]) / sum(weight(st, n) for n in TRADERS)
    past = (st.get("lifetime") or {}).get("by_sym", {}).get(sym)
    return {"sym": sym, "votes": own, "support": round(support, 2), "ok": support >= PASS,
            "note": f"team history on {sym}: won {past['w']} of {past['n']}" if past else f"first time the team has traded {sym}",
            "lines": [[n, votes[n], why[n]] for n in TRADERS]}

def post(st, ts, m, result):
    d = desk(st)
    d["talk"] = (d["talk"] + [{"t": ts, "sym": m["sym"], "support": m["support"], "note": m["note"], "lines": m["lines"], "result": result}])[-12:]

def score(st, votes, win):
    """A finished trade: yes on a winner or no on a loser counts as a good call."""
    for n, v in (votes or {}).items():
        r = desk(st)["record"].setdefault(n, {"n": 0, "w": 0})
        r["n"] += 1; r["w"] += int(v == win)
