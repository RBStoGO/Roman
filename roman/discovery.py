"""Researcher 1's hunting ground: find the groups that are working, then the stocks driving them."""

SECTOR_ETFS = ["XLK", "XLE", "XLF", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC", "SMH", "XBI", "KRE",
               "SOXX", "IGV", "ITA", "XME", "GDX", "URA", "LIT", "TAN", "ICLN", "XHB", "IYT", "KWEB"]
MACRO = ["^VIX", "^TNX", "TLT", "KBE", "XLF", "KRE"]   # fear, yields, bonds, banks

def _ret(h, n):
    return h[-1][0] / h[-1 - n][0] - 1 if len(h) > n else None

def rank_groups(live):
    """Groups sorted by 60-day return, with volume trend (rising volume = money piling in)."""
    out = []
    for e in SECTOR_ETFS:
        h = live.get(e)
        r = _ret(h, 60) if h else None
        if r is None: continue
        v = [x[1] for x in h]
        vt = (sum(v[-20:]) / 20) / max(sum(v[-100:]) / min(len(v), 100), 1)
        out.append({"etf": e, "ret60": r, "vol_trend": vt})
    return sorted(out, key=lambda g: g["ret60"], reverse=True)

def contributors(weights, hist_by_sym):
    """Which holdings are doing the pushing: weight x 60-day return."""
    rows = []
    for s, w in weights.items():
        r = _ret(hist_by_sym.get(s) or [], 60)
        if r is not None: rows.append({"sym": s, "contrib": w * r, "ret60": r})
    return sorted(rows, key=lambda x: x["contrib"], reverse=True)

def discover(st, live, fetch, holdings_fn, screener_fn, today, top_groups=5, per_group=8, extra=15, cap=60):
    """Runs once a day. Fills st['watch'] with stocks Roman found himself."""
    if st.get("discovery_date") == today: return {}
    old = set(st.get("watch", {}))
    groups = rank_groups(live)
    st["groups"] = groups[:8]
    watch = {}
    for g in groups[:top_groups]:
        if g["ret60"] <= 0: continue
        w = holdings_fn(g["etf"])
        top = dict(sorted(w.items(), key=lambda kv: kv[1], reverse=True)[:10])
        hist = {}
        for s in top:
            try: hist[s] = fetch(s, "1y")
            except Exception: pass
        rows = contributors(top, hist)
        for k, row in enumerate(rows[:per_group]):
            if row["contrib"] <= 0: continue
            peers = [r["sym"] for r in rows if r["sym"] != row["sym"]][:5]
            watch[row["sym"]] = {"group": g["etf"], "peers": peers, "leader": k < 3,
                                 "reason": f"{g['etf']} up {g['ret60']:+.1%} in 60d; {row['sym']} is pushing it ({row['ret60']:+.1%})"}
    for name in ("most_actives", "day_gainers", "growth_technology_stocks", "small_cap_gainers", "undervalued_growth_stocks"):
        for s in screener_fn(name)[:extra]:
            watch.setdefault(s, {"group": name, "peers": [], "leader": False, "reason": f"showed up on Yahoo's {name} list"})
    st["watch"] = dict(list(watch.items())[:cap])
    st["discovery_date"] = today
    return {k: v for k, v in st["watch"].items() if k not in old}
