import datetime as dt
"""Roman's team: 2 researchers, 2 checkers, a boss who reads their reports, and 1 trader."""
from . import config as C, signals as S, data as D, risk as RK, journal as J
from .universe import UNIVERSE

def ret(closes, n):
    return closes[-1] / closes[-1 - n] - 1 if len(closes) > n else 0.0

# ---- Researcher 1: finds what moves the stock (suppliers, materials, or the group's other big names)
def researcher_supply_chain(sym, hist_by_sym, watch=None):
    if sym in UNIVERSE:
        _, related, commod = UNIVERSE[sym]
    else:
        related, commod = (watch or {}).get(sym, {}).get("peers", []), []
    parts = [ret([c for c, _ in hist_by_sym[r]], 60) for r in related + commod if r in hist_by_sym and len(hist_by_sym[r]) > 61]
    if not parts:
        return {"agent": "R1 supply-chain", "score": 0.0, "ok": True, "note": "no related names to compare"}
    avg = sum(parts) / len(parts)
    up = sum(p > 0 for p in parts)
    return {"agent": "R1 supply-chain", "score": avg, "ok": avg > 0 and up >= len(parts) / 2,
            "note": f"{up}/{len(parts)} related names/materials up over 60d (avg {avg:+.1%})"}

# ---- whales: a day when dollar volume explodes. Up day = buying, down day = selling.
def whale_flag(hist):
    dv = [c * v for c, v in hist]
    if len(dv) < 70: return None, 0.0
    base = dv[-65:-5]
    mu = sum(base) / len(base)
    sd = (sum((x - mu) ** 2 for x in base) / len(base)) ** 0.5 or 1.0
    found = (None, 0.0)
    for k in range(5, 0, -1):          # most recent spike wins
        z = (dv[-k] - mu) / sd
        if z >= C.WHALE_Z:
            found = ("in" if hist[-k][0] > hist[-k - 1][0] else "out", z)
    return found

# ---- how money is moving overall: banks, fear (VIX), bonds, yields
def money_climate(live):
    def r(s, n=20):
        h = live.get(s); return ret([c for c, _ in h], n) if h and len(h) > n else None
    banks = [x for x in (r("XLF"), r("KBE"), r("KRE")) if x is not None]
    banks_ok = (sum(banks) / len(banks) > -0.03) if banks else True
    vix = live["^VIX"][-1][0] if live.get("^VIX") else None
    bonds, yld = r("TLT"), r("^TNX")
    risk_on = banks_ok and (vix is None or vix < 25)
    note = f"banks {'ok' if banks_ok else 'weak'}, VIX {vix:.0f}" if vix else f"banks {'ok' if banks_ok else 'weak'}"
    if bonds is not None: note += f", bonds {bonds:+.1%} (20d)"
    if yld is not None: note += f", 10y yield moved {yld:+.1%}"
    return {"risk_on": risk_on, "banks_ok": banks_ok, "vix": vix, "note": note}

# ---- Researcher 2: liquidity, money flow, whales, banks, news
def researcher_flow_news(sym, hist, titles, climate=None, people=None):
    closes, vols = [c for c, _ in hist], [v for _, v in hist]
    if len(closes) < 120:
        return {"agent": "R2 flow+news", "score": 0, "ok": False, "note": "not enough history"}
    climate = climate or {"risk_on": True, "note": "no market data"}
    dollar_vol = sum(c * v for c, v in hist[-20:]) / 20
    flow = S.obv_slope(closes, vols)
    vol_trend = (sum(vols[-20:]) / 20) / max(sum(vols[-100:]) / 100, 1)
    ns = D.headline_score(titles)
    whale, z = whale_flag(hist)
    liquid = dollar_vol >= C.MIN_DOLLAR_VOLUME or sym.endswith("=F") or "-USD" in sym
    people = people or {"dir": 0, "trusted": False, "note": "no signals"}
    ok = liquid and flow > 0 and ns >= 0 and whale != "out" and climate["risk_on"] and not (people["trusted"] and people["dir"] < 0)
    pw = "in" if people["trusted"] and people["dir"] > 0 else "out" if people["trusted"] and people["dir"] < 0 else None
    wtxt = f"whale {whale} (x{z:.1f})" if whale else "no whale"
    return {"agent": "R2 flow+news", "score": flow, "ok": ok, "whale": whale, "news": ns, "people": pw, "liquid": liquid, "risk_on": climate["risk_on"],
            "note": f"money {'in' if flow > 0 else 'out'}, volume x{vol_trend:.2f} vs avg, {wtxt}, news {ns}, liquid={liquid}; market: {climate['note']}; people: {people['note']}"}

# ---- Checker 1: replay on the whole history, then past-trade coin-flip trials
def checker_history(rets, rng, stats=None):
    st = stats or S.backtest_stats(rets)
    if st["n"] < C.MIN_PAST_TRADES or st["avg"] <= 0:
        return {"agent": "C1 history", "ok": False, "note": f"past trades {st['n']}, avg {st['avg']:+.2%} - not good enough"}
    flips = []
    for _ in range(C.BACKTEST_FLIPS):
        r = rng.choice(rets)
        flips.append(r > 0)
        if r <= 0: break
    ok = len(flips) == C.BACKTEST_FLIPS and all(flips)
    return {"agent": "C1 history", "ok": ok,
            "note": f"{st['n']} past trades, win rate {st['win_rate']:.0%}, avg {st['avg']:+.2%}; coin-flip trials {['W' if f else 'L' for f in flips]}"}

def equity(state):
    return state["cash"] + sum(p["qty"] * p["last"] for p in state["positions"].values())

# ---- Checker 2: risk and life (the coin flip itself happens in run.py so tails can become learning trades)
def checker_risk(state, sym, price, size_mult=1.0, now=None, plan=None):
    from .guard import earnings_soon
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)     # the heartbeat's clock (or real time when called alone)
    when = earnings_soon(state, sym, now.date().isoformat())
    if when: return {"agent": "C2 risk", "ok": False, "note": f"earnings report on {when}, waiting until it is out"}
    cut = (now - dt.timedelta(days=C.COOLDOWN_DAYS)).isoformat()[:16]
    if any(t["sym"] == sym and t.get("why") == "stop loss" and t["t"] >= cut for t in state.get("trades", [])):
        return {"agent": "C2 risk", "ok": False, "note": "stopped out recently, cooling off"}
    if state["dead"]: return {"agent": "C2 risk", "ok": False, "note": "Roman is dead"}
    if sym in state["positions"]: return {"agent": "C2 risk", "ok": False, "note": "already holding"}
    if len(state["positions"]) >= C.MAX_POSITIONS: return {"agent": "C2 risk", "ok": False, "note": "max positions"}
    eq = equity(state)
    if eq < state["start"] * C.LOW_LIFE: size_mult *= 0.5               # running low on life: be careful
    if eq < state["peak"] * C.DD_BRAKE: size_mult *= 0.5                # 10% below his best: half-size until he recovers
    spend = eq * C.POSITION_PCT * size_mult
    invested = sum(p["qty"] * p["last"] for p in state["positions"].values())
    if eq > 0 and (invested + spend) / eq > C.MAX_EXPOSURE: return {"agent": "C2 risk", "ok": False, "note": f"exposure cap ({C.MAX_EXPOSURE:.0%} invested)"}
    theme = RK.theme_of(state, sym)
    why = RK.check_limits(state, sym, price, spend, plan)
    if why: return {"agent": "C2 risk", "ok": False, "note": why, "theme": theme}
    if state["cash"] < spend: return {"agent": "C2 risk", "ok": False, "note": "not enough cash"}
    return {"agent": "C2 risk", "ok": True, "note": f"size ${spend:,.0f}", "spend": spend, "theme": theme}

# ---- Boss: reads all four reports, sets the size from what Roman has learned
def boss_brief(sym, reports, learned):
    size_mult = 0.5 + learned / 2          # learned 0.5 -> 75% size, 1.0 -> full, 0 -> half
    text = " | ".join(f"{r['agent']}: {r['note']}" for r in reports)
    return {"size_mult": size_mult, "text": f"[Boss: confidence {learned:.0%}] " + text}

# ---- Trader: the only one who touches the (paper) account
def trader_buy(state, sym, price, spend, now, feats=None, plan=None, provider=None, model=None):
    """plan = the stop loss / take profit levels from exits.plan(); they are saved with the position and the BUY record.
    provider/model = the AI that recommended the buy (None when rules alone made the decision)."""
    provider = provider.strip()[:40] if isinstance(provider, str) and provider.strip() else None
    model = model.strip()[:120] if isinstance(model, str) and model.strip() else None
    qty = spend / (price * (1 + C.FEE))
    state["cash"] -= qty * price * (1 + C.FEE)
    pos = {"qty": qty, "entry": price, "last": price, "opened": now, "days": 0, "feats": feats or [],
           "provider": provider, "model": model}
    rec = {"t": now, "sym": sym, "side": "BUY", "price": price, "qty": qty,
           "provider": provider, "model": model}
    if plan:
        pos.update(plan)
        rec.update({"sl": round(plan["sl"], 6), "tp": round(plan["tp"], 6), "style": plan["style"]})
    state["positions"][sym] = pos
    state["trades"].append(rec)

def trader_sell(state, sym, price, now, why):
    p = state["positions"].pop(sym)
    proceeds = p["qty"] * price * (1 - C.FEE)
    state["cash"] += proceeds
    cost = p["qty"] * p["entry"] * (1 + C.FEE)
    pnl = proceeds - cost
    rec = {"t": now, "sym": sym, "side": "SELL", "price": price, "qty": p["qty"], "pnl": pnl, "why": why,
           "provider": p.get("provider"), "model": p.get("model")}
    if cost > 0:
        rec["ret"] = round(pnl / cost, 4)
    state["trades"].append(rec)
    J.note_trade(state, rec)             # keep lifetime per-model totals before the trade list is trimmed
    return pnl
