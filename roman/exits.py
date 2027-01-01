"""Stop loss and take profit for every trade.

Every buy gets a planned stop (sell if it falls this far) and a target (sell and take the money here) the moment it is bought.
The levels are scaled to the stock's own typical daily move, so calm stocks get tight stops and wild coins get room.
Different kinds of trade get different levels: stocks, crypto and futures each have their own profile (config.EXIT_PROFILES),
daily "explore" trades are tighter and quicker, and trades with proven reasons are given more room to run.
Near the target a trailing stop follows the highest price reached, so a reversal keeps part of the gain."""
from . import config as C, signals as S
from .universe import UNIVERSE

def kind_of(sym):
    k = UNIVERSE.get(sym, (None,))[0]
    if k: return k
    return "crypto" if sym.endswith("-USD") else "future" if sym.endswith("=F") else "stock"

def plan(sym, entry, closes, style="standard"):
    """Planned levels for a new trade. style: 'standard', 'explore' (daily trade, no coin flip) or 'conviction' (proven reasons)."""
    kind = kind_of(sym); prof = C.EXIT_PROFILES[kind]
    dm = S.daily_move(closes)
    risk = dm * prof["sl_dm"] if dm else C.STOP_LOSS            # no price history to measure: fall back to the old fixed 8%
    rr = prof["rr"]
    if style == "explore":
        risk *= C.EXPLORE_SL_SCALE; rr = C.EXPLORE_RR
    elif style == "conviction":
        rr += C.CONVICTION_RR_BONUS
    risk = max(prof["sl_min"], min(prof["sl_max"], risk))
    trail_r = round(max(0.5, rr - C.TRAIL_BEFORE_TARGET_R), 2)
    trail_dist = round(entry * dm * prof["trail_dm"], 6) if dm and prof.get("trail_dm") else None
    return {"kind": kind, "style": style, "rr": round(rr, 2), "risk": round(risk, 4), "be_r": prof["be_r"],
            "sl": entry * (1 - risk), "sl0": entry * (1 - risk), "tp": entry * (1 + risk * rr), "be": False,
            "trail_r": trail_r, "trail_dist": trail_dist, "peak": entry}

def style_for(feats, learned):
    if "explore" in feats: return "explore"
    return "conviction" if learned >= C.CONVICTION_SCORE or "whale_in" in feats else "standard"

def check(p, price, days):
    """Should this trade be sold now? Returns the reason, or None. Also moves the stop up to break-even once the trade is
    far enough in profit. Works on positions and on tracked 'tails' trades; anything without planned levels uses the old fixed 8%/16%."""
    entry = p["entry"]
    if p.get("sl") is None or p.get("tp") is None:
        r = price / entry - 1
        return "stop loss" if r <= -C.STOP_LOSS else "take profit" if r >= C.TAKE_PROFIT else "time exit" if days >= C.MAX_HOLD_DAYS else None
    risk0 = entry - p["sl0"] if p.get("sl0") is not None else entry - p["sl"]
    if price >= p["tp"]: return "take profit"                 # target reached: sell, no need to move the stop
    if p.get("be_r") and not p.get("be") and price >= entry + p["be_r"] * risk0:
        p["sl"] = max(p["sl"], entry * (1 + 2 * C.FEE)); p["be"] = True      # can no longer turn into a loss (fees included)
    if p.get("trail_dist") and p.get("trail_r") is not None and risk0 > 0:
        peak = max(p.get("peak", entry), price)
        p["peak"] = peak
        if peak >= entry + p["trail_r"] * risk0:
            trail = peak - p["trail_dist"]
            if trail > p["sl"]:
                p["sl"] = trail; p["trailing"] = True     # only ever moves up; locks in part of the gain
    if price <= p["sl"]:
        if p.get("trailing") and p["sl"] > entry * (1 + 2 * C.FEE): return "trailing stop"
        return "breakeven stop" if p.get("be") else "stop loss"
    return "time exit" if days >= C.MAX_HOLD_DAYS else None

def replay(sym, closes, vols):
    """Past entry signals, sold by the SAME stop/target/time rules Roman uses today (daily closing prices, fees included)."""
    rets, i, h = [], 200, C.MAX_HOLD_DAYS
    while i + h < len(closes):
        if not S.is_entry(closes, vols, i):
            i += 1; continue
        p = {"entry": closes[i]}
        attach(p, plan(sym, closes[i], closes[i - C.DM_DAYS:i + 1]))
        for d in range(1, h + 1):
            if check(p, closes[i + d], d): break
        rets.append(closes[i + d] / closes[i] - 1 - 2 * C.FEE)
        i += h
    return rets

def levels_text(p):
    if p.get("sl") is None: return ""
    return f"stop {p['sl']:.4g} (-{p['risk']:.1%}), target {p['tp']:.4g} (+{p['risk'] * p['rr']:.1%}), {p['kind']}/{p['style']}"

def attach(p, plan_):
    """Copy a plan onto a position or tracked trade."""
    if plan_: p.update(plan_)
    return p
