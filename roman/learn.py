"""Roman learns from every trade: the ones he takes (heads) and the ones he skips (tails, tracked as 'shadow' trades)."""
from . import config as C
FEATURES = ["supply_up", "whale_in", "flow_in", "news_pos", "risk_on", "group_leader", "people_in", "ai_yes", "explore"]

def feats(r1, r2, leader):
    f = {"supply_up": r1["score"] > 0, "whale_in": r2.get("whale") == "in", "flow_in": r2["score"] > 0,
         "news_pos": r2.get("news", 0) > 0, "risk_on": r2.get("risk_on", False), "group_leader": leader,
         "people_in": r2.get("people") == "in"}
    return [k for k, v in f.items() if v]

def update(st, f, win, kind, pnl_pct):
    for k in f:
        d = st["learn"].setdefault(k, {"n": 0, "w": 0}); d["n"] += 1; d["w"] += int(win)
    st["learn_total"] += 1
    e = st["experiment"].setdefault(kind, {"n": 0, "w": 0, "sum": 0.0})
    e["n"] += 1; e["w"] += int(win); e["sum"] += pnl_pct

def score(st, f):
    """0..1 : how often trades with these same reasons actually won (starts at 0.5 = no idea)."""
    ps = [(d["w"] + 1) / (d["n"] + 2) for k in f if (d := st["learn"].get(k))]
    return sum(ps) / len(ps) if ps else 0.5

def allowed(st, f):
    if st["learn_total"] < C.MIN_LEARN_SAMPLES: return True   # still exploring
    return score(st, f) >= C.MIN_LEARNED_SCORE

def take_prob(learned):
    """The weighted coin. A trade that passed every check is taken most of the time; the rest become tracked
    'control' trades so Roman keeps measuring whether his research really beats luck. Proven reasons -> heads more often."""
    k = max(0.0, min(1.0, (learned - 0.4) / 0.4))
    return C.TAKE_PROB_MIN + (C.TAKE_PROB_MAX - C.TAKE_PROB_MIN) * k
