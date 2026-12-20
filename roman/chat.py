"""Chatting with Roman (Telegram uses this). Chat can answer questions but can never place trades."""
import re
from . import agents as A

SYSTEM = ("You are Roman, a paper-trading bot. Talk like a friendly Australian mate: short, simple sentences, no jargon. "
          "Only use the facts given in the data. If you don't know, say so. You cannot place trades on command and you never tell anyone to use real money. "
          "Be honest about losses.")

def _has(q, *words):
    """Whole-word match, so 'hi' is not found inside 'this' or 'everything', and 'own' not inside 'down'."""
    return any(re.search(r"(?<![a-z'])" + re.escape(w) + r"(?![a-z'])", q) for w in words)

def rules_reply(st, q):
    q = q.lower(); eq = A.equity(st); pos = list(st["positions"])
    if st["dead"]: return "Mate, I'm dead. The account hit zero and I can't come back."
    if _has(q, "hello", "hi", "g'day", "gday"): return "G'day! Roman here. Ask me how I'm going."
    if _has(q, "position", "positions", "holding", "holdings", "own"): return "I'm holding " + ", ".join(pos) + "." if pos else "Nothing right now. Waiting for a good one."
    if _has(q, "why", "last trade", "bought"):
        buys = [x for x in st["log"] if "BUY" in x]
        return buys[-1][:600] if buys else "Haven't made a trade yet. Everything has to pass my team first."
    if _has(q, "stop", "stops", "target", "targets", "stoploss"):
        out = [f"{k}: stop {p['sl']:.4g}, target {p['tp']:.4g}" for k, p in st["positions"].items() if p.get("sl") is not None]
        return ("Here's where I'd sell: " + "; ".join(out) + ".") if out else "Nothing open right now, so no stops or targets yet."
    if _has(q, "lesson", "lessons", "learn", "learned"): return st.get("lessons") or "Still collecting examples. Ask me again in a few days."
    return f"I've got ${eq:,.2f} left, {((eq / st['start'] - 1) * 100):+.1f}% since the start. {len(pos)} open trades."

def lifetime_summary(st):
    lt = st.get("lifetime") or {}
    best = sorted((lt.get("by_sym") or {}).items(), key=lambda kv: kv[1]["pnl"], reverse=True)
    return {"since": lt.get("since"), "closed_trades": lt.get("closed", 0), "wins": lt.get("wins", 0), "total_pnl": lt.get("pnl", 0),
            "best_stocks": [(k, v["pnl"]) for k, v in best[:3]], "worst_stocks": [(k, v["pnl"]) for k, v in best[-3:]] if len(best) > 3 else []}

def context(st):
    eq = A.equity(st)
    return {"alive": not st["dead"], "equity": round(eq, 2), "start": st["start"], "open_positions": {k: round(p["last"] / p["entry"] - 1, 4) for k, p in st["positions"].items()},
            "stops_and_targets": {k: {"stop": round(p["sl"], 4), "target": round(p["tp"], 4), "entry": round(p["entry"], 4), "kind": p.get("kind"), "style": p.get("style")} for k, p in st["positions"].items() if p.get("sl") is not None},
            "last_trades": [{"sym": t["sym"], "side": t["side"], "price": round(t["price"], 2), "pnl": round(t.get("pnl", 0), 2)} for t in st["trades"][-5:]],
            "market": st.get("climate", {}).get("note"), "learned": st.get("lessons", "")[:500], "heads_vs_tails": st.get("experiment", {}),
            "recent_team_notes": [x[:300] for x in st["log"][-3:]], "lifetime_memory": lifetime_summary(st)}

def chat_reply(st, ask_fn, now, q):
    import json
    text = ask_fn(st, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Data: " + json.dumps(context(st)) + "\n\nThey said: " + q[:500]}], now, 300)
    return text or rules_reply(st, q)
