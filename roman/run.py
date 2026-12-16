import json, os, random, datetime as dt
from zoneinfo import ZoneInfo
from . import config as C, agents as A, data as D, signals as S, learn as L, discovery as X, people as P, llm as LLM, chat as CH, telegram as TG
from .universe import UNIVERSE, all_symbols

STATE = os.path.join(os.path.dirname(__file__), "..", "docs", "state.json")

def new_state():
    return {"cash": C.START_CASH, "start": C.START_CASH, "positions": {}, "trades": [], "log": [],
            "dead": False, "bt": {}, "charts": {}, "peak": C.START_CASH, "equity_curve": [], "updated": None,
            "watch": {}, "groups": [], "climate": {}, "discovery_date": None,
            "learn": {}, "learn_total": 0, "experiment": {}, "shadow": [],
            "people": {"pending": [], "track": {}, "seen": []},
            "brain": LLM.new_brain(), "lessons": "", "lessons_date": None, "tg_offset": 0}

def load():
    base = new_state()
    try:
        with open(STATE) as f: base.update(json.load(f))
    except Exception:
        pass
    return base

def save(st):
    with open(STATE, "w") as f: json.dump(st, f)

def notify(msg, important=False):
    print("NOTIFY:", msg)
    if not important and C.NOTIFY != "all": return      # quiet mode: Roman doesn't talk unless it matters
    tok, owner = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if tok and owner: TG.send(tok, owner, "Roman: " + msg)
    if C.NTFY_TOPIC:
        try:
            import requests
            requests.post(f"https://ntfy.sh/{C.NTFY_TOPIC}", data=msg.encode(), headers={"Title": "Roman"}, timeout=10)
        except Exception as e:
            print("notify failed", e)

def market_open(now):
    """US stocks, New York time (handles summer/winter). `now` is UTC.
    23x5: Sunday 9pm -> Friday 8pm, with a pause 8-9pm Monday-Thursday. 'regular': 9:30am-4pm Mon-Fri."""
    et = now.replace(tzinfo=dt.timezone.utc).astimezone(ZoneInfo("America/New_York"))
    wd, m = et.weekday(), et.hour * 60 + et.minute
    if C.STOCK_HOURS == "regular":
        return wd < 5 and 9 * 60 + 30 <= m < 16 * 60
    if wd == 6: return m >= 21 * 60                       # Sunday: opens 9pm
    if wd <= 3: return not (20 * 60 <= m < 21 * 60)       # Mon-Thu: nightly 8-9pm pause
    if wd == 4: return m < 20 * 60                        # Friday: closes 8pm
    return False                                          # Saturday

def trading_allowed(sym, now):
    kind = UNIVERSE.get(sym, ("stock",))[0]
    if kind == "crypto": return True
    if kind == "future": return now.weekday() < 5
    return market_open(now)

def log(st, msg):
    st["log"] = (st["log"] + [msg])[-200:]

def to_fetch(st):
    s = set(all_symbols()) | set(X.MACRO) | set(X.SECTOR_ETFS)
    for k, w in st["watch"].items():
        s.add(k); s.update(w["peers"])
    return sorted(s)

def exit_reason(r, days):
    return "stop loss" if r <= -C.STOP_LOSS else "take profit" if r >= C.TAKE_PROFIT else "time exit" if days >= C.MAX_HOLD_DAYS else None

def manage_shadows(st, live, now):
    """Tails trades: no money, but Roman still watches how they would have ended and learns from them."""
    keep = []
    for s in st["shadow"]:
        h = live.get(s["sym"])
        if not h: keep.append(s); continue
        r = h[-1][0] / s["entry"] - 1
        if exit_reason(r, (now - dt.datetime.fromisoformat(s["opened"])).days):
            net = r - 2 * C.FEE
            L.update(st, s["feats"], net > 0, "shadow", net)
        else:
            keep.append(s)
    st["shadow"] = keep

def step(st, fetch, now, rng, titles_fn=lambda s: [], holdings_fn=lambda e: {}, screener_fn=lambda n: [], inst_fn=lambda s: 0.0, person_news_fn=lambda q: [], insider_fn=lambda s: 0.0, ask_fn=None):
    """One 5-minute heartbeat. `fetch(sym, period)` returns [(close, volume)]."""
    if st["dead"]: return st
    ts = now.isoformat(timespec="minutes")
    live = {}
    for sym in to_fetch(st):
        try:
            h = fetch(sym, "1y")
            if h: live[sym] = h
        except Exception as e:
            log(st, f"{ts} data error {sym}: {e}")
    # Researcher 1 hunts for new stocks once a day (no permission needed)
    try:
        X.discover(st, live, fetch, holdings_fn, screener_fn, now.date().isoformat())
        for k, w in st["watch"].items():
            if k not in live:
                try: live[k] = fetch(k, "1y")
                except Exception: pass
            for p in w["peers"]:
                if p not in live:
                    try: live[p] = fetch(p, "1y")
                    except Exception: pass
    except Exception as e:
        log(st, f"{ts} discovery error: {e}")
    climate = A.money_climate(live)
    st["climate"] = climate
    try:
        P.update(st, live, now, person_news_fn)
    except Exception as e:
        log(st, f"{ts} people-watch error: {e}")
    # trader: manage exits
    for sym, p in list(st["positions"].items()):
        if sym in live:
            price = live[sym][-1][0]
            p["last"] = price
            p["days"] = (now - dt.datetime.fromisoformat(p["opened"])).days
            why = exit_reason(price / p["entry"] - 1, p["days"])
            if why:
                feats = p.get("feats", [])
                pnl = A.trader_sell(st, sym, price, ts, why)
                L.update(st, feats, pnl > 0, "real", pnl / (p["qty"] * p["entry"]))
                notify(f"Sold {sym} ({why}) {'gain' if pnl > 0 else 'loss'} ${pnl:,.2f}")
    manage_shadows(st, live, now)
    if ask_fn:
        try: LLM.lessons(st, ask_fn, now)
        except Exception as e: log(st, f"{ts} lessons error: {e}")
    ai_budget = [C.MAX_VERDICTS_PER_RUN]
    eq = A.equity(st)
    st["peak"] = max(st["peak"], eq)
    if eq <= 0:
        st["dead"] = True; st["positions"] = {}; st["cash"] = 0
        notify("Roman has died. Account hit zero. He will not come back.", important=True)
        return st
    # entries: the whole universe plus everything Roman found himself
    taken = {s["sym"] for s in st["shadow"]}
    for sym in list(UNIVERSE) + [w for w in st["watch"] if w not in UNIVERSE]:
        if sym not in live or sym in taken or not trading_allowed(sym, now): continue
        bt = st["bt"].get(sym)
        if not bt or bt["date"] != now.date().isoformat():
            try:
                full = fetch(sym, "max")
            except Exception as e:
                log(st, f"{ts} history error {sym}: {e}"); continue
            c, v = [x[0] for x in full], [x[1] for x in full]
            bt = {"date": now.date().isoformat(), "rets": [round(r, 5) for r in S.past_trades(c, v)][-500:], "years": round(len(full) / 252, 1)}
            st["bt"][sym] = bt
        hist = live[sym]
        price = hist[-1][0]
        r1 = A.researcher_supply_chain(sym, live, st["watch"])
        psig = P.signal(st, sym, now)
        r2 = A.researcher_flow_news(sym, hist, titles_fn(sym), climate, psig)
        c1 = A.checker_history(bt["rets"], rng)
        if not (r1["ok"] and r2["ok"] and c1["ok"]): continue
        f = L.feats(r1, r2, st["watch"].get(sym, {}).get("leader", False))
        if not L.allowed(st, f):
            log(st, f"{ts} {sym} vetoed: reasons {f} mostly lost before (score {L.score(st, f):.0%})")
            continue
        ai = None
        if ask_fn:
            try:
                packet = {"symbol": sym, "price": round(price, 2), "team_notes": [r1["note"], r2["note"], c1["note"]], "headlines": titles_fn(sym)[:6], "roman_lessons": st.get("lessons", "")[:400]}
                ai = LLM.verdict(st, ask_fn, now, sym, packet, ai_budget)
            except Exception as e:
                log(st, f"{ts} AI error (carrying on without it): {e}")
        if ai and ai["action"] == "skip" and ai["confidence"] >= C.AI_VETO_CONFIDENCE:
            log(st, f"{ts} {sym} AI veto ({ai['confidence']:.0%}): {ai['reason']}")
            continue
        if ai and ai["action"] == "buy": f = f + ["ai_yes"]
        learned = L.score(st, f)
        boss = A.boss_brief(sym, [r1, r2, c1], learned)
        inst = inst_fn(sym)
        ins = insider_fn(sym)
        if ai: boss["text"] += f" | AI says {ai['action']} ({ai['confidence']:.0%}): {ai['reason']}"
        boss["text"] += f" | big funds net change {inst:+.1%}, insiders {'buying' if ins > 0 else 'selling' if ins < 0 else 'quiet'}"
        if sym in st["positions"]: continue
        heads = (rng.random() < 0.5) if C.LIVE_FLIP else True
        if not heads:
            st["shadow"].append({"sym": sym, "entry": price, "opened": ts, "feats": f})
            log(st, f"{ts} coin flip TAILS on {sym}: tracking it without money so Roman can learn. {boss['text']}")
            continue
        c2 = A.checker_risk(st, sym, price, boss["size_mult"])
        if not c2["ok"]:
            log(st, f"{ts} {sym} passed research but blocked: {c2['note']}"); continue
        A.trader_buy(st, sym, price, c2["spend"], ts, f)
        log(st, f"{ts} coin flip HEADS: BUY {sym} @ {price:.2f} ({c2['note']}) :: {boss['text']}")
        notify(f"Bought {sym} at {price:.2f}")
    st["charts"] = {s: {"close": [round(c, 2) for c, _ in h[-90:]], "vol": [int(v) for _, v in h[-90:]]}
                    for s, h in live.items() if s in UNIVERSE or s in st["watch"]}
    st["equity_curve"] = (st["equity_curve"] + [[ts, round(A.equity(st), 2)]])[-2000:]
    st["updated"] = ts
    return st

def main():
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    st = load()
    st = step(st, D.history, now, random.Random(), D.news, D.holdings, D.screener, D.institutional_change, D.person_news, D.insider_net, LLM.ask)
    tok = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not tok: print("TELEGRAM: no bot token found (secret TELEGRAM_BOT_TOKEN missing or not passed in roman.yml)")
    if tok:
        TG.poll(st, tok, os.environ.get("TELEGRAM_CHAT_ID", ""), lambda q: CH.chat_reply(st, LLM.ask, now, q))
    st["brain_status"] = LLM.status(st)
    save(st)

if __name__ == "__main__":
    main()
