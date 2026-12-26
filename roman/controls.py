"""Owner controls from Telegram: pause or resume buying, send the weekly report on demand, close all open
positions, and a button menu.

Only the owner's Telegram chat can use these (`telegram.poll` checks the chat id before calling these
functions). Normal chat messages and the AI can never use them: only these exact commands and buttons do.
The controls change Roman's paper account and his `paused` switch; they never touch real money.
"""
import datetime as dt, re
from . import agents as A, journal as J, learn as L, traders as T

PAUSE_PHRASES = {"pause", "pause buying", "pause buys", "pause trading", "stop buying", "stop buys", "halt buying",
                 "no new buys"}
RESUME_PHRASES = {"resume", "resume buying", "resume buys", "resume trading", "unpause", "unpause buying",
                  "start buying", "continue buying", "buy again"}
CLOSE_PHRASES = {"close all", "close all positions", "close everything", "close every position", "sell all",
                 "sell everything", "sell all positions", "flatten", "exit all", "closeall", "close positions"}
MENU_PHRASES = {"menu", "buttons", "controls", "control menu", "pause button", "show buttons", "show menu",
                "start", "help"}
STATUS_PHRASES = {"status", "control status"}
REPORT_PHRASES = {"report", "weekly report", "week report", "weekly summary", "week summary", "send report",
                  "send the report", "show report", "show the report"}


def _norm(text):
    t = str(text or "").strip().lower()
    if not t:
        return ""
    t = t.split("\n", 1)[0].strip()
    if t.startswith("/"):
        t = t[1:]
        t = re.sub(r"@\w+", "", t, count=1)      # /pause@RomanBot
    t = t.replace("_", " ").replace("-", " ")
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    words = t.split()
    while words and words[0] in ("please", "roman"):
        words.pop(0)
    while words and words[-1] in ("please", "roman"):
        words.pop()
    return " ".join(words)


def parse_command(text):
    """Return pause / resume / close_all / menu / status for a control command, else None."""
    t = _norm(text)
    if t in PAUSE_PHRASES:
        return "pause"
    if t in RESUME_PHRASES:
        return "resume"
    if t in CLOSE_PHRASES:
        return "close_all"
    if t in MENU_PHRASES:
        return "menu"
    if t in STATUS_PHRASES:
        return "status"
    if t in REPORT_PHRASES:
        return "report"
    return None


def _ts(now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is not None:
        now = now.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return now.isoformat(timespec="minutes")


def _money(x):
    return ("-$" if x < 0 else "$") + f"{abs(x):,.2f}"


def _log(st, msg):
    st["log"] = [str(x)[:700] for x in ((st.get("log") or []) + [msg])[-40:]]


def status_text(st):
    paused = bool(st.get("paused"))
    pos = st.get("positions") or {}
    eq = A.equity(st) if isinstance(st.get("positions"), dict) else 0.0
    line = "Buying is PAUSED." if paused else "Buying is ON."
    if paused and st.get("paused_at"):
        line += f" Paused since {st['paused_at']} UTC."
    return f"{line} Open positions: {len(pos)}. Account value {_money(eq)}. Send /menu for buttons."


def menu(st):
    """Message text and inline buttons for the Telegram control menu."""
    pos = st.get("positions") or {}
    eq = A.equity(st) if isinstance(st.get("positions"), dict) else 0.0
    paused = bool(st.get("paused"))
    if paused and st.get("paused_at"):
        status = f"Buying is PAUSED since {st['paused_at']} UTC."
    else:
        status = "Buying is PAUSED." if paused else "Buying is ON."
    text = (f"Roman controls\n{status}\nOpen positions: {len(pos)} · account {_money(eq)}\n"
            "Tap a button, or send /pause, /resume, /report, /closeall or /menu.")
    keyboard = {"inline_keyboard": [
        [{"text": "Pause buying", "callback_data": "pause"}, {"text": "Resume buying", "callback_data": "resume"}],
        [{"text": "Weekly report", "callback_data": "report"}],
        [{"text": "Close all positions", "callback_data": "close_all"}]]}
    return {"text": text, "reply_markup": keyboard}


def _record_manual_close(st, sym, pnl):
    """Same lifetime totals as run.record_close, but a manual close is not counted as a stop/target/time exit."""
    lt = st.setdefault("lifetime", {})
    lt["closed"] = int(lt.get("closed") or 0) + 1
    lt["wins"] = int(lt.get("wins") or 0) + int(pnl > 0)
    lt["pnl"] = round(float(lt.get("pnl") or 0.0) + pnl, 2)
    if pnl > 0:
        lt["win_sum"] = round(float(lt.get("win_sum") or 0.0) + pnl, 2)
    else:
        lt["loss_sum"] = round(float(lt.get("loss_sum") or 0.0) + pnl, 2)
    b = lt.setdefault("by_sym", {}).setdefault(sym, {"n": 0, "w": 0, "pnl": 0.0})
    b["n"] += 1
    b["w"] += int(pnl > 0)
    b["pnl"] = round(b["pnl"] + pnl, 2)


def close_all(st, now=None):
    """Close every open position at its last known price and keep lifetime totals in step."""
    ts = _ts(now)
    positions = st.get("positions") or {}
    if not positions:
        return "No open positions to close."
    closed_n, total, sold = 0, 0.0, []
    for sym, p in list(positions.items()):
        if not isinstance(p, dict):
            continue
        px = p.get("last") if isinstance(p.get("last"), (int, float)) and p.get("last") > 0 else p.get("entry")
        if not isinstance(px, (int, float)) or px <= 0:
            continue
        closed = dict(p)
        pnl = A.trader_sell(st, sym, px, ts, "closed by owner")
        cost = (closed.get("qty") or 0) * (closed.get("entry") or 0)
        try:
            L.update(st, closed.get("feats", []), pnl > 0, "real", pnl / cost if cost else 0.0)
        except Exception:
            pass
        try:
            T.score(st, closed.get("votes"), pnl > 0)
        except Exception:
            pass
        _record_manual_close(st, sym, pnl)
        closed_n += 1
        total += pnl
        sold.append(sym)
    if not closed_n:
        return "Could not close any positions: no current price."
    note = (f"Closed {closed_n} position{'' if closed_n == 1 else 's'} at last known prices "
            f"({', '.join(sold)[:160]}). Net {'gain' if total >= 0 else 'loss'} of {_money(abs(total))}.")
    _log(st, f"{ts} Closed {closed_n} position(s) from Telegram. Net {_money(total)}.")
    if not st.get("paused"):
        note += " Buying is still on. Send /pause to stop new buys."
    return note


def apply(st, action, now=None):
    """Run one control action and return the reply text (or the menu dict for action 'menu')."""
    ts = _ts(now)
    if action == "menu":
        return menu(st)
    if action == "status":
        return status_text(st)
    if action == "report":
        return J.weekly_text(st, now)      # same text as the Monday report; does not mark the week as sent
    if action == "pause":
        if st.get("paused"):
            return (f"Buying is already paused (since {st.get('paused_at') or 'earlier'}). "
                    "Open trades still follow their stops and targets.")
        st["paused"] = True
        st["paused_at"] = ts
        _log(st, f"{ts} Buying paused by owner (Telegram). Open trades still have their stops and targets.")
        return "Buying paused. Roman will not open new buys. Open trades still follow their stops and targets. Send /menu for buttons."
    if action == "resume":
        if not st.get("paused"):
            return "Buying is already on."
        st["paused"] = False
        st["paused_at"] = None
        _log(st, f"{ts} Buying resumed by owner (Telegram).")
        return "Buying resumed. Roman can open new buys again."
    if action == "close_all":
        return close_all(st, now)
    return "Unknown control. Send /menu for buttons."


def handle_text(st, text, now=None):
    """If the owner sent a control command, run it and return the reply (text or menu dict). Else None."""
    action = parse_command(text)
    if action is None:
        return None
    return apply(st, action, now)
