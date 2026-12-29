"""Account consistency check for Roman's heartbeat.

Checks that saved cash, open positions, trade records and lifetime totals agree.
Read-only. Returns plain problem strings; an empty list means everything agrees.
Safe on old or damaged saves: bad data becomes a problem string, not a crash.
"""
import math
from . import config as C


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _whole(x):
    return _num(x) and float(x).is_integer()


def _same(a, b):
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def _money(x):
    return f"${x:,.2f}"


def _tol(closed):
    # Lifetime dollar totals are rounded to cents after each close, so allow small drift.
    return 0.05 + 0.01 * max(0, closed)


def check(st):
    """Return a list of plain problem strings. An empty list means cash, positions,
    trade count and lifetime totals all agree."""
    if not isinstance(st, dict):
        return ["saved state is not an object"]
    problems = []

    def add(msg):
        if msg not in problems:
            problems.append(msg)

    cash, start = st.get("cash"), st.get("start")
    if not _num(cash):
        add("cash is missing or not a number")
    if not _num(start):
        add("start cash is missing or not a number")

    positions = st.get("positions")
    if not isinstance(positions, dict):
        add("positions is not an object")
        positions = None
    trades = st.get("trades")
    if not isinstance(trades, list):
        add("trades is not a list")
        trades = None
    lt = st.get("lifetime")
    if not isinstance(lt, dict):
        add("lifetime is not an object")
        lt = None

    closed = wins = pnl = win_sum = loss_sum = None
    dividends = 0.0
    if lt is not None:
        closed, wins = lt.get("closed", 0), lt.get("wins", 0)
        pnl, win_sum, loss_sum = lt.get("pnl", 0.0), lt.get("win_sum", 0.0), lt.get("loss_sum", 0.0)
        dividends = lt.get("dividends", 0.0)
        if not _num(dividends) or dividends < 0:
            add("lifetime dividends is missing or not a number of zero or more")
            dividends = 0.0
        for label, val in (("closed", closed), ("wins", wins)):
            if not _whole(val) or val < 0:
                add(f"lifetime {label} is not a whole number of zero or more")
        if _whole(closed) and _whole(wins) and wins > closed:
            add("lifetime wins is more than lifetime closed trades")
        for label, val in (("pnl", pnl), ("win_sum", win_sum), ("loss_sum", loss_sum)):
            if not _num(val):
                add(f"lifetime {label} is missing or not a number")
        closed_ok = _whole(closed) and closed >= 0
        wins_ok = _whole(wins) and wins >= 0
        closed_i = int(closed) if closed_ok else 0
        wins_i = int(wins) if wins_ok else None
        tol = _tol(closed_i)
        if _num(pnl) and _num(win_sum) and _num(loss_sum) and abs(pnl - (win_sum + loss_sum)) > tol:
            add(f"lifetime pnl {_money(pnl)} does not match win_sum + loss_sum ({_money(win_sum + loss_sum)})")
        if wins_i is not None and _num(win_sum):
            if wins_i == 0 and abs(win_sum) > 0.05:
                add(f"lifetime win_sum is {_money(win_sum)} but wins is 0")
            elif wins_i > 0 and win_sum <= 0:
                add(f"lifetime win_sum is {_money(win_sum)} but wins is {wins_i}")
        losses_i = (closed_i - wins_i) if (closed_ok and wins_i is not None) else None
        if losses_i is not None and _num(loss_sum):
            if losses_i == 0 and abs(loss_sum) > 0.05:
                add(f"lifetime loss_sum is {_money(loss_sum)} but there are no losing trades")
            elif losses_i > 0 and loss_sum > 0:
                add(f"lifetime loss_sum is {_money(loss_sum)} but there are {losses_i} losing trades")
        by = lt.get("by_sym")
        if not isinstance(by, dict):
            add("lifetime by_sym is not an object")
        elif closed_ok and wins_i is not None and _num(pnl):
            n = w = 0
            summed = 0.0
            bad = False
            for sym, b in by.items():
                if not isinstance(b, dict) or not _whole(b.get("n")) or not _whole(b.get("w")) or not _num(b.get("pnl")):
                    add(f"lifetime by_sym entry {sym} is damaged")
                    bad = True
                    continue
                n += int(b["n"])
                w += int(b["w"])
                summed += b["pnl"]
            if not bad:
                if n != closed_i:
                    add(f"lifetime by_sym counts {n} closed trades but closed is {closed_i}")
                if w != wins_i:
                    add(f"lifetime by_sym counts {w} wins but wins is {wins_i}")
                if abs(summed - pnl) > tol:
                    add(f"lifetime by_sym pnl {_money(summed)} does not match lifetime pnl {_money(pnl)}")

    open_cost = 0.0
    pos_ok = positions is not None
    if positions is not None:
        for sym, p in positions.items():
            if not isinstance(p, dict):
                add(f"position {sym} is not an object")
                pos_ok = False
                continue
            qty, entry = p.get("qty"), p.get("entry")
            if not (_num(qty) and qty > 0 and _num(entry) and entry > 0):
                add(f"position {sym} has an invalid qty or entry price")
                pos_ok = False
                continue
            open_cost += qty * entry * (1 + C.FEE)

    if pos_ok and _num(cash) and _num(start) and _num(pnl) and _whole(closed) and closed >= 0:
        expected = start + pnl + dividends - open_cost
        if abs(cash - expected) > _tol(int(closed)):
            add(f"cash {_money(cash)} does not match start cash plus lifetime pnl plus dividends minus open position cost ({_money(expected)})")

    buys = sells = 0
    sell_pnls = []
    sell_pnls_ok = True
    last_by_sym = {}
    trades_ok = trades is not None
    if trades is not None:
        for i, t in enumerate(trades):
            if not isinstance(t, dict):
                add(f"trade record {i} is not an object")
                trades_ok = False
                continue
            side = t.get("side")
            if side not in ("BUY", "SELL"):
                add(f"trade record {i} has no valid side")
                trades_ok = False
                continue
            sym = t.get("sym")
            if not isinstance(sym, str) or not sym:
                add(f"trade record {i} has no symbol")
                trades_ok = False
            else:
                last_by_sym[sym] = t
            if side == "BUY":
                buys += 1
                qty = t.get("qty")
                if not (_num(qty) and qty > 0):
                    add(f"BUY trade record {i} has an invalid qty")
                    trades_ok = False
            else:
                sells += 1
                if _num(t.get("pnl")):
                    sell_pnls.append(t["pnl"])
                else:
                    add(f"SELL trade record {i} has an invalid pnl")
                    sell_pnls_ok = False

    if positions is not None and trades is not None and trades_ok:
        full = len(trades) >= C.TRADES_KEPT
        for sym, p in positions.items():
            last = last_by_sym.get(sym)
            if last is None:
                if not full:
                    add(f"open position {sym} has no trade record")
                continue
            if last.get("side") != "BUY":
                add(f"open position {sym} has a SELL as its latest trade")
            elif isinstance(p, dict) and _num(p.get("qty")) and _num(last.get("qty")) and not _same(p["qty"], last["qty"]):
                add(f"open position {sym} qty does not match its BUY trade qty")
        for sym, t in last_by_sym.items():
            if t.get("side") == "BUY" and sym not in positions:
                add(f"BUY trade for {sym} has no open position")
        if _whole(closed) and closed >= 0:
            closed_i = int(closed)
            if not full:
                if sells != closed_i:
                    add(f"trade count: {sells} SELL trades but lifetime closed is {closed_i}")
                if buys != closed_i + len(positions):
                    add(f"trade count: {buys} BUY trades for {closed_i} closed and {len(positions)} open positions")
            else:
                if sells > closed_i:
                    add(f"trade count: {sells} SELL trades in the kept list but lifetime closed is {closed_i}")
                if buys > closed_i + len(positions):
                    add(f"trade count: {buys} BUY trades in the kept list for {closed_i} closed and {len(positions)} open positions")
            if not full and sell_pnls_ok and _whole(wins) and _num(pnl) and _num(win_sum) and _num(loss_sum) and len(sell_pnls) == closed_i:
                wins_i = int(wins)
                got_wins = sum(1 for x in sell_pnls if x > 0)
                got_pnl = sum(sell_pnls)
                got_win = sum(x for x in sell_pnls if x > 0)
                got_loss = sum(x for x in sell_pnls if x <= 0)
                tol = _tol(closed_i)
                if got_wins != wins_i:
                    add(f"lifetime wins {wins_i} does not match {got_wins} winning SELL trades")
                if abs(got_pnl - pnl) > tol:
                    add(f"lifetime pnl {_money(pnl)} does not match SELL trade pnl total {_money(got_pnl)}")
                if abs(got_win - win_sum) > tol:
                    add(f"lifetime win_sum {_money(win_sum)} does not match winning SELL trades {_money(got_win)}")
                if abs(got_loss - loss_sum) > tol:
                    add(f"lifetime loss_sum {_money(loss_sum)} does not match losing SELL trades {_money(got_loss)}")

    return problems
