"""Daily scorecard: one account-value snapshot per day, and a plain summary of how Roman is going.

The dashboard shows these four things in one place:
  * Roman's return against the S&P 500 (from the same window as the guard scoreboard),
  * how far the account is below its peak,
  * lifetime win rate,
  * average win and average loss in dollars.
Missing data is None, so the dashboard can show a dash instead of a made-up zero.
"""
import datetime as dt, math
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
MAX_DAYS = 4000     # about 11 years of daily snapshots; one row per day, newest last


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _equity(st):
    return st.get("cash", 0.0) + sum(p.get("qty", 0.0) * p.get("last", p.get("entry", 0.0))
                                     for p in (st.get("positions") or {}).values())


def record(st, equity, now=None):
    """Save one account-value snapshot for the New York day. A later run on the same day updates today's value."""
    if not _num(equity):
        return None
    now = now or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    day = now.astimezone(NY).date().isoformat()
    daily = st.get("equity_daily")
    if not isinstance(daily, list):
        daily = []
        st["equity_daily"] = daily
    row = [day, round(float(equity), 2)]
    if daily and isinstance(daily[-1], list) and daily[-1] and daily[-1][0] == day:
        daily[-1] = row
    else:
        daily.append(row)
    del daily[:-MAX_DAYS]
    return day


def summary(st):
    """The numbers for the Daily scorecard card. Safe on old saves with missing sections."""
    eq = _equity(st)
    start = float(st["start"]) if _num(st.get("start")) else 0.0
    bench = st.get("bench") if isinstance(st.get("bench"), dict) else {}
    roman = float(bench["roman"]) if _num(bench.get("roman")) else (eq / start - 1 if start > 0 else None)
    spy = float(bench["spy"]) if _num(bench.get("spy")) else None
    edge = roman - spy if _num(roman) and _num(spy) else None
    peak_vals = [float(x) for x in (st.get("peak"), eq, start) if _num(x) and x > 0]
    peak = max(peak_vals) if peak_vals else None
    from_peak = eq / peak - 1 if peak else None
    daily = st.get("equity_daily") if isinstance(st.get("equity_daily"), list) else []
    rows = [r for r in daily if isinstance(r, list) and len(r) >= 2]
    lt = st.get("lifetime") if isinstance(st.get("lifetime"), dict) else {}
    closed = int(lt.get("closed") or 0)
    wins = int(lt.get("wins") or 0)
    losses = max(0, closed - wins)
    win_sum = float(lt.get("win_sum") or 0.0)
    loss_sum = float(lt.get("loss_sum") or 0.0)

    def rnd(v, places=4):
        return round(v, places) if _num(v) else None

    return {
        "as_of": rows[-1][0] if rows and isinstance(rows[-1][0], str) else None,
        "days": len(rows),
        "equity": rnd(eq, 2),
        "peak": rnd(peak, 2),
        "from_peak": rnd(from_peak, 4),
        "roman": rnd(roman, 4),
        "spy": rnd(spy, 4),
        "edge": rnd(edge, 4),
        "since": bench.get("since") if isinstance(bench.get("since"), str) else None,
        "closed": closed,
        "wins": wins,
        "losses": losses,
        "win_rate": rnd(wins / closed, 4) if closed else None,
        "avg_win": rnd(win_sum / wins, 2) if wins else None,
        "avg_loss": rnd(loss_sum / losses, 2) if losses else None,
    }
