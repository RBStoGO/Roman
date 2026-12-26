"""Replay lab: test Roman's rules on saved daily price history, away from the paper account.

Save price history first (daily open, high, low, close and volume):
    python -m roman.replay fetch
Then replay the current rules and compare them with a random-entry baseline:
    python -m roman.replay run
Try a rule change, for example a trailing stop or a nearer target:
    python -m roman.replay run --trail-dm 2.5 --rr-add -0.5

The rules here match Roman's live rules by default: same entry signal, same stop and target plan,
same break-even stop, same fees. The lab adds what the live paper bot cannot see with only closes:
worse fill prices (slippage), entry at the next day's open, the day's high and low, and a stop that
gaps down filling at the open. It never reads or writes docs/state.json, so it cannot touch the
paper account. When a change wins in the lab, you still have to move it into config.py or exits.py.
"""
import argparse, datetime as dt, json, math, os, random, statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import quote

from . import config as C, exits as XT, signals as S
from .universe import UNIVERSE

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_HISTORY = os.path.join(ROOT, "replay_history.json")
WARMUP = 200            # bars needed before the first entry signal (the 200-day average)
DEFAULT_SLIP = 0.001    # 0.1% worse fill on every buy and sell
D, O, H, L, CL, V = 0, 1, 2, 3, 4, 5     # bar positions: date, open, high, low, close, volume


@dataclass(frozen=True)
class Rules:
    """The rules the lab replays. Defaults copy Roman's live rules; change one field to test a variant."""
    fee: float = C.FEE
    slip: float = DEFAULT_SLIP
    max_hold: int = C.MAX_HOLD_DAYS
    sl_mult: float = 1.0       # scale the planned stop distance (1.0 = the live plan)
    rr_add: float = 0.0        # add to the planned reward:risk ratio (negative = nearer target)
    be_r: object = "profile"   # "profile" = live rule, "off" = never move to break-even, or a number of R
    trail_dm: float = 0.0      # trailing stop: daily moves below the highest close since entry (0 = off)
    entry_fn: object = field(default=None, compare=False, repr=False)   # callable(closes, vols, i) -> bool

    def __post_init__(self):
        if not (0 <= self.fee < 1 and 0 <= self.slip < 1):
            raise ValueError("fee and slip must be from 0 up to (but not including) 1")
        if self.max_hold < 1:
            raise ValueError("max_hold must be at least 1")
        if not math.isfinite(self.sl_mult) or self.sl_mult <= 0:
            raise ValueError("sl_mult must be above 0")
        if not all(math.isfinite(x) for x in (self.fee, self.slip, self.rr_add, self.trail_dm)):
            raise ValueError("numbers must be finite")
        if self.trail_dm < 0:
            raise ValueError("trail_dm must be 0 or more")
        if isinstance(self.be_r, str):
            if self.be_r not in ("profile", "off"):
                raise ValueError('be_r must be "profile", "off", or a number')
        elif isinstance(self.be_r, bool) or not isinstance(self.be_r, (int, float)) or not math.isfinite(self.be_r) or self.be_r < 0:
            raise ValueError("be_r must be 0 or more")


def _rules_dict(rules):
    out = {k: getattr(rules, k) for k in ("fee", "slip", "max_hold", "sl_mult", "rr_add", "be_r", "trail_dm")}
    out["entry"] = getattr(rules.entry_fn, "__name__", "custom") if rules.entry_fn else "trend"
    return out


# ---------- saved price history ----------
def fetch_bars(sym, period="10y"):
    """Download daily bars from Yahoo Finance: [date, open, high, low, close, volume]. Prices are adjusted for splits and dividends."""
    import requests
    params = {"interval": "1d"}
    if period == "max":
        params.update({"period1": 0, "period2": int(dt.datetime.now(dt.timezone.utc).timestamp())})
    else:
        params["range"] = period
    last = None
    for host in ("query1", "query2"):
        try:
            r = requests.get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{quote(sym)}", params=params,
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
            r.raise_for_status()
            res = r.json()["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            adj = ((res["indicators"].get("adjclose") or [{}])[0]).get("adjclose") or []
            rows = []
            for k, ts in enumerate(res.get("timestamp") or []):
                try:
                    o, h, l, c = q["open"][k], q["high"][k], q["low"][k], q["close"][k]
                    v = q["volume"][k] if q.get("volume") else 0
                except (KeyError, IndexError, TypeError):
                    continue
                if None in (o, h, l, c) or min(o, h, l, c) <= 0:
                    continue
                factor = (adj[k] / c) if k < len(adj) and adj[k] and c else 1.0     # adjusted prices keep splits from looking like crashes
                day = dt.datetime.fromtimestamp(ts, dt.timezone.utc).date().isoformat()
                rows.append([day, round(float(o) * factor, 6), round(float(h) * factor, 6), round(float(l) * factor, 6),
                             round(float(c) * factor, 6), float(v or 0)])
            if len(rows) >= WARMUP + 2:
                return rows
            last = RuntimeError(f"only {len(rows)} bars")
        except Exception as e:
            last = e
    raise RuntimeError(f"{sym}: {last}")


def clean_bars(rows):
    """Keep valid bars only; fix tiny high/low errors so a bar cannot be outside its own range."""
    out = []
    for r in rows:
        try:
            day, o, h, l, c = r[D], float(r[O]), float(r[H]), float(r[L]), float(r[CL])
            v = float(r[V] if len(r) > V and r[V] is not None else 0)
        except (TypeError, ValueError, IndexError):
            continue
        if not all(math.isfinite(x) for x in (o, h, l, c, v)) or min(o, h, l, c) <= 0:
            continue
        out.append([str(day), o, max(h, o, c), min(l, o, c), c, max(0.0, v)])
    out.sort(key=lambda b: b[D])
    return out


def save_history(path, histories):
    data = {"v": 1, "saved": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "symbols": {s: clean_bars(bars) for s, bars in sorted(histories.items())}}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    os.replace(tmp, path)


def load_history(path):
    with open(path) as f:
        data = json.load(f)
    out = {}
    for sym, rows in (data.get("symbols") or {}).items():
        bars = clean_bars(rows)
        if len(bars) >= WARMUP + 2:
            out[sym] = bars
    return out


def fetch_history(symbols, path=DEFAULT_HISTORY, period="10y", workers=4, log=print):
    """Download and save bars, keeping any symbols already in the save file."""
    def one(sym):
        try:
            return sym, fetch_bars(sym, period), None
        except Exception as e:
            return sym, None, str(e)[:160]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        results = list(ex.map(one, list(symbols)))
    histories = load_history(path) if os.path.exists(path) else {}
    got = 0
    for sym, bars, error in results:
        if bars:
            histories[sym] = clean_bars(bars)
            got += 1
            log(f"{sym}: {len(bars)} bars")
        else:
            log(f"{sym}: failed ({error})")
    if not got:
        raise RuntimeError("no price history downloaded")
    save_history(path, histories)
    return histories


# ---------- replay engine ----------
def _closes_vols(bars):
    return [b[CL] for b in bars], [b[V] for b in bars]


def _plan_for(sym, entry, closes, rules):
    """Roman's live plan for a trade, with the lab's rule changes applied on top."""
    p = XT.plan(sym, entry, closes, "standard")
    prof = C.EXIT_PROFILES[p["kind"]]
    risk = max(prof["sl_min"], min(prof["sl_max"], p["risk"] * rules.sl_mult))
    rr = max(0.05, p["rr"] + rules.rr_add)
    if rules.be_r == "profile":
        be = p["be_r"]
    elif rules.be_r == "off":
        be = None
    else:
        be = float(rules.be_r)
    p.update({"risk": risk, "rr": rr, "be_r": be, "sl": entry * (1 - risk), "sl0": entry * (1 - risk),
              "tp": entry * (1 + risk * rr), "be": False})
    return p


def _simulate_trade(sym, bars, entry_idx, rules, closes=None):
    """Buy at the open of entry_idx (plus slippage). Manage the exit day by day with the bar's open, high, low and close.
    A stop gap-down fills at the open; a target gap-up fills at the open. If both levels are touched inside one day
    (and the open is between them) the stop is assumed to fill first, because the true order is unknown."""
    if closes is None:
        closes, _ = _closes_vols(bars)
    entry = bars[entry_idx][O] * (1 + rules.slip)
    plan = _plan_for(sym, entry, closes[:entry_idx], rules)
    dm = S.daily_move(closes[:entry_idx]) or C.STOP_LOSS
    trail_dist = entry * dm * rules.trail_dm if rules.trail_dm else 0.0
    be_stop = entry * (1 + rules.fee) / ((1 - rules.slip) * (1 - rules.fee))   # a sale here truly breaks even after costs
    sl, tp, risk, peak = plan["sl"], plan["tp"], plan["risk"], entry
    stop_kind = "stop loss"
    exit_px = exit_day = why = None
    gap, hold = False, 0
    for d in range(rules.max_hold):
        idx = entry_idx + d
        if idx >= len(bars):
            break
        day, o, h, l, c, _ = bars[idx]
        hold = d + 1
        if o <= sl:
            exit_px, exit_day, why, gap = o * (1 - rules.slip), day, stop_kind, True
            break
        if o >= tp:
            exit_px, exit_day, why = o * (1 - rules.slip), day, "take profit"
            break
        if l <= sl:
            exit_px, exit_day, why = sl * (1 - rules.slip), day, stop_kind
            break
        if h >= tp:
            exit_px, exit_day, why = tp * (1 - rules.slip), day, "take profit"
            break
        if d == rules.max_hold - 1:
            exit_px, exit_day, why = c * (1 - rules.slip), day, "time exit"
            break
        # No exit today. Use today's close to raise the stop for tomorrow (never today, so we don't guess the intrabar order).
        peak = max(peak, c)
        new_sl, new_kind = sl, stop_kind
        if plan["be_r"] is not None and not plan["be"] and c >= entry * (1 + plan["be_r"] * risk):
            plan["be"] = True
            if be_stop > new_sl:
                new_sl, new_kind = be_stop, "breakeven stop"
        if trail_dist:
            trail = peak - trail_dist
            if trail > new_sl:
                new_sl, new_kind = trail, "trailing stop"
        sl, stop_kind = new_sl, new_kind
    if exit_px is None:       # only for a short history: close on the last bar we have
        idx = min(entry_idx + rules.max_hold - 1, len(bars) - 1)
        exit_px, exit_day, why = bars[idx][CL] * (1 - rules.slip), bars[idx][D], "time exit"
        hold = max(1, idx - entry_idx + 1)
    ret = exit_px * (1 - rules.fee) / (entry * (1 + rules.fee)) - 1
    return {"sym": sym, "entry_date": bars[entry_idx][D], "exit_date": exit_day, "entry": round(entry, 6),
            "exit": round(exit_px, 6), "ret": round(ret, 6), "reason": why, "days": hold, "gap": gap}


def simulate_symbol(sym, bars, rules=None):
    """Every trade the rules would take on one symbol's saved bars. One trade at a time, no overlapping holds."""
    rules = rules or Rules()
    closes, vols = _closes_vols(bars)
    entry_fn = rules.entry_fn or S.is_entry
    trades, i, n = [], WARMUP, len(bars)
    while i + rules.max_hold < n:          # need the full hold window after the signal bar
        if entry_fn(closes, vols, i):
            trades.append(_simulate_trade(sym, bars, i + 1, rules, closes))
            i += rules.max_hold
        else:
            i += 1
    return trades


def _random_entries(n, k, max_hold, rng):
    """k random, non-overlapping entry days (the same spacing the signal rule gets)."""
    lo, hi = WARMUP + 1, n - max_hold
    if k <= 0 or hi < lo:
        return []
    room = (hi - lo + 1) - (k - 1) * (max_hold - 1)
    if room < k:
        return []
    picks = sorted(rng.sample(range(lo, lo + room), k))
    return [p + j * (max_hold - 1) for j, p in enumerate(picks)]


def summarize(trades):
    rets = [t["ret"] for t in trades]
    n = len(rets)
    exits = {}
    for t in trades:
        exits[t["reason"]] = exits.get(t["reason"], 0) + 1
    if not n:
        return {"n": 0, "win_rate": 0.0, "avg": 0.0, "median": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
                "profit_factor": None, "avg_days": 0.0, "gap_exits": 0, "exits": {}}
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    pf = round(sum(wins) / -sum(losses), 4) if losses and sum(losses) < 0 else None
    return {"n": n, "win_rate": round(len(wins) / n, 4), "avg": round(statistics.fmean(rets), 6),
            "median": round(statistics.median(rets), 6), "avg_win": round(statistics.fmean(wins), 6) if wins else 0.0,
            "avg_loss": round(statistics.fmean(losses), 6) if losses else 0.0, "profit_factor": pf,
            "avg_days": round(statistics.fmean(t["days"] for t in trades), 2),
            "gap_exits": sum(1 for t in trades if t["gap"]), "exits": dict(sorted(exits.items()))}


def run_lab(histories, rules=None, baseline_runs=200, seed=7, symbols=None):
    """Replay all saved symbols and compare with random entries (same number of trades per symbol, same exits and costs)."""
    rules = rules or Rules()
    want = set(symbols) if symbols else None
    clean = {}
    for sym, bars in histories.items():
        if want is not None and sym not in want:
            continue
        bars = clean_bars(bars)
        if len(bars) >= WARMUP + 2:
            clean[sym] = bars
    trades, counts = [], {}
    for sym in sorted(clean):
        ts = simulate_symbol(sym, clean[sym], rules)
        trades.extend(ts)
        if ts:
            counts[sym] = len(ts)
    stats = summarize(trades)
    result = {"rules": _rules_dict(rules), "symbols": len(clean), "bars": sum(len(b) for b in clean.values()),
              "trades": trades, "stats": stats, "baseline": None}
    if baseline_runs > 0 and trades:
        rng = random.Random(seed)
        closes_by = {sym: [b[CL] for b in clean[sym]] for sym in counts}
        run_avg, run_win = [], []
        for _ in range(baseline_runs):
            rt = []
            for sym, k in counts.items():
                bars = clean[sym]
                for idx in _random_entries(len(bars), k, rules.max_hold, rng):
                    rt.append(_simulate_trade(sym, bars, idx, rules, closes_by[sym]))
            s = summarize(rt)
            run_avg.append(s["avg"])
            run_win.append(s["win_rate"])
        avg = statistics.fmean(run_avg)
        beat = sum(1 for a in run_avg if a >= stats["avg"]) / baseline_runs
        result["baseline"] = {"runs": baseline_runs, "seed": seed, "avg": round(avg, 6),
                              "win_rate": round(statistics.fmean(run_win), 4), "avg_min": round(min(run_avg), 6),
                              "avg_max": round(max(run_avg), 6), "edge": round(stats["avg"] - avg, 6),
                              "beat_pct": round(beat * 100, 1)}
    return result


def format_report(result):
    r, s, b = result["rules"], result["stats"], result["baseline"]
    pct = lambda x: f"{x:+.2%}"
    be = r["be_r"] if isinstance(r["be_r"], str) else f"{r['be_r']:g}R"
    lines = [f"Saved history: {result['symbols']} symbols, {result['bars']:,} daily bars",
             f"Rules: entry {r['entry']} | fee {r['fee']:.2%} each side | worse fill {r['slip']:.2%} each side | "
             f"max hold {r['max_hold']} bars | stop x{r['sl_mult']:g} | target rr {r['rr_add']:+g} | "
             f"break-even {be} | trailing {r['trail_dm'] or 'off'}"]
    if not s["n"]:
        lines.append("No trades. Try more history, more symbols, or looser rules.")
        return "\n".join(lines)
    pf = "n/a" if s["profit_factor"] is None else f"{s['profit_factor']:.2f}"
    lines.append(f"Trades: {s['n']} | win rate {s['win_rate']:.1%} | avg trade {pct(s['avg'])} | median {pct(s['median'])}")
    lines.append(f"Avg win {pct(s['avg_win'])} | avg loss {pct(s['avg_loss'])} | profit factor {pf} | avg hold {s['avg_days']:.1f} bars")
    exits = ", ".join(f"{k} {v}" for k, v in s["exits"].items())
    lines.append(f"Exits: {exits} | gap-down exits {s['gap_exits']}")
    if b:
        lines.append(f"Random-entry baseline ({b['runs']} runs, same trades per symbol): avg trade {pct(b['avg'])}, win rate {b['win_rate']:.1%}")
        lines.append(f"Edge over random: {pct(b['edge'])} per trade | random runs that matched or beat it: {b['beat_pct']:.0f}%")
    return "\n".join(lines)


# ---------- command line ----------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m roman.replay", description="Replay Roman's rules on saved daily price history (never touches the paper account).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download daily price history and save it")
    f.add_argument("--symbols", default=",".join(UNIVERSE), help="comma-separated symbols (default: Roman's universe)")
    f.add_argument("--period", default="10y", help="Yahoo range, e.g. 5y, 10y or max (default: 10y)")
    f.add_argument("--out", default=DEFAULT_HISTORY, help="save file (default: replay_history.json)")
    f.add_argument("--workers", type=int, default=4)
    r = sub.add_parser("run", help="replay rule changes on saved history")
    r.add_argument("--file", default=DEFAULT_HISTORY)
    r.add_argument("--symbols", default="", help="comma-separated subset (default: all saved)")
    r.add_argument("--fee", type=float, default=C.FEE)
    r.add_argument("--slip", type=float, default=DEFAULT_SLIP)
    r.add_argument("--hold", type=int, default=C.MAX_HOLD_DAYS)
    r.add_argument("--sl-mult", type=float, default=1.0)
    r.add_argument("--rr-add", type=float, default=0.0)
    r.add_argument("--be-r", default="profile", help='"profile", "off", or a number of R')
    r.add_argument("--trail-dm", type=float, default=0.0)
    r.add_argument("--runs", type=int, default=200, help="random baseline runs (0 = off)")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()]
        try:
            histories = fetch_history(syms, args.out, args.period, args.workers)
        except Exception as e:
            print("Fetch failed:", e)
            return 1
        print(f"Saved {len(histories)} symbols to {args.out}")
        return 0
    if not os.path.exists(args.file):
        print(f"No saved history at {args.file}. Run: python -m roman.replay fetch")
        return 1
    be = args.be_r
    if be not in ("profile", "off"):
        try:
            be = float(be)
        except ValueError:
            print('--be-r must be "profile", "off", or a number')
            return 2
    try:
        rules = Rules(fee=args.fee, slip=args.slip, max_hold=args.hold, sl_mult=args.sl_mult,
                      rr_add=args.rr_add, be_r=be, trail_dm=args.trail_dm)
        histories = load_history(args.file)
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print("Error:", e)
        return 1
    want = [s.strip() for s in args.symbols.split(",") if s.strip()] or None
    result = run_lab(histories, rules, baseline_runs=args.runs, seed=args.seed, symbols=want)
    if not result["symbols"]:
        print("No usable saved history" + (f" for {','.join(want)}" if want else "") + ".")
        return 1
    print(json.dumps(result, indent=1) if args.as_json else format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
