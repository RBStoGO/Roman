"""Build the frozen synthetic state used by the Phase 0 eval harness.

Run from the repo root:  python3 evals/build_fixture.py
The output is checked in at evals/fixtures/frozen_state.json so every eval run uses the same numbers.
All data is made up. Nothing is read from docs/state.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roman import config as C, data as D, journal as J, llm as LLM, risk as RK, run as RUN, scorecard as SC

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "frozen_state.json"


def build_state():
    st = RUN.new_state()
    st.update({
        "cash": 70000.0,
        "start": 100000.0,
        "peak": 105000.0,
        "dead": False,
        "updated": "2026-12-16T15:00",
        "equity_curve": [[1765897200, 90500.0]],
        "positions": {
            "NVDA": {
                "qty": 100.0, "entry": 100.0, "last": 110.0, "opened": "2026-12-10T16:00", "days": 6,
                "feats": ["flow_in", "ai_yes"], "kind": "stock", "style": "core",
                "sl": 90.0, "tp": 120.0, "sl0": 90.0, "rr": 2.0, "risk": 0.10, "be_r": 1.0, "be": False,
                "provider": "gemini", "model": "gemini-3.5-flash-lite",
            },
            "MSFT": {
                "qty": 50.0, "entry": 200.0, "last": 190.0, "opened": "2026-12-14T15:00", "days": 2,
                "feats": ["flow_in"], "kind": "stock", "style": "core",
                "sl": 180.0, "tp": 240.0, "sl0": 180.0, "rr": 2.0, "risk": 0.10, "be_r": 1.0, "be": False,
            },
        },
        "trades": [
            {"t": "2026-12-10T16:00", "sym": "NVDA", "side": "BUY", "price": 100.0, "qty": 100.0,
             "sl": 90.0, "tp": 120.0, "style": "core", "provider": "gemini", "model": "gemini-3.5-flash-lite"},
            {"t": "2026-12-14T15:00", "sym": "MSFT", "side": "BUY", "price": 200.0, "qty": 50.0,
             "sl": 180.0, "tp": 240.0, "style": "core"},
            {"t": "2026-12-15T15:30", "sym": "AAPL", "side": "SELL", "price": 205.0, "qty": 10.0,
             "pnl": 250.0, "why": "take profit", "ret": 0.1, "provider": "gemini", "model": "gemini-3.5-flash-lite"},
        ],
        "log": [
            "2026-12-14T15:00 BUY MSFT 50 shares at $200.00; stop $180.00, target $240.00",
            "2026-12-15T15:30 SELL AAPL 10 shares at $205.00 for +$250.00 (take profit)",
            "2026-12-16T14:30 heartbeat: no trades today; 2 open positions",
        ],
        "lessons": "Keep sample sizes in mind. Tech trades move together. Respect the stop and be honest about losses.",
        "climate": {"risk_on": True, "banks_ok": True, "vix": 17.5,
                    "note": "banks ok, VIX 18, bonds +1.2% (20d), 10y yield moved +0.4%"},
        "equity_daily": [
            ["2026-12-09", 93000.0],
            ["2026-12-10", 92800.0],
            ["2026-12-11", 92500.0],
            ["2026-12-14", 91000.0],
            ["2026-12-15", 90500.0],
        ],
        "bench": {"since": "2026-10-01", "roman": -0.095, "spy": -0.02},
        "lifetime": {
            "since": "2026-09-01", "closed": 10, "wins": 4, "pnl": -10000.0,
            "win_sum": 8000.0, "loss_sum": -18000.0, "dividends": 0.0, "by_sym": {}, "exits": {},
        },
        "watch": {
            "WMT": {"group": "XLP", "peers": ["COST", "PG", "KO"], "leader": True,
                    "reason": "XLP up +11.7% in 60d; WMT is pushing it"},
            "XOM": {"group": "XLE", "peers": ["CVX", "SLB"], "leader": True,
                    "reason": "XLE up +6.4% in 60d; XOM leads it"},
        },
        "journal": [
            {"t": "2026-12-09T16:00", "sym": "TSLA", "px": 250.0, "why": "AI was not convinced",
             "kind": "ai", "due": "2026-12-14T16:00", "done": True, "ret": -0.04, "px2": 240.0},
            {"t": "2026-12-10T16:00", "sym": "META", "px": 600.0, "why": "theme exposure cap",
             "kind": "risk", "due": "2026-12-15T16:00", "done": True, "ret": 0.02, "px2": 612.0},
            {"t": "2026-12-11T16:00", "sym": "COIN", "px": 200.0, "why": "coin toss said no",
             "kind": "coin", "due": "2026-12-16T16:00", "done": False, "ret": None, "px2": None},
            {"t": "2026-12-15T16:00", "sym": "PLTR", "px": 80.0, "why": "AI was not convinced",
             "kind": "ai", "due": "2026-12-20T16:00", "done": False, "ret": None, "px2": None},
        ],
        "ai_calls": [
            {"t": "2026-12-09T16:30", "sym": "AAPL", "px": 200.0, "act": "buy", "conf": 0.8,
             "why": "momentum", "due": "2026-12-14T16:30", "done": True, "ret": 0.03, "ok": True,
             "provider": "gemini", "model": "gemini-3.5-flash-lite"},
            {"t": "2026-12-10T16:30", "sym": "TSLA", "px": 250.0, "act": "skip", "conf": 0.6,
             "why": "too wild", "due": "2026-12-15T16:30", "done": True, "ret": -0.01, "ok": True,
             "provider": "gemini", "model": "gemini-3.5-flash-lite"},
            {"t": "2026-12-10T17:00", "sym": "META", "px": 600.0, "act": "buy", "conf": 0.9,
             "why": "breakout", "due": "2026-12-15T17:00", "done": True, "ret": -0.02, "ok": False,
             "provider": "groq", "model": "openai/gpt-oss-120b"},
            {"t": "2026-12-11T15:00", "sym": "NVDA", "px": 105.0, "act": "buy", "conf": 0.7,
             "why": "flow", "due": "2026-12-16T15:00", "done": True, "ret": 0.01, "ok": True,
             "provider": "groq", "model": "openai/gpt-oss-120b"},
        ],
        "brain": {**LLM.new_brain(), "day": "2026-12-16", "used": {}},
        "weekly": {},
        "paused": False,
        "paused_at": None,
    })
    st["scorecard"] = SC.summary(st)
    st["journal_summary"] = {"journal": J.summary(st), "ai": J.ai_summary(st)}
    st["breaker_status"] = D.breaker_status(st, "2026-12-16T15:00")
    st["alert_channels"] = RUN.alert_channels()
    st["exit_rules"] = {
        "profiles": C.EXIT_PROFILES,
        "explore": {"sl_scale": C.EXPLORE_SL_SCALE, "rr": C.EXPLORE_RR},
        "conviction": {"rr_bonus": C.CONVICTION_RR_BONUS},
        "limits": {"max_positions": C.MAX_POSITIONS, "max_exposure": C.MAX_EXPOSURE,
                   "max_theme_exposure": C.MAX_THEME_EXPOSURE, "max_theme_risk": C.MAX_THEME_RISK},
        "themes": RK.usage(st),
    }
    return st


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(build_state(), indent=2) + "\n")
    print(f"wrote {FIXTURE}")
