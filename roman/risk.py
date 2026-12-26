"""Shared-risk limits by sector or theme.

Linked trades (for example three chip makers, or three crypto coins) can add up to one big bet even when
each trade looks small on its own. These helpers put every symbol into one sector or theme, then measure
how much money is invested there and how much would be lost if every stop in that theme were hit.
Checker 2 (agents.checker_risk) uses them to cap both numbers.
"""
from . import config as C

# Sector ETFs used by discovery, grouped into wider sectors so linked holdings count together.
ETF_THEME = {
    "XLK": "tech", "SMH": "tech", "SOXX": "tech", "IGV": "tech", "HACK": "tech", "CIBR": "tech",
    "XLC": "media", "XLE": "energy",
    "XLF": "finance", "KRE": "finance", "KBE": "finance",
    "XLV": "health", "XBI": "health",
    "XLY": "consumer", "XHB": "consumer",
    "XLP": "staples",
    "XLI": "industrial", "IYT": "industrial", "ITA": "defense",
    "XLB": "materials", "XME": "materials", "LIT": "materials", "URA": "materials", "GDX": "materials", "COPX": "materials",
    "XLU": "utilities",
    "XLRE": "real estate",
    "TAN": "clean energy", "ICLN": "clean energy",
    "KWEB": "china internet",
}

# Known tickers (Roman's universe, its related names, and common names from the watchlist) -> sector or theme.
TICKER_THEME = {
    **ETF_THEME,
    # broad market and bonds
    "SPY": "index", "QQQ": "index", "DIA": "index", "IWM": "index", "NOBL": "index", "SCHD": "index",
    "NQ=F": "index", "ES=F": "index",
    "TLT": "bonds", "GOVT": "bonds", "IEF": "bonds", "AGG": "bonds",
    # tech
    "AAPL": "tech", "MSFT": "tech", "NVDA": "tech", "TSM": "tech", "QCOM": "tech", "AVGO": "tech", "SWKS": "tech",
    "TXN": "tech", "GLW": "tech", "APH": "tech", "ASML": "tech", "MU": "tech", "AMAT": "tech", "AMD": "tech",
    "INTC": "tech", "CSCO": "tech", "WD": "tech", "SNDK": "tech", "PLTR": "tech", "CRWV": "tech", "HONA": "tech",
    "ARKK": "tech",
    # media / communication
    "META": "media", "GOOGL": "media", "GOOG": "media", "SNAP": "media", "PINS": "media", "DJT": "media",
    # consumer
    "TSLA": "consumer", "AMZN": "consumer", "SHOP": "consumer", "HD": "consumer", "LOW": "consumer",
    "MCD": "consumer", "SBUX": "consumer", "MAR": "consumer", "HLT": "consumer", "NIO": "consumer", "GRAB": "consumer",
    # staples
    "WMT": "staples", "COST": "staples", "PG": "staples", "KO": "staples", "MO": "staples", "CL": "staples",
    "PEP": "staples", "MDLZ": "staples",
    # energy
    "XOM": "energy", "CVX": "energy", "SLB": "energy", "HAL": "energy", "FRO": "energy", "STNG": "energy",
    "INSW": "energy", "USO": "energy", "UNG": "energy", "CL=F": "energy",
    # finance
    "JPM": "finance", "BAC": "finance", "GS": "finance", "MS": "finance", "BRK-B": "finance", "SOFI": "finance",
    # crypto
    "BTC-USD": "crypto", "ETH-USD": "crypto", "SOL-USD": "crypto", "XRP-USD": "crypto", "DOGE-USD": "crypto",
    "COIN": "crypto", "MSTR": "crypto", "MARA": "crypto", "RIOT": "crypto", "BMNR": "crypto", "GLXY": "crypto",
    "IREN": "crypto", "WULF": "crypto",
    # metals (gold, silver and their proxies)
    "GLD": "metals", "GC=F": "metals", "SLV": "metals", "SI=F": "metals",
    # materials
    "ALB": "materials", "CPER": "materials", "FCX": "materials", "SCCO": "materials", "LEU": "materials",
    # health
    "UNH": "health", "JNJ": "health", "LLY": "health", "PFE": "health", "MRK": "health", "ABBV": "health",
    # utilities
    "NEE": "utilities", "SO": "utilities", "DUK": "utilities", "CEG": "utilities", "D": "utilities",
    "XEL": "utilities", "AEP": "utilities", "EXC": "utilities",
    # real estate
    "AMT": "real estate", "PSA": "real estate", "EQIX": "real estate", "WELL": "real estate", "SPG": "real estate",
    "O": "real estate", "VTR": "real estate", "VNO": "real estate", "WPC": "real estate",
    # industrial and defense
    "HON": "industrial", "ETN": "industrial", "SIEGY": "industrial", "UPS": "industrial",
    "GE": "defense", "RTX": "defense", "LMT": "defense", "NOC": "defense", "TDG": "defense", "GD": "defense",
    "LHX": "defense", "BWXT": "defense",
}

# Watchlist groups that are not a sector or theme by themselves.
GENERIC_GROUPS = {"news", "most_actives", "day_gainers", "growth_technology_stocks", "small_cap_gainers",
                  "undervalued_growth_stocks"}


def theme_of(state, sym):
    """The sector or theme for one symbol. News topics and sector ETF groups win; then known tickers; then 'other'."""
    watch = state.get("watch") if isinstance(state, dict) else None
    w = watch.get(sym) if isinstance(watch, dict) else None
    w = w if isinstance(w, dict) else {}
    th = w.get("theme")
    if isinstance(th, str) and th.strip():
        return th.strip()[:40]
    g = w.get("group")
    if isinstance(g, str) and g in ETF_THEME:
        return ETF_THEME[g]
    if isinstance(sym, str) and sym in TICKER_THEME:
        return TICKER_THEME[sym]
    if isinstance(g, str) and g.strip() and g not in GENERIC_GROUPS:
        return g.strip()[:40]
    return "other"


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def position_value(p):
    """Current dollar value of one position."""
    if not isinstance(p, dict):
        return 0.0
    qty = p.get("qty")
    px = p.get("last") if _num(p.get("last")) else p.get("entry")
    return qty * px if _num(qty) and qty > 0 and _num(px) and px > 0 else 0.0


def position_risk(p):
    """Dollars Roman can lose on one position if its stop is hit, measured from entry to stop (0 if the stop is at or above entry)."""
    if not isinstance(p, dict):
        return 0.0
    qty, entry, sl = p.get("qty"), p.get("entry"), p.get("sl")
    if not (_num(qty) and qty > 0 and _num(entry) and entry > 0):
        return 0.0
    if not _num(sl):
        sl = entry * (1 - C.STOP_LOSS)      # old trade without a stop: assume the old fixed 8% rule
    return max(0.0, qty * (entry - sl))


def trade_risk(spend, price, plan=None):
    """Dollars a planned new trade would risk if its stop is hit."""
    if not (_num(spend) and spend > 0 and _num(price) and price > 0):
        return 0.0
    qty = spend / (price * (1 + C.FEE))
    sl = plan.get("sl") if isinstance(plan, dict) else None
    if not (_num(sl) and sl > 0):
        sl = price * (1 - C.STOP_LOSS)
    return max(0.0, qty * (price - sl))


def _equity(state):
    cash = state.get("cash", 0.0) if isinstance(state, dict) else 0.0
    total = float(cash) if _num(cash) else 0.0
    for p in ((state.get("positions") or {}).values() if isinstance(state, dict) else []):
        total += position_value(p)
    return total


def check_limits(state, sym, price, spend, plan=None):
    """Plain reason text if a new trade would break its sector/theme limits, else None."""
    eq = _equity(state)
    if eq <= 0 or not (_num(spend) and spend > 0 and _num(price) and price > 0):
        return None
    theme = theme_of(state, sym)
    expo, risk = 0.0, 0.0
    positions = state.get("positions") if isinstance(state, dict) else None
    for s, p in (positions.items() if isinstance(positions, dict) else []):
        if not isinstance(p, dict) or s == sym or theme_of(state, s) != theme:
            continue
        expo += position_value(p)
        risk += position_risk(p)
    new_risk = trade_risk(spend, price, plan)
    if (expo + spend) / eq > C.MAX_THEME_EXPOSURE + 1e-9:
        return f"theme cap: {theme} would be {(expo + spend) / eq:.0%} of the account (max {C.MAX_THEME_EXPOSURE:.0%})"
    if (risk + new_risk) / eq > C.MAX_THEME_RISK + 1e-9:
        return f"theme risk cap: {theme} would risk {(risk + new_risk) / eq:.1%} of the account (max {C.MAX_THEME_RISK:.1%})"
    return None


def usage(state):
    """Current open positions per sector/theme, as a share of the account: {theme: {n, exposure, risk}}."""
    eq = _equity(state)
    out = {}
    positions = state.get("positions") if isinstance(state, dict) else None
    for sym, p in (positions.items() if isinstance(positions, dict) else []):
        if not isinstance(p, dict):
            continue
        u = out.setdefault(theme_of(state, sym), {"n": 0, "exposure": 0.0, "risk": 0.0})
        u["n"] += 1
        u["exposure"] += position_value(p)
        u["risk"] += position_risk(p)
    for u in out.values():
        u["exposure"] = round(u["exposure"] / eq, 4) if eq > 0 else 0.0
        u["risk"] = round(u["risk"] / eq, 4) if eq > 0 else 0.0
    return out
