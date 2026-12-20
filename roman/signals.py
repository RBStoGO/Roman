from . import config as C
def sma(x, n, i):
    if i + 1 < n: return None
    return sum(x[i + 1 - n:i + 1]) / n
def obv_slope(closes, vols, n=20):
    obv, tot = [], 0.0
    for i in range(1, len(closes)):
        tot += vols[i] if closes[i] > closes[i-1] else -vols[i] if closes[i] < closes[i-1] else 0
        obv.append(tot)
    if len(obv) <= n: return 0.0
    return obv[-1] - obv[-1 - n]
def is_entry(closes, vols, i):
    s50, s200 = sma(closes, 50, i), sma(closes, 200, i)
    if s50 is None or s200 is None: return False
    va = sma(vols, 20, i)
    return closes[i] > s50 > s200 and va and vols[i] >= 1.2 * va
def past_trades(closes, vols):
    """Every historical entry signal -> return after MAX_HOLD_DAYS (minus fees). One trade per hold window."""
    rets, i, h = [], 200, C.MAX_HOLD_DAYS
    while i + h < len(closes):
        if is_entry(closes, vols, i):
            rets.append(closes[i + h] / closes[i] - 1 - 2 * C.FEE)
            i += h
        else:
            i += 1
    return rets
def backtest_stats(rets):
    n = len(rets)
    if n == 0: return {"n": 0, "win_rate": 0, "avg": 0}
    return {"n": n, "win_rate": sum(r > 0 for r in rets) / n, "avg": sum(rets) / n}

def quant(closes, vols):
    """Per-stock numbers for the dashboard: returns, annualised volatility, RSI, distance from 50-day average, volume vs normal."""
    n = len(closes)
    if n < 30: return None
    r = lambda k: round(closes[-1] / closes[-1 - k] - 1, 4) if n > k else None
    seg = [closes[i] / closes[i - 1] - 1 for i in range(max(1, n - 60), n)]
    mu = sum(seg) / len(seg)
    vol = (sum((x - mu) ** 2 for x in seg) / len(seg)) ** 0.5 * (252 ** 0.5)
    d = [closes[i] - closes[i - 1] for i in range(n - 14, n)]
    g, l = sum(x for x in d if x > 0) / 14, -sum(x for x in d if x < 0) / 14
    rsi = 100.0 if l == 0 else 100 - 100 / (1 + g / l)
    s50, va = sma(closes, 50, n - 1), sma(vols, 20, n - 1)
    return {"r20": r(20), "r60": r(60), "vol": round(vol, 3), "rsi": round(rsi, 1),
            "d50": round(closes[-1] / s50 - 1, 4) if s50 else None, "vx": round(vols[-1] / va, 2) if va else None}

def daily_move(closes, n=None):
    """The stock's 'typical daily move': the average size of its last n day-to-day price changes, as a fraction of price
    (0.02 = it usually moves 2% a day). A close-to-close cousin of ATR, because Roman's price feed only keeps closes."""
    n = n or C.DM_DAYS
    if len(closes) < n + 1: return None
    seg = [abs(closes[i] / closes[i - 1] - 1) for i in range(len(closes) - n, len(closes)) if closes[i - 1] > 0]
    return sum(seg) / len(seg) if seg else None
