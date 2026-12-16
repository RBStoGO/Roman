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
