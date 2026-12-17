# subject -> (kind, suppliers/related companies, commodities/proxies)
UNIVERSE = {
    "AAPL": ("stock", ["TSM", "QCOM", "AVGO", "SWKS", "TXN", "GLW", "APH"], ["GLD", "JJN", "CPER"]),
    "NVDA": ("stock", ["TSM", "ASML", "MU", "AMAT"], ["CPER"]),
    "MSFT": ("stock", ["NVDA", "AMD", "INTC"], []),
    "TSLA": ("stock", ["ALB", "PCRFY", "LIT"], ["JJN", "CPER"]),
    "XOM": ("stock", ["FRO", "STNG", "INSW", "SLB", "HAL"], ["USO"]),
    "CVX": ("stock", ["FRO", "STNG", "SLB", "HAL"], ["USO"]),
    "DJT": ("stock", ["TSLA"], []),
    "BRK-B": ("stock", ["JPM", "BAC"], []),
    "JPM": ("stock", ["BAC", "GS", "MS"], []),
    "META": ("stock", ["GOOGL", "SNAP", "PINS"], []),
    "AMZN": ("stock", ["SHOP", "UPS", "WMT"], []),
    "ARKK": ("stock", ["COIN", "TSLA", "SHOP"], []),
    "BTC-USD": ("crypto", ["COIN", "MSTR"], []),
    "ETH-USD": ("crypto", ["COIN"], []),
    "SOL-USD": ("crypto", ["COIN"], []),
    "XRP-USD": ("crypto", ["COIN"], []),
    "DOGE-USD": ("crypto", ["COIN"], []),
    "NQ=F": ("future", ["QQQ"], []),
    "SI=F": ("future", ["SLV"], []),
    "NG=F": ("future", ["UNG"], []),
    "ES=F": ("future", ["SPY"], []),
    "CL=F": ("future", ["XOM", "CVX"], ["USO"]),
    "GC=F": ("future", ["GLD"], []),
}
def all_symbols():
    s = set(UNIVERSE)
    for _, rel, com in UNIVERSE.values():
        s.update(rel); s.update(com)
    return sorted(s)
