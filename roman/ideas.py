def add_idea(st, ts, kind, sym, text):
    """Roman's own suggestions. He acts on trade ideas himself under his rules; this feed just lets you read along."""
    day = ts[:10]
    if any(i["k"] == kind and i["s"] == sym and i["t"][:10] == day for i in st["ideas"]): return
    st["ideas"] = (st["ideas"] + [{"t": ts, "k": kind, "s": sym, "x": str(text)[:240]}])[-40:]
