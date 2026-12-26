"""Pure-Python keyword/BM25 search over Roman's bounded state records.

Searches trades, the rejected-buy journal, team logs, lessons and weekly reports.
Rebuilds a small in-memory index from state on each call. Never stores prompts,
never writes state, and never touches trade or control code.
"""
import math
import re

KINDS = ("trade", "journal", "log", "lesson", "weekly")
MAX_LIMIT = 20            # most results one search can return
MAX_TEXT = 400            # longest snippet in a result
MAX_DOCS = {"trade": 500, "journal": 500, "log": 200, "lesson": 200, "weekly": 50}

_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset("""
a an and are as at be been being by for from had has have he her his how i if in into is it its me my of on or our
she so that the their them then there these they this those to too was we were what when where which who why will
with would you your
""".split())


def _stem(w):
    """Light singular/plural fold so 'trades' matches 'trade', 'buys' matches 'buy' and 'lessons' matches 'lesson'."""
    if len(w) > 3:
        if w.endswith("ies"):
            return w[:-3] + "y"
        if w.endswith("sses"):
            return w[:-2]
        if w.endswith("s") and not w.endswith("ss"):
            return w[:-1]
    return w


def tokenize(text):
    """Lowercase word and number tokens. Common question words are dropped."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _fmt(x, places=4):
    if _num(x):
        return ("%%.%df" % places).rstrip("0").rstrip(".") % x
    return "" if x is None else str(x)


def _str(x, limit=300):
    if x is None:
        return ""
    s = str(x)
    return s if len(s) <= limit else s[:limit - 3] + "..."


def _clip(text, limit=MAX_TEXT):
    s = str(text or "")
    return s if len(s) <= limit else s[:limit - 3] + "..."


def _trade_doc(t):
    sym = _str(t.get("sym"), 12)
    side = _str(t.get("side"), 8)
    parts = ["trade", side, sym]
    if side.upper() == "BUY":
        parts += ["buy", "bought"]
    elif side.upper() == "SELL":
        parts += ["sell", "sold"]
    if _num(t.get("price")):
        parts += ["price", _fmt(t.get("price"))]
    if _num(t.get("qty")):
        parts += ["quantity", _fmt(t.get("qty"))]
    if _num(t.get("pnl")):
        parts += ["pnl", "profit" if t.get("pnl") > 0 else "loss" if t.get("pnl") < 0 else "flat", _fmt(t.get("pnl"), 2)]
    if t.get("why"):
        parts += ["reason", _str(t.get("why"), 300)]
    if t.get("t"):
        parts += ["at", _str(t.get("t"), 40)]
    return {"kind": "trade", "sym": sym or None, "t": _str(t.get("t"), 40) or None, "text": " ".join(parts)}


def _journal_doc(e):
    sym = _str(e.get("sym"), 12)
    kind = _str(e.get("kind"), 20)
    parts = ["journal", "rejected", "reject", "turned", "down", "buy", "skip", sym]
    if kind:
        parts.append(kind)
    if _num(e.get("px")):
        parts += ["price", _fmt(e.get("px"))]
    if e.get("why"):
        parts += ["reason", _str(e.get("why"), 200)]
    if _num(e.get("ret")):
        parts += ["return", _fmt(e.get("ret"))]
    if e.get("done") is True:
        parts += ["scored", "done"]
    if e.get("t"):
        parts += ["at", _str(e.get("t"), 40)]
    return {"kind": "journal", "sym": sym or None, "t": _str(e.get("t"), 40) or None, "text": " ".join(parts)}


def documents(st):
    """Build the small document list from state, newest first per source. Safe on old or broken saves."""
    if not isinstance(st, dict):
        return []
    docs = []
    rows = st.get("trades")
    if isinstance(rows, list):
        for t in list(rows)[-MAX_DOCS["trade"]:][::-1]:
            if isinstance(t, dict):
                d = _trade_doc(t)
                if d["text"].strip():
                    docs.append(d)
    rows = st.get("journal")
    if isinstance(rows, list):
        for e in list(rows)[-MAX_DOCS["journal"]:][::-1]:
            if isinstance(e, dict):
                d = _journal_doc(e)
                if d["text"].strip():
                    docs.append(d)
    rows = st.get("log")
    if isinstance(rows, list):
        for line in list(rows)[-MAX_DOCS["log"]:][::-1]:
            text = _str(line, 700).strip()
            if text:
                docs.append({"kind": "log", "sym": None, "t": None, "text": "log " + text})
    lessons = st.get("lessons")
    if isinstance(lessons, str):
        lines = [line.strip(" -*\t") for line in lessons.splitlines() if line.strip(" -*\t")]
        for line in lines[-MAX_DOCS["lesson"]:]:
            docs.append({"kind": "lesson", "sym": None, "t": None, "text": "lesson " + line})
    weekly = st.get("weekly")
    reports = []
    if isinstance(weekly, dict):
        reports = [weekly]
    elif isinstance(weekly, list):
        reports = [w for w in weekly if isinstance(w, dict)]
    for wk in reports[-MAX_DOCS["weekly"]:][::-1]:
        text = _str(wk.get("text"), 1500).strip()
        if text:
            stamp = wk.get("t") or wk.get("week")
            docs.append({"kind": "weekly", "sym": None, "t": _str(stamp, 40) or None, "text": text})
    return docs


def search(st, query, limit=5, kinds=None):
    """Read-only BM25 keyword search. Returns up to `limit` results, each with kind, sym, t, text and score.
    Bad input returns []. `kinds` can pick any of KINDS; None searches all."""
    if not isinstance(st, dict) or not isinstance(query, str):
        return []
    if isinstance(limit, bool) or not isinstance(limit, int):
        return []
    limit = max(1, min(MAX_LIMIT, limit))
    if kinds is None:
        allowed = set(KINDS)
    elif isinstance(kinds, (list, tuple, set)):
        allowed = {k for k in kinds if isinstance(k, str) and k in KINDS}
    else:
        return []
    if not allowed:
        return []
    q_tokens = tokenize(query[:MAX_TEXT])
    if not q_tokens:
        return []
    docs = [d for d in documents(st) if d["kind"] in allowed]
    if not docs:
        return []
    doc_tokens = [tokenize(d["text"]) for d in docs]
    docs = [d for d, toks in zip(docs, doc_tokens) if toks]
    doc_tokens = [toks for toks in doc_tokens if toks]
    if not docs:
        return []
    n = len(docs)
    avgdl = sum(len(t) for t in doc_tokens) / n or 1.0
    df = {}
    for toks in doc_tokens:
        for w in set(toks):
            df[w] = df.get(w, 0) + 1
    k1, b = 1.5, 0.75
    idf = {q: math.log(1.0 + (n - df[q] + 0.5) / (df[q] + 0.5)) for q in set(q_tokens) if q in df}
    scored = []
    for i, (doc, toks) in enumerate(zip(docs, doc_tokens)):
        tf = {}
        for w in toks:
            tf[w] = tf.get(w, 0) + 1
        dl = len(toks)
        score = 0.0
        for q in q_tokens:
            f = tf.get(q, 0)
            if not f:
                continue
            score += idf[q] * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        if score > 0:
            scored.append((score, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out = []
    for score, i in scored[:limit]:
        d = docs[i]
        out.append({"kind": d["kind"], "sym": d["sym"], "t": d["t"],
                    "text": _clip(d["text"], MAX_TEXT), "score": round(score, 6)})
    return out
