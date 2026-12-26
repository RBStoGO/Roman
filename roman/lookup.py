"""Schema-checked read-only lookup helpers for Roman's state.

Every helper is in an explicit allowlist. Each call checks its arguments and its result
against a small JSON-like schema. No helper changes state, places trades, or runs owner
controls. Trade and control paths stay closed.
"""
import math
import re
from . import scorecard as SC, search as SR


class SchemaError(ValueError):
    pass


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_schema(value, schema, path="value"):
    """Validate a value against a small JSON-like schema. Raises SchemaError on mismatch.
    Supports type (one type or a list), enum, properties, required, additionalProperties,
    items, min/max, minLength/maxLength, pattern, maxItems."""
    if not isinstance(schema, dict):
        raise SchemaError(f"{path}: invalid schema")
    t = schema.get("type")
    if isinstance(t, list):
        last = None
        for one in t:
            try:
                check_schema(value, {**schema, "type": one}, path)
                return
            except SchemaError as e:
                last = e
        raise SchemaError(f"{path}: expected one of {t}") from last
    if t == "object":
        if not isinstance(value, dict):
            raise SchemaError(f"{path}: expected object")
        props = schema.get("properties") or {}
        for key in schema.get("required") or []:
            if key not in value:
                raise SchemaError(f"{path}.{key}: missing required field")
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    raise SchemaError(f"{path}.{key}: extra field not allowed")
        for key, val in value.items():
            if key in props:
                check_schema(val, props[key], f"{path}.{key}")
    elif t == "array":
        if not isinstance(value, list):
            raise SchemaError(f"{path}: expected array")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise SchemaError(f"{path}: too many items")
        if "items" in schema:
            for i, item in enumerate(value):
                check_schema(item, schema["items"], f"{path}[{i}]")
    elif t == "string":
        if not isinstance(value, str):
            raise SchemaError(f"{path}: expected string")
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise SchemaError(f"{path}: too short")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise SchemaError(f"{path}: too long")
        if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
            raise SchemaError(f"{path}: bad format")
    elif t == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaError(f"{path}: expected integer")
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaError(f"{path}: below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaError(f"{path}: above maximum")
    elif t == "number":
        if not _is_num(value):
            raise SchemaError(f"{path}: expected number")
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaError(f"{path}: below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaError(f"{path}: above maximum")
    elif t == "boolean":
        if not isinstance(value, bool):
            raise SchemaError(f"{path}: expected boolean")
    elif t == "null":
        if value is not None:
            raise SchemaError(f"{path}: expected null")
    elif t is not None:
        raise SchemaError(f"{path}: unknown schema type")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError(f"{path}: value not allowed")


def _num_or_none(x, places=4):
    return round(x, places) if _is_num(x) else None


def _str_or_none(x, limit=300):
    if x is None:
        return None
    s = str(x)
    return s if len(s) <= limit else s[:limit - 3] + "..."


LIMIT = {"type": "integer", "minimum": 1, "maximum": 20}
SYMBOL = {"type": "string", "minLength": 1, "maxLength": 12, "pattern": r"[A-Za-z0-9.=^-]+"}
SIDE = {"type": "string", "enum": ["BUY", "SELL", "buy", "sell"]}
JOURNAL_KIND = {"type": "string", "enum": ["ai", "learn", "office", "coin", "risk", "loss_limit", "other"]}

SEARCH_ITEM = {
    "type": "object", "additionalProperties": False,
    "required": ["kind", "sym", "t", "text", "score"],
    "properties": {
        "kind": {"type": "string", "enum": list(SR.KINDS)},
        "sym": {"type": ["string", "null"], "maxLength": 12},
        "t": {"type": ["string", "null"], "maxLength": 40},
        "text": {"type": "string", "minLength": 1, "maxLength": SR.MAX_TEXT},
        "score": {"type": "number", "minimum": 0},
    },
}
TRADE_ITEM = {
    "type": "object", "additionalProperties": False,
    "required": ["t", "sym", "side", "price", "qty", "pnl", "why"],
    "properties": {
        "t": {"type": ["string", "null"], "maxLength": 40},
        "sym": {"type": "string", "maxLength": 12},
        "side": {"type": "string", "maxLength": 8},
        "price": {"type": ["number", "null"]},
        "qty": {"type": ["number", "null"]},
        "pnl": {"type": ["number", "null"]},
        "why": {"type": ["string", "null"], "maxLength": 300},
    },
}
JOURNAL_ITEM = {
    "type": "object", "additionalProperties": False,
    "required": ["t", "sym", "px", "why", "kind", "done", "ret"],
    "properties": {
        "t": {"type": ["string", "null"], "maxLength": 40},
        "sym": {"type": "string", "maxLength": 12},
        "px": {"type": ["number", "null"]},
        "why": {"type": ["string", "null"], "maxLength": 200},
        "kind": {"type": ["string", "null"], "maxLength": 20},
        "done": {"type": "boolean"},
        "ret": {"type": ["number", "null"]},
    },
}
WEEKLY_RESULT = {
    "type": ["object", "null"], "additionalProperties": False,
    "required": ["week", "t", "text"],
    "properties": {
        "week": {"type": ["string", "null"], "maxLength": 20},
        "t": {"type": ["string", "null"], "maxLength": 40},
        "text": {"type": ["string", "null"], "maxLength": 1500},
    },
}
SCORECARD_FIELDS = ("as_of", "days", "equity", "peak", "from_peak", "roman", "spy", "edge", "since",
                    "closed", "wins", "losses", "win_rate", "avg_win", "avg_loss")
SCORECARD_RESULT = {
    "type": "object", "additionalProperties": False, "required": list(SCORECARD_FIELDS),
    "properties": {
        "as_of": {"type": ["string", "null"], "maxLength": 20},
        "days": {"type": "integer", "minimum": 0},
        "equity": {"type": ["number", "null"]},
        "peak": {"type": ["number", "null"]},
        "from_peak": {"type": ["number", "null"]},
        "roman": {"type": ["number", "null"]},
        "spy": {"type": ["number", "null"]},
        "edge": {"type": ["number", "null"]},
        "since": {"type": ["string", "null"], "maxLength": 20},
        "closed": {"type": "integer", "minimum": 0},
        "wins": {"type": "integer", "minimum": 0},
        "losses": {"type": "integer", "minimum": 0},
        "win_rate": {"type": ["number", "null"]},
        "avg_win": {"type": ["number", "null"]},
        "avg_loss": {"type": ["number", "null"]},
    },
}


def _search_records(st, args):
    return SR.search(st, args["query"], limit=args.get("limit", 5), kinds=args.get("kinds"))


def _get_trades(st, args):
    rows = st.get("trades") if isinstance(st.get("trades"), list) else []
    sym = args.get("symbol")
    side = args.get("side")
    limit = args.get("limit", 5)
    out = []
    for t in reversed(rows):
        if not isinstance(t, dict):
            continue
        tsym = _str_or_none(t.get("sym"), 12) or ""
        if sym is not None and tsym.upper() != sym.upper():
            continue
        tside = _str_or_none(t.get("side"), 8) or ""
        if side is not None and tside.upper() != side.upper():
            continue
        out.append({"t": _str_or_none(t.get("t"), 40), "sym": tsym, "side": tside,
                    "price": _num_or_none(t.get("price")), "qty": _num_or_none(t.get("qty")),
                    "pnl": _num_or_none(t.get("pnl"), 2), "why": _str_or_none(t.get("why"), 300)})
        if len(out) >= limit:
            break
    return out


def _get_journal(st, args):
    rows = st.get("journal") if isinstance(st.get("journal"), list) else []
    sym = args.get("symbol")
    kind = args.get("kind")
    limit = args.get("limit", 5)
    out = []
    for e in reversed(rows):
        if not isinstance(e, dict):
            continue
        esym = _str_or_none(e.get("sym"), 12) or ""
        if sym is not None and esym.upper() != sym.upper():
            continue
        ekind = _str_or_none(e.get("kind"), 20)
        if kind is not None and ekind != kind:
            continue
        out.append({"t": _str_or_none(e.get("t"), 40), "sym": esym, "px": _num_or_none(e.get("px")),
                    "why": _str_or_none(e.get("why"), 200), "kind": ekind,
                    "done": bool(e.get("done")), "ret": _num_or_none(e.get("ret"))})
        if len(out) >= limit:
            break
    return out


def _get_logs(st, args):
    rows = st.get("log") if isinstance(st.get("log"), list) else []
    limit = args.get("limit", 5)
    out = []
    for line in reversed(rows):
        text = _str_or_none(line, 300)
        if text:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def _get_weekly(st, args):
    wk = st.get("weekly")
    if not isinstance(wk, dict) or not isinstance(wk.get("text"), str) or not wk["text"].strip():
        return None
    return {"week": _str_or_none(wk.get("week"), 20), "t": _str_or_none(wk.get("t"), 40),
            "text": _str_or_none(wk.get("text"), 1500)}


def _get_scorecard(st, args):
    summary = SC.summary(st)
    return {k: summary.get(k) for k in SCORECARD_FIELDS}


TOOLS = {
    "search_records": {
        "description": "BM25 keyword search over trades, journal, logs, lessons and weekly reports.",
        "args": {"type": "object", "additionalProperties": False, "required": ["query"],
                 "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 200},
                                "kinds": {"type": "array", "maxItems": len(SR.KINDS),
                                          "items": {"type": "string", "enum": list(SR.KINDS)}},
                                "limit": LIMIT}},
        "result": {"type": "array", "maxItems": 20, "items": SEARCH_ITEM},
        "fn": _search_records,
    },
    "get_trades": {
        "description": "Read-only list of recent trades, newest first, with optional symbol/side filters.",
        "args": {"type": "object", "additionalProperties": False,
                 "properties": {"symbol": SYMBOL, "side": SIDE, "limit": LIMIT}},
        "result": {"type": "array", "maxItems": 20, "items": TRADE_ITEM},
        "fn": _get_trades,
    },
    "get_journal": {
        "description": "Read-only list of rejected buys, newest first, with optional symbol/kind filters.",
        "args": {"type": "object", "additionalProperties": False,
                 "properties": {"symbol": SYMBOL, "kind": JOURNAL_KIND, "limit": LIMIT}},
        "result": {"type": "array", "maxItems": 20, "items": JOURNAL_ITEM},
        "fn": _get_journal,
    },
    "get_logs": {
        "description": "Read-only list of recent team log lines, newest first.",
        "args": {"type": "object", "additionalProperties": False, "properties": {"limit": LIMIT}},
        "result": {"type": "array", "maxItems": 20, "items": {"type": "string", "maxLength": 300}},
        "fn": _get_logs,
    },
    "get_weekly": {
        "description": "Read-only copy of the latest weekly report, or null if none exists.",
        "args": {"type": "object", "additionalProperties": False, "properties": {}},
        "result": WEEKLY_RESULT,
        "fn": _get_weekly,
    },
    "get_scorecard": {
        "description": "Read-only copy of the daily scorecard summary.",
        "args": {"type": "object", "additionalProperties": False, "properties": {}},
        "result": SCORECARD_RESULT,
        "fn": _get_scorecard,
    },
}


def call_tool(st, name, args=None):
    """Run one allowlisted read-only lookup. Checks arguments and output with schemas.
    Returns {"ok": True, "result": ...} or {"ok": False, "error": ...}. Never changes state."""
    if not isinstance(st, dict):
        return {"ok": False, "error": "state must be an object"}
    if not isinstance(name, str) or name not in TOOLS:
        return {"ok": False, "error": "unknown read-only lookup helper"}
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return {"ok": False, "error": "arguments must be an object"}
    spec = TOOLS[name]
    try:
        check_schema(args, spec["args"], "args")
    except SchemaError as e:
        return {"ok": False, "error": str(e)}
    try:
        result = spec["fn"](st, args)
    except Exception:
        return {"ok": False, "error": "lookup failed"}
    try:
        check_schema(result, spec["result"], "result")
    except SchemaError:
        return {"ok": False, "error": "lookup result failed schema check"}
    return {"ok": True, "result": result}


def _args(**kw):
    return {k: v for k, v in kw.items() if v is not None}


def search_records(st, query, kinds=None, limit=5):
    return call_tool(st, "search_records", _args(query=query, kinds=kinds, limit=limit))


def get_trades(st, symbol=None, side=None, limit=5):
    return call_tool(st, "get_trades", _args(symbol=symbol, side=side, limit=limit))


def get_journal(st, symbol=None, kind=None, limit=5):
    return call_tool(st, "get_journal", _args(symbol=symbol, kind=kind, limit=limit))


def get_logs(st, limit=5):
    return call_tool(st, "get_logs", _args(limit=limit))


def get_weekly(st):
    return call_tool(st, "get_weekly", {})


def get_scorecard(st):
    return call_tool(st, "get_scorecard", {})
