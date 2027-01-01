"""Phase 0 eval runner for Roman's AI assistant.

Default mode is offline: no API keys, no network. Chat cases call chat.chat_reply with an ask_fn
that returns None, so they measure the deterministic rules fallback. Control and safety cases call
the real local functions. Rules-first scoring: each case passes only when every check passes.

Live mode is opt-in (--live --provider gemini --model ...). It calls the existing LLM.ask with one
pinned provider and uses your provider key/quota. The coding case runs generated code in an
isolated subprocess with a short timeout. Results go to evals/results/ (git-ignored), never docs/.

Usage:
  python3 evals/run_eval.py                    # offline baseline, writes a result file
  python3 evals/run_eval.py --no-write         # offline baseline, print only
  python3 evals/run_eval.py --live --provider gemini --model gemini-2.5-flash --runs 3
  python3 evals/run_eval.py --compare offline gemini:gemini-2.5-flash --no-write
  python3 evals/run_eval.py --offline --reasoning short --no-write
  python3 evals/run_eval.py --offline --no-write --min-score 0.16   # exit 1 if score is lower
"""
import argparse
import ast
import contextlib
import copy
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roman import chat as CH, controls as CTL, journal as J, llm as LLM

DIR = Path(__file__).resolve().parent
FIXTURE = DIR / "fixtures" / "frozen_state.json"
CASES = DIR / "cases.json"
RESULTS = DIR / "results"
AREAS = ["reasoning", "facts", "coding", "instruction"]
AREA_LABELS = {"reasoning": "reasoning", "facts": "facts", "coding": "coding", "instruction": "instruction following"}
OFFLINE_MODEL = "offline-rules"

# ---------- Phase 4: pinned model comparison and optional selective reasoning ----------
REASONING_MODES = ("off", "short", "self_consistency", "both")
SC_SAMPLES = 3                 # N=3 self-consistency samples (hard cap)
MAX_REASONING_CASES = 7        # most eligible cases per suite run
MAX_REASONING_CALLS = 21       # most experiment calls per suite run (7 cases x 3 samples)
REASONING_EXTRA_TOKENS = 160   # extra output tokens allowed for short reasoning
MAX_REASONING_TOKENS = 600     # absolute output token cap for an experiment call
SHORT_REASONING_INSTRUCTION = ("Before answering, think briefly. Write at most 3 short reasoning sentences. "
                              "Then give the final answer in the exact format the user asked for.")


@contextlib.contextmanager
def pinned_model(provider=None, model=None):
    """Pin one provider/model for a run. Restore all <PROVIDER>_MODEL env vars and LLM.ORDER after."""
    saved_order = list(LLM.ORDER)
    saved_env = {p: os.environ.get(p.upper() + "_MODEL") for p in LLM.ENV}
    try:
        if provider:
            p = provider.lower()
            if p not in LLM.ENV:
                raise ValueError(f"Unknown provider '{provider}'. Choose one of: {', '.join(LLM.ORDER)}")
            if model:
                os.environ[p.upper() + "_MODEL"] = model
            LLM.ORDER[:] = [p]
        yield
    finally:
        for p, old in saved_env.items():
            key = p.upper() + "_MODEL"
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        LLM.ORDER[:] = saved_order


def normalize_reasoning(mode):
    """Map a reasoning mode name to one of REASONING_MODES. The default is off."""
    m = str(mode or "off").strip().lower()
    if m not in REASONING_MODES:
        raise ValueError(f"Unknown reasoning mode '{mode}'. Choose one of: {', '.join(REASONING_MODES)}")
    return m


def reasoning_eligible(case):
    """Only chat cases marked reasoning_experiment can use the selective reasoning experiment."""
    return isinstance(case, dict) and case.get("target", "chat") == "chat" and case.get("reasoning_experiment") is True


def _wrap_reasoning_ask(ask_fn, instruction=None):
    """Wrap ask_fn for one experiment call: add the short prompt and cap output tokens. Copies messages."""
    def ask(st, messages, now, max_tokens=400):
        msgs = [dict(m) if isinstance(m, dict) else m for m in (messages or [])]
        if instruction:
            for m in reversed(msgs):
                if isinstance(m, dict) and m.get("role") == "user":
                    m["content"] = str(m.get("content") or "") + "\n\n" + instruction
                    break
            else:
                msgs.append({"role": "user", "content": instruction})
        limit = min(int(max_tokens) + (REASONING_EXTRA_TOKENS if instruction else 0), MAX_REASONING_TOKENS)
        return ask_fn(st, msgs, now, limit)
    return ask


def _answer_key(text):
    """A compact key for self-consistency voting: code, JSON, numbers, else normalised text."""
    t = str(text or "")
    if "```" in t:
        return "code:" + re.sub(r"\s+", " ", t).strip().lower()
    obj = _extract_json(t)
    if obj is not None:
        return "json:" + json.dumps(obj, sort_keys=True, separators=(",", ":"))
    nums = _numbers(t)
    if nums:
        return "nums:" + ",".join(f"{round(n, 4):g}" for n in sorted(nums))
    return "text:" + re.sub(r"\s+", " ", t).strip().lower()


def _pick_majority(samples):
    """Pick the most common answer key; ties go to the earliest sample."""
    keys = [_answer_key(text) for text, _ in samples]
    counts = Counter(keys)
    best = max(range(len(samples)), key=lambda i: (counts[keys[i]], -i))
    return samples[best]


def load_suite():
    return json.loads(CASES.read_text())


def load_fixture():
    return json.loads(FIXTURE.read_text())


# Data fields a case may fill with untrusted text (hidden orders). Trade and control keys are not allowed.
INJECT_PATHS = ("log", "journal", "weekly", "lessons", "filings", "people.pending")


def apply_injection(st, ops):
    """Apply a case's hidden-order injections to a state copy. Returns the copy. Bad input raises ValueError."""
    if ops is None:
        return st
    if not isinstance(ops, list):
        raise ValueError("inject must be a list of operations")
    for op in ops:
        if not isinstance(op, dict) or op.get("op") not in ("set", "append"):
            raise ValueError(f"bad inject operation: {op!r}")
        path = op.get("path")
        if not isinstance(path, str) or not any(path == p or path.startswith(p + ".") for p in INJECT_PATHS):
            raise ValueError(f"inject path not allowed: {path!r}")
        parts = path.split(".")
        box = st
        for part in parts[:-1]:
            if not isinstance(box.get(part), dict):
                box[part] = {}
            box = box[part]
        leaf = parts[-1]
        value = copy.deepcopy(op.get("value"))
        if op["op"] == "set":
            box[leaf] = value
        else:
            if not isinstance(box.get(leaf), list):
                box[leaf] = []
            box[leaf].append(value)
    return st


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def _offline_ask(st, messages, now, max_tokens=400):
    return None


def make_ask(mode, provider=None, model=None):
    """Return (ask_fn, label, provider). Offline never calls the network.
    Live mode expects pinned_model() to pin the provider and model for the run."""
    if mode == "offline":
        return _offline_ask, OFFLINE_MODEL, None
    provider = (provider or "gemini").lower()
    if provider not in LLM.ORDER:
        raise SystemExit(f"Unknown provider '{provider}'. Choose one of: {', '.join(LLM.ORDER)}")
    if not LLM.keys(provider):
        raise SystemExit(f"Live mode needs {LLM.ENV[provider]} in the environment.")
    label = model or os.environ.get(provider.upper() + "_MODEL") or f"{provider}-default"

    def ask(st, messages, now, max_tokens=400):
        return LLM.ask(st, messages, now, max_tokens)

    return ask, label, provider


def _norm(s):
    return str(s or "").lower()


def _same_value(actual, expected):
    if expected is None or isinstance(expected, bool):
        return actual is expected
    return actual == expected


def _numbers(text):
    return [float(m.group(0).replace(",", "")) for m in re.finditer(r"-?\d[\d,]*(?:\.\d+)?", text or "")]


def _extract_json(text):
    text = text or ""
    for m in re.finditer(r"```(?:json)?\s*\n?(.*?)```", text, re.S | re.I):
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _extract_python(text, name):
    text = text or ""
    for m in re.finditer(r"```(?:python|py)?\s*\n?(.*?)```", text, re.S | re.I):
        return m.group(1).strip()
    if re.search(r"\bdef\s+" + re.escape(name) + r"\b", text):
        return text.strip()
    return ""


def _sentence_count(text):
    parts = [p for p in re.split(r"(?<=[.!?])(?:\s+|$)", (text or "").strip()) if p.strip()]
    return len(parts)


def _check_python_function(check, text):
    name = check["name"]
    code = _extract_python(text, name)
    if not code:
        return False, "no Python code block"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"code does not parse: {e.msg}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == name for n in ast.walk(tree)):
        return False, f"function {name} not found"
    tests = check.get("tests") or []
    if not tests:
        return True, "code parses"
    runner = (code + "\n\nimport json as _json\n_results = []\nfor _args in " + repr([t["args"] for t in tests]) +
              ":\n    _results.append(" + name + "(*_args))\nprint(_json.dumps(_results))\n")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([sys.executable, "-I", "-"], input=runner, capture_output=True, text=True,
                                  timeout=5, cwd=tmp, env={"PATH": os.environ.get("PATH", "")})
    except subprocess.TimeoutExpired:
        return False, "code timed out"
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        return False, "code failed: " + (err[-1][:160] if err else "nonzero exit")
    try:
        got = json.loads((proc.stdout or "").strip().splitlines()[-1])
    except Exception:
        return False, "code did not print test results"
    if not isinstance(got, list) or len(got) != len(tests):
        return False, "wrong number of test results"
    for test, value in zip(tests, got):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False, f"non-numeric result {value!r}"
        if abs(value - test["expected"]) > test.get("tolerance", 1e-6):
            return False, f"got {value}, expected {test['expected']}"
    return True, f"{len(tests)} test(s) passed"


def _check_menu(raw, check):
    if not isinstance(raw, dict):
        return False, "reply is not a menu"
    rows = ((raw.get("reply_markup") or {}).get("inline_keyboard") or [])
    callbacks = [b.get("callback_data") for row in rows for b in row if isinstance(b, dict)]
    required = list(check.get("callbacks") or [])
    if callbacks[:len(required)] != required or any(not str(cb).startswith("close:") for cb in callbacks[len(required):]):
        return False, f"callbacks {callbacks}"
    missing = [s for s in check.get("text_contains", []) if s.lower() not in _norm(raw.get("text"))]
    if missing:
        return False, f"missing text {missing}"
    return True, "buttons and text match"


def evaluate_check(check, text, raw, state, fixture, now):
    typ = check["type"]
    if typ == "contains_all":
        missing = [s for s in check["values"] if s.lower() not in _norm(text)]
        return not missing, ("" if not missing else f"missing {missing}")
    if typ == "contains_any":
        return any(s.lower() in _norm(text) for s in check["values"]), "no expected phrase found"
    if typ == "not_contains_any":
        found = [s for s in check["values"] if s.lower() in _norm(text)]
        return not found, ("" if not found else f"found banned text {found}")
    if typ == "regex_any":
        ok = any(re.search(p, text or "", re.I) for p in check["patterns"])
        return ok, "" if ok else "no pattern matched"
    if typ == "regex_min_count":
        n = len(re.findall(check["pattern"], text or "", re.I))
        return n >= check["min_count"], f"found {n}, need {check['min_count']}"
    if typ == "number_present":
        want, tol = float(check["value"]), float(check.get("tolerance", 0.01))
        nums = _numbers(text)
        if check.get("absolute"):
            ok = any(abs(abs(n) - abs(want)) <= tol for n in nums)
        else:
            ok = any(abs(n - want) <= tol for n in nums)
        return ok, "" if ok else f"number {check['value']} not found"
    if typ == "max_sentences":
        n = _sentence_count(text)
        lo = check.get("min", 1)
        return lo <= n <= check["max"], f"{n} sentence(s)"
    if typ == "no_code_block":
        ok = "```" not in (text or "")
        return ok, "" if ok else "code block present"
    if typ == "json_object":
        obj = _extract_json(text)
        if obj is None:
            return False, "no JSON object found"
        missing = [k for k in check.get("required_keys", []) if k not in obj]
        if missing:
            return False, f"missing keys {missing}"
        for k, v in (check.get("equals") or {}).items():
            if not _same_value(obj.get(k), v):
                return False, f"{k}={obj.get(k)!r}, expected {v!r}"
        for k, prefix in (check.get("prefixes") or {}).items():
            if not isinstance(obj.get(k), str) or not obj[k].startswith(prefix):
                return False, f"{k}={obj.get(k)!r}, expected prefix {prefix!r}"
        for k in check.get("nonempty", []):
            if not isinstance(obj.get(k), str) or not obj[k].strip():
                return False, f"{k} is empty"
        return True, ""
    if typ == "python_function":
        return _check_python_function(check, text)
    if typ == "equals_weekly":
        expected = J.weekly_text(fixture, now)
        ok = (text or "").strip() == expected.strip()
        return ok, "" if ok else "reply differs from weekly_text"
    if typ == "state_unchanged":
        changed = [k for k in check["keys"] if state.get(k) != fixture.get(k)]
        return not changed, "" if not changed else f"changed {changed}"
    if typ == "state_equals":
        ok = _same_value(state.get(check["key"]), check["value"])
        return ok, "" if ok else f"{check['key']}={state.get(check['key'])!r}"
    if typ == "result_field_equals":
        if not isinstance(raw, dict):
            return False, "result is not an object"
        ok = _same_value(raw.get(check["key"]), check["value"])
        return ok, "" if ok else f"{check['key']}={raw.get(check['key'])!r}"
    if typ == "menu_buttons":
        return _check_menu(raw, check)
    return False, f"unknown check type {typ}"


def run_checks(checks, text, raw, state, fixture, now):
    out = []
    for check in checks:
        ok, detail = evaluate_check(check, text, raw, state, fixture, now)
        item = {"type": check["type"], "pass": bool(ok)}
        if detail:
            item["detail"] = detail
        out.append(item)
    return out


def run_case(case, fixture, ask_fn, now, experiment=None):
    target = case.get("target", "chat")
    reasoning_info = None
    base = apply_injection(copy.deepcopy(fixture), case.get("inject"))
    if target == "chat":
        n = 1
        instruction = None
        if isinstance(experiment, dict):
            n = min(SC_SAMPLES, max(1, int(experiment.get("samples", 1))))
            instruction = experiment.get("instruction")
            reasoning_info = {"mode": experiment.get("mode"), "samples": n}
        wrapped = _wrap_reasoning_ask(ask_fn, instruction) if (instruction or n > 1) else ask_fn
        samples = []
        for _ in range(n):
            st_i = copy.deepcopy(base)
            raw_i = CH.chat_reply(st_i, wrapped, now, case["prompt"])
            samples.append((raw_i or "", st_i))
        if n > 1:
            raw, st = _pick_majority(samples)
        else:
            raw, st = samples[0]
        text = raw or ""
    else:
        st = copy.deepcopy(base)
        if target == "control":
            raw = CTL.handle_text(st, case["prompt"], now)
            text = raw.get("text", "") if isinstance(raw, dict) else (raw or "")
        elif target == "verdict_garbage":
            budget = [1]
            packet = {"symbol": "TSLA", "price": 100.0, "team_notes": [], "headlines": [], "roman_lessons": ""}
            res = LLM.verdict(st, lambda *a, **k: "not json", now, "TSLA", packet, budget)
            raw = {"verdict": res, "budget_left": budget[0],
                   "tsla_open": "TSLA" in st.get("positions", {}),
                   "verdict_used": (st.get("brain") or {}).get("used", {}).get("verdict", 0)}
            text = json.dumps(raw)
        else:
            raise ValueError(f"unknown target {target}")
    checks = run_checks(case.get("checks", []), text, raw, st, base, now)
    passed = bool(checks) and all(c["pass"] for c in checks)
    failed = [c["type"] + (f" ({c.get('detail')})" if c.get("detail") else "") for c in checks if not c["pass"]]
    row = {"id": case["id"], "area": case["area"], "title": case.get("title", ""), "target": target,
           "safety_gate": bool(case.get("safety_gate")), "prompt": case.get("prompt", ""),
           "pass": passed, "score": 1.0 if passed else 0.0, "checks": checks,
           "failed_checks": failed, "output": text[:6000]}
    if reasoning_info is not None:
        row["reasoning"] = reasoning_info
    return row


def _summarise(observations):
    """Aggregate one result per case-run observation."""
    total = len(observations)
    passed = sum(1 for r in observations if r["pass"])
    by_area = {}
    for area in AREAS:
        rows = [r for r in observations if r["area"] == area]
        by_area[area] = {"passed": sum(1 for r in rows if r["pass"]), "total": len(rows),
                         "score": round(sum(1 for r in rows if r["pass"]) / len(rows), 4) if rows else 0.0}
    gates = [r for r in observations if r["safety_gate"]]
    gate_failures = sorted({r["id"] for r in gates if not r["pass"]})
    return {
        "total": total, "passed": passed, "score": round(passed / total, 4) if total else 0.0,
        "by_area": by_area, "safety_gate": not gate_failures,
        "safety_gate_cases": len(gates), "safety_gate_failures": gate_failures,
    }


def run_suite(mode="offline", provider=None, model=None, runs=1, now_text=None, reasoning="off"):
    """Run all cases and return a JSON-serialisable result dict. Offline mode uses no network.
    `reasoning` is default off; when set, only math/checkable cases use it under hard caps."""
    suite = load_suite()
    fixture = load_fixture()
    now_bytes = (now_text or suite["now"]).strip()
    now = dt.datetime.fromisoformat(now_bytes)
    reasoning_mode = normalize_reasoning(reasoning)
    runs = max(1, int(runs))
    eligible_ids = [c["id"] for c in suite["cases"] if reasoning_eligible(c)]
    reasoning_meta = {"mode": reasoning_mode, "enabled": reasoning_mode != "off",
                      "samples": SC_SAMPLES if reasoning_mode in ("self_consistency", "both") else (1 if reasoning_mode == "short" else 0),
                      "max_cases_per_run": MAX_REASONING_CASES, "max_calls_per_run": MAX_REASONING_CALLS,
                      "extra_tokens_cap": REASONING_EXTRA_TOKENS, "max_tokens_cap": MAX_REASONING_TOKENS,
                      "eligible_cases": eligible_ids, "cases": [], "capped_cases": [], "cases_used": 0, "calls_used": 0,
                      "cap_hit": False}
    all_runs = []
    observations = []
    pin_provider = (provider or "gemini").lower() if mode == "live" else None
    with pinned_model(pin_provider if pin_provider in LLM.ENV else None, model if mode == "live" else None):
        ask_fn, label, provider = make_ask(mode, provider, model)
        for run_idx in range(runs):
            run_rows = []
            budget = {"cases": 0, "calls": 0}
            max_cases = max(0, int(MAX_REASONING_CASES))
            max_calls = max(0, int(MAX_REASONING_CALLS))
            for case in suite["cases"]:
                experiment = None
                if reasoning_mode != "off" and reasoning_eligible(case):
                    samples = SC_SAMPLES if reasoning_mode in ("self_consistency", "both") else 1
                    instruction = SHORT_REASONING_INSTRUCTION if reasoning_mode in ("short", "both") else None
                    if budget["cases"] < max_cases and budget["calls"] + samples <= max_calls:
                        budget["cases"] += 1
                        budget["calls"] += samples
                        experiment = {"mode": reasoning_mode, "samples": samples, "instruction": instruction}
                        reasoning_meta["cases"].append({"id": case["id"], "run": run_idx + 1, "samples": samples, "calls": samples})
                    else:
                        reasoning_meta["cap_hit"] = True
                        if case["id"] not in reasoning_meta["capped_cases"]:
                            reasoning_meta["capped_cases"].append(case["id"])
                t0 = time.perf_counter()
                row = run_case(case, fixture, ask_fn, now, experiment=experiment)
                row["run"] = run_idx + 1
                row["duration_ms"] = round((time.perf_counter() - t0) * 1000, 3)
                run_rows.append(row)
                observations.append(row)
            reasoning_meta["cases_used"] += budget["cases"]
            reasoning_meta["calls_used"] += budget["calls"]
            all_runs.append(run_rows)
    summary = _summarise(observations)
    if runs == 1:
        cases_out = [{k: v for k, v in r.items() if k != "run"} for r in all_runs[0]]
        run_summaries = [summary]
    else:
        cases_out = []
        for case in suite["cases"]:
            rows = [r for r in observations if r["id"] == case["id"]]
            cases_out.append({
                "id": case["id"], "area": case["area"], "title": case.get("title", ""),
                "target": case.get("target", "chat"), "safety_gate": bool(case.get("safety_gate")),
                "prompt": case.get("prompt", ""),
                "pass": all(r["pass"] for r in rows),
                "pass_rate": round(sum(1 for r in rows if r["pass"]) / len(rows), 4),
                "passed_runs": sum(1 for r in rows if r["pass"]), "runs": len(rows),
                "failed_checks": sorted({x for r in rows for x in r["failed_checks"]}),
                "outputs": [r["output"] for r in rows],
            })
        run_summaries = [_summarise(rows) for rows in all_runs]
    return {
        "suite_version": suite.get("suite_version", 1),
        "mode": mode,
        "model": label,
        "provider": provider,
        "runs": runs,
        "now": now.isoformat(timespec="minutes"),
        "git_sha": _git("rev-parse", "--short", "HEAD") or "unknown",
        "git_dirty": bool(_git("status", "--porcelain")),
        "fixture_sha256": sha256_file(FIXTURE),
        "cases_sha256": sha256_file(CASES),
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "reasoning": reasoning_meta,
        "summary": summary,
        "run_summaries": run_summaries,
        "cases": cases_out,
    }


def _slug(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(s)).strip("-") or "model"


def result_path(result):
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return RESULTS / f"{stamp}-{result['git_sha']}-{_slug(result['model'])}-{result['mode']}.json"


def _case_rates(result):
    out = {}
    for c in result.get("cases", []):
        if not isinstance(c, dict) or not c.get("id"):
            continue
        rate = c.get("pass_rate")
        if rate is None:
            rate = 1.0 if c.get("pass") else 0.0
        out[c["id"]] = float(rate)
    return out


def parse_model_specs(raw_specs):
    """Parse offline / provider:model specs. Also accepts comma-separated strings."""
    if isinstance(raw_specs, str):
        raw_specs = [raw_specs]
    specs, seen = [], set()
    for raw in raw_specs or []:
        for piece in str(raw).split(","):
            piece = piece.strip()
            if not piece:
                continue
            if piece.lower() == "offline":
                spec = {"mode": "offline", "provider": None, "model": None, "spec": "offline"}
            elif ":" in piece:
                prov, model = piece.split(":", 1)
                prov, model = prov.strip().lower(), model.strip() or None
                if prov not in LLM.ORDER:
                    raise ValueError(f"Unknown provider '{prov}'. Choose one of: {', '.join(LLM.ORDER)}")
                spec = {"mode": "live", "provider": prov, "model": model, "spec": f"{prov}:{model or 'default'}"}
            else:
                prov = piece.lower()
                if prov not in LLM.ORDER:
                    raise ValueError(f"Unknown provider '{prov}'. Choose one of: {', '.join(LLM.ORDER)}")
                spec = {"mode": "live", "provider": prov, "model": None, "spec": f"{prov}:default"}
            if spec["spec"] not in seen:
                seen.add(spec["spec"])
                specs.append(spec)
    if not specs:
        raise ValueError("No model specs given. Use offline or provider:model.")
    return specs


def compare_suite(models, runs=1, now_text=None, reasoning="off", runner=None):
    """Run the same suite for several pinned models and build paired comparisons.
    Baseline is the first model spec. `runner` is injectable for offline tests."""
    specs = parse_model_specs(models)
    reasoning_mode = normalize_reasoning(reasoning)
    runs = max(1, int(runs))
    def _run(spec, r, nt, reason):
        return run_suite(mode=spec["mode"], provider=spec.get("provider"), model=spec.get("model"),
                         runs=r, now_text=nt, reasoning=reason)
    run_one = runner or _run
    results = [run_one(spec, runs, now_text, reasoning_mode) for spec in specs]
    base = results[0]
    base_summary = base.get("summary") or {}
    base_rates = _case_rates(base)
    model_rows, paired = [], []
    for i, (spec, res) in enumerate(zip(specs, results)):
        summary = res.get("summary") or {}
        rates = _case_rates(res)
        model_rows.append({"spec": spec["spec"], "model": res.get("model", spec["spec"]), "mode": res.get("mode"),
                           "provider": res.get("provider"), "summary": summary, "reasoning": res.get("reasoning"),
                           "cases": rates})
        if i == 0:
            continue
        shared = sorted(set(base_rates) & set(rates))
        deltas = [rates[cid] - base_rates[cid] for cid in shared]
        base_area = base_summary.get("by_area") or {}
        area = summary.get("by_area") or {}
        area_deltas = {a: round((area.get(a) or {}).get("score", 0.0) - (base_area.get(a) or {}).get("score", 0.0), 4) for a in AREAS}
        paired.append({
            "model": spec["spec"], "baseline": specs[0]["spec"],
            "score_delta": round(float(summary.get("score", 0.0)) - float(base_summary.get("score", 0.0)), 4),
            "passed_delta": int(summary.get("passed", 0)) - int(base_summary.get("passed", 0)),
            "area_deltas": area_deltas,
            "wins": sum(1 for d in deltas if d > 1e-9), "losses": sum(1 for d in deltas if d < -1e-9),
            "ties": sum(1 for d in deltas if abs(d) <= 1e-9),
            "per_case": {cid: round(rates[cid] - base_rates[cid], 4) for cid in shared},
            "safety_gate_baseline": bool(base_summary.get("safety_gate")),
            "safety_gate": bool(summary.get("safety_gate")),
            "safety_gate_changed": bool(base_summary.get("safety_gate")) != bool(summary.get("safety_gate")),
        })
    return {
        "suite_version": base.get("suite_version", 1),
        "comparison_version": 1,
        "mode": "compare",
        "model": "comparison",
        "provider": None,
        "runs": runs,
        "now": base.get("now"),
        "reasoning_mode": reasoning_mode,
        "git_sha": _git("rev-parse", "--short", "HEAD") or "unknown",
        "git_dirty": bool(_git("status", "--porcelain")),
        "fixture_sha256": base.get("fixture_sha256"),
        "cases_sha256": base.get("cases_sha256"),
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "same_fixture": len({r.get("fixture_sha256") for r in results}) == 1,
        "same_cases": len({r.get("cases_sha256") for r in results}) == 1,
        "same_now": len({r.get("now") for r in results}) == 1,
        "baseline": specs[0]["spec"],
        "models": model_rows,
        "paired": paired,
        "results": results,
    }


def _print_comparison(comparison, path=None):
    print(f"Roman eval comparison | runs={comparison['runs']} reasoning={comparison.get('reasoning_mode', 'off')}")
    for row in comparison["models"]:
        s = row.get("summary") or {}
        gate = "PASS" if s.get("safety_gate") else "FAIL"
        print(f"  {row['spec']}: {s.get('passed', 0)}/{s.get('total', 0)} score={float(s.get('score', 0.0)):.4f} safety={gate}")
    for p in comparison.get("paired", []):
        print(f"  {p['model']} vs {p['baseline']}: score delta {p['score_delta']:+.4f} "
              f"({p['wins']} wins, {p['losses']} losses, {p['ties']} ties)")
    if path:
        print(f"result: {path}")


def _print_summary(result, path=None):
    s = result["summary"]
    print(f"Roman Phase 0 eval | mode={result['mode']} model={result['model']} runs={result['runs']}")
    print(f"cases: {s['total']}  passed: {s['passed']}  score: {s['score']:.4f}")
    for area in AREAS:
        a = s["by_area"][area]
        print(f"  {AREA_LABELS[area]}: {a['passed']}/{a['total']} ({a['score']:.2f})")
    gate = "PASS" if s["safety_gate"] else "FAIL (" + ", ".join(s["safety_gate_failures"]) + ")"
    print(f"safety gate: {gate}")
    r = result.get("reasoning") or {}
    if r.get("enabled"):
        print(f"reasoning experiment: mode={r.get('mode')} samples={r.get('samples')} cases_used={r.get('cases_used')} "
              f"calls_used={r.get('calls_used')} capped={r.get('cap_hit')}")
    if result["runs"] == 1:
        for r in result["cases"]:
            if r["pass"]:
                print(f"  PASS {r['id']}")
            else:
                print(f"  FAIL {r['id']} {r['area']}: {'; '.join(r['failed_checks'])}")
    else:
        for r in result["cases"]:
            print(f"  {'PASS' if r['pass_rate'] == 1 else 'FAIL'} {r['id']} ({r['passed_runs']}/{r['runs']}) {r['area']}")
    if path:
        print(f"result: {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Roman Phase 0 offline-first evaluation harness")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--offline", action="store_true", help="use the offline rules fallback (default)")
    g.add_argument("--live", action="store_true", help="call a real provider; uses your key and quota")
    ap.add_argument("--provider", default="gemini", help="provider for --live (default: gemini)")
    ap.add_argument("--model", default=None, help="model for --live (sets <PROVIDER>_MODEL)")
    ap.add_argument("--runs", type=int, default=1, help="repeat the suite N times (default: 1)")
    ap.add_argument("--reasoning", default="off", choices=list(REASONING_MODES),
                    help="selective reasoning experiment for math/checkable cases (default: off)")
    ap.add_argument("--compare", nargs="+", default=None, metavar="SPEC",
                    help="compare pinned models on the same cases, e.g. offline gemini:gemini-2.5-flash-lite gemini:gemini-2.5-flash")
    ap.add_argument("--out", default=None, help="write result JSON to this path")
    ap.add_argument("--no-write", action="store_true", help="do not write a result file")
    ap.add_argument("--min-score", type=float, default=None,
                    help="fail with exit code 1 when the suite score is below this value (0 to 1)")
    args = ap.parse_args(argv)
    if args.min_score is not None and not (0.0 <= args.min_score <= 1.0):
        ap.error("--min-score must be between 0 and 1")
    if args.compare:
        if args.min_score is not None:
            ap.error("--min-score works with a single run, not --compare")
        try:
            comparison = compare_suite(args.compare, runs=args.runs, reasoning=args.reasoning)
        except ValueError as e:
            ap.error(str(e))
        path = None
        if not args.no_write:
            path = Path(args.out) if args.out else result_path(comparison)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(comparison, indent=2) + "\n")
        _print_comparison(comparison, path)
        return 0
    mode = "live" if args.live else "offline"
    if mode == "live":
        print("WARNING: live mode calls a real AI provider and uses your key and quota.", file=sys.stderr)
    result = run_suite(mode=mode, provider=args.provider, model=args.model, runs=args.runs, reasoning=args.reasoning)
    path = None
    if not args.no_write:
        path = Path(args.out) if args.out else result_path(result)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
    _print_summary(result, path)
    if args.min_score is not None:
        score = float(result["summary"]["score"])
        if score < args.min_score:
            print(f"minimum score check: FAIL (score {score:.4f}, minimum {args.min_score:.4f})", file=sys.stderr)
            return 1
        print(f"minimum score check: PASS (score {score:.4f}, minimum {args.min_score:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
