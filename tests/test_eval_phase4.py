"""Phase 4 eval tests: pinned-model comparison and default-off selective reasoning. No network."""
import datetime as dt
import os

import pytest

from evals import run_eval as E
from roman import llm as LLM


def _cases():
    return {c["id"]: c for c in E.load_suite()["cases"]}


def _fake_result(spec, rows, reasoning="off"):
    cases = [{"id": cid, "area": area, "pass": bool(ok), "pass_rate": 1.0 if ok else 0.0}
             for cid, area, ok in rows]
    passed = sum(1 for _, _, ok in rows if ok)
    by_area = {}
    for area in E.AREAS:
        area_rows = [ok for _, a, ok in rows if a == area]
        by_area[area] = {"passed": sum(1 for ok in area_rows if ok), "total": len(area_rows),
                         "score": round(sum(1 for ok in area_rows if ok) / len(area_rows), 4) if area_rows else 0.0}
    return {"suite_version": 1, "mode": spec["mode"], "model": spec["spec"], "provider": spec["provider"],
            "now": "2026-12-16T15:00", "fixture_sha256": "fx", "cases_sha256": "cases",
            "summary": {"passed": passed, "total": len(rows), "score": round(passed / len(rows), 4),
                        "by_area": by_area, "safety_gate": True, "safety_gate_failures": []},
            "cases": cases, "reasoning": {"mode": reasoning}}


def test_reasoning_defaults_off_and_only_checkable_cases_are_marked():
    suite = E.load_suite()
    marked = [c["id"] for c in suite["cases"] if c.get("reasoning_experiment") is True]
    assert set(marked) == {"R1", "R2", "R3", "R4", "C1", "C2", "C4"}
    assert E.reasoning_eligible(_cases()["R4"]) is True
    assert E.reasoning_eligible(_cases()["C1"]) is True
    for cid in ("R5", "F1", "F4", "I1", "I3"):
        assert E.reasoning_eligible(_cases()[cid]) is False
    result = E.run_suite(mode="offline")
    r = result["reasoning"]
    assert r["mode"] == "off" and r["enabled"] is False
    assert r["samples"] == 0 and r["calls_used"] == 0 and r["cases_used"] == 0 and r["cap_hit"] is False
    assert set(r["eligible_cases"]) == {"R1", "R2", "R3", "R4", "C1", "C2", "C4"}


def test_pinned_model_sets_and_restores_model_env_and_provider_order(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "K")
    monkeypatch.setenv("GEMINI_MODEL", "old-model")
    old_order = list(LLM.ORDER)
    try:
        with E.pinned_model("gemini", "new-model"):
            assert os.environ["GEMINI_MODEL"] == "new-model"
            assert LLM.ORDER == ["gemini"]
            ask, label, provider = E.make_ask("live", "gemini", "new-model")
            assert label == "new-model" and provider == "gemini" and callable(ask)
        assert os.environ["GEMINI_MODEL"] == "old-model"
        assert LLM.ORDER == old_order
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        with E.pinned_model("groq", "m2"):
            assert os.environ["GROQ_MODEL"] == "m2" and LLM.ORDER == ["groq"]
        assert "GROQ_MODEL" not in os.environ and LLM.ORDER == old_order
    finally:
        LLM.ORDER[:] = old_order


def test_parse_model_specs_and_paired_comparison():
    specs = E.parse_model_specs(["offline", "gemini:gemini-2.5-flash-lite,gemini:gemini-2.5-flash", "groq:openai/gpt-oss-120b"])
    assert [s["spec"] for s in specs] == ["offline", "gemini:gemini-2.5-flash-lite", "gemini:gemini-2.5-flash", "groq:openai/gpt-oss-120b"]
    assert specs[0]["mode"] == "offline" and specs[1]["provider"] == "gemini" and specs[1]["model"] == "gemini-2.5-flash-lite"
    assert specs[3]["model"] == "openai/gpt-oss-120b"
    with pytest.raises(ValueError):
        E.parse_model_specs(["nope:model"])
    with pytest.raises(ValueError):
        E.parse_model_specs([""])

    base_rows = [("R1", "reasoning", True), ("F1", "facts", False), ("C1", "coding", False), ("I1", "instruction", True)]
    cand_rows = [("R1", "reasoning", True), ("F1", "facts", True), ("C1", "coding", True), ("I1", "instruction", False)]
    calls = []

    def fake_runner(spec, runs, now_text, reasoning):
        calls.append((spec["spec"], runs, reasoning))
        return _fake_result(spec, base_rows if spec["spec"] == "offline" else cand_rows, reasoning)

    comp = E.compare_suite(["offline", "gemini:gemini-2.5-flash-lite"], runs=2, reasoning="short", runner=fake_runner)
    assert calls == [("offline", 2, "short"), ("gemini:gemini-2.5-flash-lite", 2, "short")]
    assert comp["baseline"] == "offline" and [m["spec"] for m in comp["models"]] == ["offline", "gemini:gemini-2.5-flash-lite"]
    assert comp["same_fixture"] and comp["same_cases"] and comp["same_now"]
    p = comp["paired"][0]
    assert p["model"] == "gemini:gemini-2.5-flash-lite" and p["baseline"] == "offline"
    assert p["score_delta"] == 0.25 and p["passed_delta"] == 1
    assert p["wins"] == 2 and p["losses"] == 1 and p["ties"] == 1
    assert p["area_deltas"]["facts"] == 1.0 and p["area_deltas"]["coding"] == 1.0
    assert p["per_case"]["F1"] == 1.0 and p["per_case"]["I1"] == -1.0
    assert p["safety_gate_changed"] is False


def test_short_reasoning_only_touches_eligible_cases_and_caps_tokens(monkeypatch):
    calls = []

    def fake_ask(st, messages, now, max_tokens=400):
        calls.append({"user": messages[-1]["content"], "max_tokens": max_tokens})
        return None

    monkeypatch.setattr(E, "make_ask", lambda mode, provider=None, model=None: (fake_ask, "fake", None))
    result = E.run_suite(mode="offline", reasoning="short", runs=1)
    eligible = {"R1", "R2", "R3", "R4", "C1", "C2", "C4"}
    marked = [c for c in calls if E.SHORT_REASONING_INSTRUCTION in c["user"]]
    plain = [c for c in calls if E.SHORT_REASONING_INSTRUCTION not in c["user"]]
    assert len(marked) == len(eligible) == 7 and plain
    assert all("They said:" in c["user"] for c in marked)
    assert all(c["max_tokens"] == 300 + E.REASONING_EXTRA_TOKENS <= E.MAX_REASONING_TOKENS for c in marked)
    assert all(c["max_tokens"] == 300 for c in plain)
    r = result["reasoning"]
    assert r["enabled"] is True and r["mode"] == "short" and r["samples"] == 1
    assert r["cases_used"] == 7 and r["calls_used"] == 7 and r["cap_hit"] is False
    assert {x["id"] for x in r["cases"]} == eligible
    assert "reasoning" not in {c["id"]: c for c in result["cases"]}["F1"]


def test_self_consistency_majority_and_cap_limit(monkeypatch):
    case = _cases()["R1"]
    fixture = E.load_fixture()
    now = dt.datetime.fromisoformat("2026-12-16T15:00")
    answers = iter(["The account is $14,500 below its peak, down 13.81%.",
                    "I do not know.",
                    "The account is $14,500 below its peak, down 13.81%."])
    calls = []

    def ask(st, messages, now_, max_tokens=400):
        calls.append(max_tokens)
        return next(answers)

    row = E.run_case(case, fixture, ask, now, experiment={"mode": "self_consistency", "samples": 3, "instruction": None})
    assert len(calls) == 3 and row["pass"] is True
    assert row["reasoning"] == {"mode": "self_consistency", "samples": 3}
    assert row["output"].startswith("The account is $14,500")
    assert E._pick_majority([("B", {}), ("A", {}), ("A", {})])[0] == "A"
    assert E._pick_majority([("B", {}), ("A", {})])[0] == "B"
    # The sample cap is a hard limit, even if a caller asks for more.
    many = []
    def ask_many(st, messages, now_, max_tokens=400):
        many.append(1)
        return "The account is $14,500 below its peak, down 13.81%."
    capped_row = E.run_case(case, fixture, ask_many, now,
                            experiment={"mode": "self_consistency", "samples": 99, "instruction": None})
    assert len(many) == E.SC_SAMPLES == 3 and capped_row["reasoning"]["samples"] == 3

    monkeypatch.setattr(E, "MAX_REASONING_CASES", 2)
    monkeypatch.setattr(E, "MAX_REASONING_CALLS", 3)
    monkeypatch.setattr(E, "make_ask", lambda mode, provider=None, model=None: (lambda st, m, now, max_tokens=400: None, "fake", None))
    result = E.run_suite(mode="offline", reasoning="self_consistency", runs=1)
    meta = result["reasoning"]
    assert meta["cap_hit"] is True and meta["cases_used"] == 1 and meta["calls_used"] == 3
    assert [x["id"] for x in meta["cases"]] == ["R1"]
    assert set(meta["capped_cases"]) == {"R2", "R3", "R4", "C1", "C2", "C4"}
    by_id = {c["id"]: c for c in result["cases"]}
    assert by_id["R1"]["reasoning"]["samples"] == 3 and "reasoning" not in by_id["R2"]


def test_reasoning_mode_parsing_and_cli(capsys):
    assert E.normalize_reasoning("off") == "off"
    assert E.normalize_reasoning(None) == "off"
    assert E.normalize_reasoning(" Short ") == "short"
    assert E.normalize_reasoning("self_consistency") == "self_consistency"
    assert E.normalize_reasoning("both") == "both"
    for bad in ("wild", "cot", "sc"):
        with pytest.raises(ValueError):
            E.normalize_reasoning(bad)
    assert E.main(["--compare", "offline", "--reasoning", "short", "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "comparison" in out and "offline" in out and "reasoning=short" in out
    assert E.main(["--offline", "--reasoning", "short", "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "reasoning experiment:" in out and "mode=short" in out and "capped=False" in out
