"""Tests for pinned per-job AI routes, per-call model records and resting one model after bad JSON."""
import datetime as dt
import json

import requests

from roman import chat as CH, config as C, llm as LLM, run

NOW = dt.datetime(2026, 12, 16, 15, 0)
MSG = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]


class FakeResp:
    def __init__(self, code=200, data=None):
        self.status_code, self._d = code, data or {}

    def json(self):
        return self._d

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


class FakeHttp:
    def __init__(self, handler):
        self.h, self.calls = handler, []

    def get(self, url, **kw):
        self.calls.append(("GET", url, kw))
        return self.h("GET", url, kw)

    def post(self, url, **kw):
        self.calls.append(("POST", url, kw))
        return self.h("POST", url, kw)


def gem(text):
    return FakeResp(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})


def oai(text):
    return FakeResp(200, {"choices": [{"message": {"content": text}}]})


def keys_env(monkeypatch, **kw):
    for p, var in LLM.ENV.items():
        monkeypatch.delenv(var, raising=False)
        monkeypatch.delenv(p.upper() + "_MODEL", raising=False)
    for k, v in kw.items():
        monkeypatch.setenv(LLM.ENV[k], v)


def _model_from_url(url):
    return url.split("/models/", 1)[1].split(":generateContent", 1)[0]


def test_every_production_job_has_a_pinned_fallback_list(monkeypatch):
    keys_env(monkeypatch)
    jobs = {"chat", "verdict", "lessons", "ideas", "discover_people", "research_topics", "proposals"}
    assert jobs <= set(C.AI_JOB_ROUTES)
    for job in jobs:
        route = C.AI_JOB_ROUTES[job]
        assert len(route) >= 2, job
        assert all(p in LLM.ENV and isinstance(m, str) and m for p, m in route), job
        assert len({p for p, _ in route}) >= 2, job
        assert LLM.route_for(job) == list(route), job
    assert len({C.AI_JOB_ROUTES["chat"][0], C.AI_JOB_ROUTES["verdict"][0]}) >= 1


def test_chat_and_verdict_use_their_pinned_models_and_record_each_call(monkeypatch):
    keys_env(monkeypatch, gemini="K1")
    seen = []

    def h(m, url, kw):
        if m == "GET":
            return FakeResp(200, {"models": []})
        seen.append(_model_from_url(url))
        return gem(json.dumps({"action": "buy", "confidence": 0.8, "reason": "ok"}))

    monkeypatch.setattr(LLM, "http", FakeHttp(h))
    st = run.new_state()
    assert CH.chat_reply(st, LLM.ask, NOW, "hello")           # tracked as job "chat"
    out = LLM.verdict(st, LLM.ask, NOW, "AAA", {"symbol": "AAA", "price": 100.0}, [1])
    assert out and out["action"] == "buy"
    chat_model = C.AI_JOB_ROUTES["chat"][0][1]
    verdict_model = C.AI_JOB_ROUTES["verdict"][0][1]
    assert seen == [chat_model, verdict_model]
    calls = st["brain"]["call_log"]
    assert [c["job"] for c in calls] == ["chat", "verdict"]
    assert [c["model"] for c in calls] == [chat_model, verdict_model]
    assert all(c["provider"] == "gemini" for c in calls)
    assert st["brain"]["features"]["chat"]["last_model"] == chat_model
    assert st["brain"]["features"]["verdict"]["last_model"] == verdict_model
    assert st["brain"]["last_call"] == {"provider": "gemini", "model": verdict_model}
    blob = json.dumps(st["brain"])
    assert "K1" not in blob and "hello" not in blob


def test_fallback_uses_next_pinned_entry_and_records_actual_model(monkeypatch):
    keys_env(monkeypatch, gemini="K1", groq="G1")
    groq_model = next(m for p, m in C.AI_JOB_ROUTES["verdict"] if p == "groq")

    def h(m, url, kw):
        if m == "GET":
            return FakeResp(200, {"models": []})
        if "generativelanguage" in url:
            return FakeResp(503)
        assert kw["json"]["model"] == groq_model
        return oai(json.dumps({"action": "skip", "confidence": 0.6, "reason": "no"}))

    http = FakeHttp(h)
    monkeypatch.setattr(LLM, "http", http)
    st = run.new_state()
    out = LLM.verdict(st, LLM.ask, NOW, "BBB", {"symbol": "BBB"}, [1])
    assert out and out["action"] == "skip"
    assert st["brain"]["last_call"] == {"provider": "groq", "model": groq_model}
    assert any("generativelanguage" in url for _, url, _ in http.calls)
    assert st["brain"]["call_log"][-1]["provider"] == "groq"
    assert st["brain"]["call_log"][-1]["model"] == groq_model
    assert st["brain"]["features"]["verdict"]["models"] == {f"groq/{groq_model}": 1}


def test_repeated_bad_json_rests_only_failing_model_and_records_why(monkeypatch):
    keys_env(monkeypatch, gemini="K1", groq="G1")
    verdict_model = C.AI_JOB_ROUTES["verdict"][0][1]
    other_model = next(m for p, m in C.AI_JOB_ROUTES["verdict"] if p == "gemini" and m != verdict_model)
    chat_model = C.AI_JOB_ROUTES["chat"][0][1]
    state = {"healed": False, "gemini_calls": []}

    def h(m, url, kw):
        if m == "GET":
            return FakeResp(200, {"models": []})
        model = _model_from_url(url)
        state["gemini_calls"].append(model)
        if model == verdict_model and not state["healed"]:
            return gem("not json")
        return gem('{"action":"buy","confidence":0.8,"reason":"ok"}')

    monkeypatch.setattr(LLM, "http", FakeHttp(h))
    st = run.new_state()
    assert LLM.verdict(st, LLM.ask, NOW, "AAA", {"symbol": "AAA"}, [3]) is None
    assert state["gemini_calls"] == [verdict_model, verdict_model]    # first reply and its one repair
    label = f"gemini/{verdict_model}"
    rest = st["brain"]["rests"][label]
    assert rest["until"] == LLM._ts(NOW) + C.AI_BAD_JSON_REST_MINUTES * 60
    assert rest["since"] == NOW.isoformat(timespec="minutes")
    assert rest["why"].startswith("2 bad JSON replies in a row")
    assert "not valid JSON" in rest["why"]
    assert "gemini" not in st["brain"]["cool"]                        # the provider is not rested
    assert "gemini" not in st["brain"]["rests"]
    assert st["brain"]["bad_json"][label] == 0
    assert st["brain"]["features"]["verdict"]["parse_failures"] == 2
    assert LLM.status(st)["rests"][label]["why"] == rest["why"]
    # Another Gemini model still works during the rest: chat keeps using its own pinned model.
    assert CH.chat_reply(st, LLM.ask, NOW + dt.timedelta(minutes=1), "hello")
    assert st["brain"]["last_call"] == {"provider": "gemini", "model": chat_model}
    # The verdict job does not call the resting model again; it uses the next pinned Gemini model.
    out = LLM.verdict(st, LLM.ask, NOW + dt.timedelta(minutes=2), "BBB", {"symbol": "BBB"}, [3])
    assert out and out["action"] == "buy"
    assert state["gemini_calls"] == [verdict_model, verdict_model, chat_model, other_model]
    # After the rest ends, the first model is tried again. A good reply clears only its own streak.
    state["healed"] = True
    later = NOW + dt.timedelta(minutes=C.AI_BAD_JSON_REST_MINUTES + 1)
    st["brain"]["bad_json"][label] = 1
    st["brain"]["bad_json"][f"gemini/{other_model}"] = 1
    out = LLM.verdict(st, LLM.ask, later, "CCC", {"symbol": "CCC"}, [3])
    assert out and out["action"] == "buy"
    assert state["gemini_calls"][-1] == verdict_model
    assert st["brain"]["last_call"] == {"provider": "gemini", "model": verdict_model}
    assert st["brain"]["bad_json"][label] == 0
    assert st["brain"]["bad_json"][f"gemini/{other_model}"] == 1


def test_repair_goes_to_next_model_on_same_provider_after_model_rests(monkeypatch):
    keys_env(monkeypatch, gemini="K1", groq="G1")
    verdict_model = C.AI_JOB_ROUTES["verdict"][0][1]
    next_model = next(m for p, m in C.AI_JOB_ROUTES["verdict"] if p == "gemini" and m != verdict_model)
    label = f"gemini/{verdict_model}"
    seen = []

    def h(m, url, kw):
        if m == "GET":
            return FakeResp(200, {"models": []})
        model = _model_from_url(url)
        seen.append(model)
        text = "not json" if model == verdict_model else '{"action":"buy","confidence":0.8,"reason":"ok"}'
        return gem(text)

    http = FakeHttp(h)
    monkeypatch.setattr(LLM, "http", http)
    st = run.new_state()
    st["brain"]["bad_json"][label] = C.AI_BAD_JSON_LIMIT - 1
    out = LLM.verdict(st, LLM.ask, NOW, "AAA", {"symbol": "AAA"}, [1])
    assert out and out["action"] == "buy"
    assert seen == [verdict_model, next_model]
    assert st["brain"]["rests"][label]["until"] > LLM._ts(NOW)
    assert st["brain"]["last_call"] == {"provider": "gemini", "model": next_model}
    fs = st["brain"]["features"]["verdict"]
    assert fs["calls"] == 2 and fs["parse_failures"] == 1 and fs["repairs"] == 1
    assert [(c["provider"], c["model"]) for c in st["brain"]["call_log"]] == [
        ("gemini", verdict_model), ("gemini", next_model)]
    assert all("generativelanguage" in url for m, url, _ in http.calls if m == "POST")


def test_every_gemini_model_rests_before_fallback_to_another_provider(monkeypatch):
    keys_env(monkeypatch, gemini="K1", groq="G1")
    gemini_models = [m for p, m in C.AI_JOB_ROUTES["verdict"] if p == "gemini"]
    groq_model = next(m for p, m in C.AI_JOB_ROUTES["verdict"] if p == "groq")
    seen = []

    def h(m, url, kw):
        if m == "GET":
            return FakeResp(200, {"models": []})
        if "generativelanguage" in url:
            seen.append(("gemini", _model_from_url(url)))
            return gem("not json")
        seen.append(("groq", kw["json"]["model"]))
        return oai('{"action":"buy","confidence":0.8,"reason":"ok"}')

    monkeypatch.setattr(LLM, "http", FakeHttp(h))
    st = run.new_state()
    assert LLM.verdict(st, LLM.ask, NOW, "AAA", {"symbol": "AAA"}, [1]) is None
    assert list(st["brain"]["rests"]) == [f"gemini/{gemini_models[0]}"]
    assert st["brain"]["rests"][f"gemini/{gemini_models[0]}"]["why"].startswith("2 bad JSON replies in a row")
    # The next pinned Gemini model is tried next, not skipped because its provider shares the rest.
    assert LLM.verdict(st, LLM.ask, NOW + dt.timedelta(minutes=1), "BBB", {"symbol": "BBB"}, [1]) is None
    assert list(st["brain"]["rests"]) == [f"gemini/{gemini_models[0]}", f"gemini/{gemini_models[1]}"]
    out = LLM.verdict(st, LLM.ask, NOW + dt.timedelta(minutes=2), "CCC", {"symbol": "CCC"}, [1])
    assert out and out["action"] == "buy"
    assert st["brain"]["last_call"] == {"provider": "groq", "model": groq_model}
    assert seen == [("gemini", gemini_models[0]), ("gemini", gemini_models[0]),
                    ("gemini", gemini_models[1]), ("gemini", gemini_models[1]),
                    ("groq", groq_model)]


def test_call_log_keeps_recent_models_only_and_is_bounded():
    st = run.new_state()
    models = []

    def ask(st_, m, now, n=0):
        model = f"m{len(models) + 1}"
        st_["brain"]["last_call"] = {"provider": "p", "model": model}
        models.append(model)
        return "ok"

    for _ in range(LLM.CALL_LOG_LIMIT + 5):
        LLM.tracked_ask(st, NOW, "cap", ask, MSG, 10)
    log = st["brain"]["call_log"]
    assert len(log) == LLM.CALL_LOG_LIMIT
    assert [r["job"] for r in log] == ["cap"] * LLM.CALL_LOG_LIMIT
    assert log[0]["model"] == models[5] and log[-1]["model"] == models[-1]


def test_route_for_honours_model_env_override_and_provider_order(monkeypatch):
    keys_env(monkeypatch)
    monkeypatch.setenv("GEMINI_MODEL", "custom-gemini")
    monkeypatch.setenv("GROQ_MODEL", "custom/groq")
    route = LLM.route_for("verdict")
    assert route[0] == ("gemini", "custom-gemini")
    assert route.count(("gemini", "custom-gemini")) == 1       # repeated pinned models dedupe to the override
    assert ("groq", "custom/groq") in route
    monkeypatch.setattr(LLM, "ORDER", ["groq"])
    assert LLM.route_for("verdict") == [("groq", "custom/groq")]
    monkeypatch.setattr(LLM, "ORDER", ["xai"])
    assert LLM.route_for("verdict") == [("xai", C.AI_PROVIDER_MODELS["xai"])]
