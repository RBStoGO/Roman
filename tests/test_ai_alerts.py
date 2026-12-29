"""Tests for the AI brain availability check and its phone/Telegram alerts. No network."""
import datetime as dt
import hashlib
import random

import requests

from roman import config as C, llm as LLM, run

NOW = dt.datetime(2026, 12, 16, 15, 0)


class Resp:
    def __init__(self, code=200, data=None):
        self.status_code, self._d = code, data or {}

    def json(self):
        return self._d

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)


class Http:
    def get(self, url, **kw):
        return Resp(404)

    def post(self, url, **kw):
        return Resp(503)


def keys_env(monkeypatch, **kw):
    for p, var in LLM.ENV.items():
        monkeypatch.delenv(var, raising=False)
        monkeypatch.delenv(p.upper() + "_MODEL", raising=False)
    for k, v in kw.items():
        monkeypatch.setenv(LLM.ENV[k], v)


def _kid(provider, key):
    return provider + hashlib.sha1(key.encode()).hexdigest()[:6]


def _fetch(sym, period):
    if sym == "^VIX":
        return [(15.0, 1_000_000.0)] * 300
    n = 1000 if period == "max" else 260
    return [(100.0 - i * 0.01, 1_000_000.0) for i in range(n)]


def _models(provider):
    return LLM._provider_models(provider)


def test_availability_reports_capped_and_all_resting_reasons_and_earliest_return(monkeypatch):
    keys_env(monkeypatch, gemini="K1", groq="G1")
    st = run.new_state()
    b = LLM._brain(st, NOW)
    rest_until = LLM._ts(NOW + dt.timedelta(minutes=17))
    for m in _models("gemini"):
        b["rests"][f"gemini/{m}"] = {"until": rest_until, "since": "2026-12-16T15:00",
                                     "why": "2 bad JSON replies in a row: reply is not valid JSON"}
    b["used"]["groq"] = C.DAILY_CAPS.get("groq", 50)
    av = LLM.availability(st, NOW)
    assert av["configured"] is True and av["ok"] is False
    assert "resting after bad replies" in av["why"] and "2 bad JSON replies" in av["why"]
    assert "groq reached its daily call limit" in av["why"]
    assert av["until"] == "2026-12-16 15:17 UTC"       # earliest of the two return times

    # A rest on one Gemini model does not take the provider down while its other model is free.
    st2 = run.new_state()
    b2 = LLM._brain(st2, NOW)
    first = _models("gemini")[0]
    b2["rests"][f"gemini/{first}"] = {"until": rest_until, "why": "bad replies"}
    assert LLM.availability(st2, NOW)["ok"] is True


def test_availability_reports_cooling_keys_and_recovers_when_cooldown_ends(monkeypatch):
    keys_env(monkeypatch, groq="G1,G2")
    st = run.new_state()
    b = LLM._brain(st, NOW)
    b["cool"][_kid("groq", "G1")] = LLM._ts(NOW + dt.timedelta(minutes=10))
    assert LLM.availability(st, NOW)["ok"] is True             # the second key still works
    b["cool"][_kid("groq", "G2")] = LLM._ts(NOW + dt.timedelta(minutes=15))
    av = LLM.availability(st, NOW)
    assert av["ok"] is False and "all groq keys are resting after recent errors" in av["why"]
    assert av["until"] == "2026-12-16 15:10 UTC"
    assert LLM.availability(st, NOW + dt.timedelta(minutes=11))["ok"] is True


def test_failed_llm_call_cools_keys_and_marks_brain_unavailable(monkeypatch):
    keys_env(monkeypatch, gemini="K1")
    monkeypatch.setattr(LLM, "http", Http())
    st = run.new_state()
    assert LLM.ask(st, [{"role": "user", "content": "hi"}], NOW) is None
    av = LLM.availability(st, NOW)
    assert av["configured"] is True and av["ok"] is False
    assert "keys are resting after recent errors" in av["why"]
    assert av["until"] == "2026-12-16 15:05 UTC"


def test_ai_alert_sends_one_trip_and_one_clear_with_reason_and_return_time(monkeypatch):
    keys_env(monkeypatch, groq="G1")
    st = run.new_state()
    st["weekly"] = {"week": run.J.week_key(NOW)}
    b = LLM._brain(st, NOW)
    b["cool"][_kid("groq", "G1")] = LLM._ts(NOW + dt.timedelta(minutes=10))
    sent = []
    monkeypatch.setattr(run, "notify", lambda m, important=False: sent.append((m, important)) or True)

    out = run.step(st, _fetch, NOW, random.Random(0))
    assert len(sent) == 1 and sent[0][1] is True
    trip = sent[0][0]
    assert "Roman's AI brain is unavailable until 2026-12-16 15:10 UTC" in trip
    assert "all groq keys are resting after recent errors" in trip
    assert out["ai_alert"]["open"] is True

    # Same outage: no second trip alert.
    t2 = NOW + dt.timedelta(minutes=5)
    out = run.step(out, _fetch, t2, random.Random(1))
    assert len(sent) == 1

    # Cooldown over: one clear alert.
    t3 = NOW + dt.timedelta(minutes=11)
    out = run.step(out, _fetch, t3, random.Random(2))
    assert len(sent) == 2 and sent[1][1] is True
    clear = sent[1][0]
    assert "Roman's AI brain is back" in clear and "2026-12-16 15:10 UTC" in clear
    assert "all groq keys are resting after recent errors" in clear
    assert out["ai_alert"]["open"] is False

    # Later heartbeats do not repeat the clear alert.
    out = run.step(out, _fetch, t3 + dt.timedelta(minutes=5), random.Random(3))
    assert len(sent) == 2


def test_ai_alert_retries_failed_sends_and_keeps_one_trip_during_one_outage(monkeypatch):
    keys_env(monkeypatch, groq="G1")
    st = run.new_state()
    b = LLM._brain(st, NOW)
    kid = _kid("groq", "G1")
    b["cool"][kid] = LLM._ts(NOW + dt.timedelta(minutes=10))
    calls = []
    result = [False]
    monkeypatch.setattr(run, "notify", lambda m, important=False: calls.append((m, important)) or result[0])

    run._alert_ai(st, NOW)
    assert len(calls) == 1 and st["ai_alert"] == {}             # failed send is tried again later
    result[0] = True
    run._alert_ai(st, NOW + dt.timedelta(minutes=1))
    assert len(calls) == 2 and st["ai_alert"]["open"] is True
    assert len(calls) == 2

    # The cooldown gets longer while the outage stays open: update the stored end time, no new trip alert.
    b["cool"][kid] = LLM._ts(NOW + dt.timedelta(minutes=20))
    run._alert_ai(st, NOW + dt.timedelta(minutes=2))
    assert len(calls) == 2 and st["ai_alert"]["until"] == "2026-12-16 15:20 UTC"

    # A failed clear send is retried until it works.
    result[0] = False
    run._alert_ai(st, NOW + dt.timedelta(minutes=21))
    assert len(calls) == 3 and st["ai_alert"]["open"] is True
    result[0] = True
    run._alert_ai(st, NOW + dt.timedelta(minutes=22))
    assert len(calls) == 4 and st["ai_alert"]["open"] is False
    assert "2026-12-16 15:20 UTC" in calls[-1][0]
    run._alert_ai(st, NOW + dt.timedelta(minutes=27))
    assert len(calls) == 4


def test_no_ai_alert_when_no_provider_keys_are_set(monkeypatch):
    keys_env(monkeypatch)
    sent = []
    monkeypatch.setattr(run, "notify", lambda m, important=False: sent.append(m) or True)
    st = run.new_state()
    av = LLM.availability(st, NOW)
    assert av["configured"] is False and av["ok"] is False and "no AI provider keys are set" in av["why"]
    run._alert_ai(st, NOW)
    assert sent == [] and st["ai_alert"] == {}


def test_failed_calls_without_cooldown_still_alert_and_clear_on_success(monkeypatch):
    keys_env(monkeypatch, gemini="K1")

    class NotFound:
        def get(self, url, **kw):
            return Resp(404)

        def post(self, url, **kw):
            return Resp(404)

    monkeypatch.setattr(LLM, "http", NotFound())
    st = run.new_state()
    assert LLM.ask(st, [{"role": "user", "content": "hi"}], NOW) is None
    av = LLM.availability(st, NOW)
    assert av["ok"] is False and "all AI routes failed on the last call" in av["why"] and "HTTP 404" in av["why"]
    sent = []
    monkeypatch.setattr(run, "notify", lambda m, important=False: sent.append(m) or True)
    run._alert_ai(st, NOW)
    assert len(sent) == 1 and "unavailable until the next check" in sent[0] and "HTTP 404" in sent[0]
    assert st["ai_alert"]["open"] is True

    class Good:
        def post(self, url, **kw):
            return Resp(200, {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    monkeypatch.setattr(LLM, "http", Good())
    assert LLM.ask(st, [{"role": "user", "content": "hi again"}], NOW + dt.timedelta(minutes=5)) == "ok"
    run._alert_ai(st, NOW + dt.timedelta(minutes=5))
    assert len(sent) == 2 and "Roman's AI brain is back" in sent[1]
    assert st["ai_alert"]["open"] is False


def test_one_working_provider_means_the_brain_is_not_unavailable(monkeypatch):
    keys_env(monkeypatch, gemini="K1", groq="G1")
    st = run.new_state()
    b = LLM._brain(st, NOW)
    b["used"]["gemini"] = C.DAILY_CAPS.get("gemini", 50)
    assert LLM.availability(st, NOW)["ok"] is True
    sent = []
    monkeypatch.setattr(run, "notify", lambda m, important=False: sent.append(m) or True)
    run._alert_ai(st, NOW)
    assert sent == [] and st["ai_alert"] == {}
