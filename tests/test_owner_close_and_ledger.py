"""Tests for owner single-trade close, trailing stops, trade capacity and the Ledger dashboard. Offline."""
import datetime as dt
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from roman import run, agents as A, config as C, controls as CTL, exits as XT, telegram as TG, audit as AUD

NOW = dt.datetime(2026, 12, 16, 15, 0)
ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "docs" / "index.html"


def _closes(daily=0.01, n=60, start=100.0):
    out, p = [], start
    for i in range(n):
        p *= 1 + (daily if i % 2 else -daily)
        out.append(p)
    return out


def _plan(entry=100.0):
    return {"kind": "stock", "style": "standard", "rr": 2.0, "risk": 0.08, "be_r": 1.0,
            "sl": entry * 0.92, "sl0": entry * 0.92, "tp": entry * 1.16, "be": False,
            "trail_r": 1.5, "trail_dist": entry * 0.05, "peak": entry}


def test_owner_closes_one_trade_in_loss_before_stop_or_target():
    st = run.new_state()
    A.trader_buy(st, "AAA", 100.0, 10000.0, NOW.isoformat(timespec="minutes"), [], _plan())
    p = st["positions"]["AAA"]
    p["last"] = 95.0
    assert XT.check(p, 95.0, 1) is None                       # above the stop, below the target
    reply = CTL.apply(st, "close:AAA", NOW)
    assert "AAA" not in st["positions"]
    sells = [t for t in st["trades"] if t["side"] == "SELL"]
    assert len(sells) == 1 and sells[0]["price"] == 95.0 and sells[0]["why"] == "closed by owner"
    assert "Closed AAA" in reply and "loss" in reply and "before any stop or target" in reply
    assert st["lifetime"]["closed"] == 1 and st["lifetime"]["wins"] == 0
    assert st["lifetime"]["exits"] == {}                     # manual close is not a stop/target/time exit
    assert AUD.check(st) == []


def test_owner_closes_one_trade_in_profit_before_target():
    st = run.new_state()
    A.trader_buy(st, "BBB", 50.0, 5000.0, NOW.isoformat(timespec="minutes"), [], _plan(entry=50.0))
    p = st["positions"]["BBB"]
    p["last"] = 55.0
    assert XT.check(p, 55.0, 1) is None
    reply = CTL.apply(st, "close:bbb", NOW)                   # lower-case typed symbol still matches BBB
    assert "BBB" not in st["positions"]
    sells = [t for t in st["trades"] if t["side"] == "SELL"]
    assert len(sells) == 1 and sells[0]["price"] == 55.0 and sells[0]["why"] == "closed by owner"
    assert "Closed BBB" in reply and "profit" in reply and "before any stop or target" in reply
    assert st["lifetime"]["closed"] == 1 and st["lifetime"]["wins"] == 1
    assert AUD.check(st) == []


def test_owner_close_still_works_past_the_stop_and_unknown_symbols_are_safe():
    st = run.new_state()
    A.trader_buy(st, "CCC", 100.0, 10000.0, NOW.isoformat(timespec="minutes"), [], _plan())
    st["positions"]["CCC"]["last"] = 80.0
    assert XT.check(st["positions"]["CCC"], 80.0, 1) == "stop loss"      # normal check would sell at stop price
    before = json.dumps(st, sort_keys=True)
    assert "No open position matches 'ZZZ'" in CTL.apply(st, "close:ZZZ", NOW)
    assert "CCC" in st["positions"] and json.dumps(st, sort_keys=True) == before
    reply = CTL.apply(st, "close:CCC", NOW)
    sell = [t for t in st["trades"] if t["side"] == "SELL"][-1]
    assert sell["price"] == 80.0 and "loss" in reply and "CCC" not in st["positions"]
    assert AUD.check(st) == []


def test_single_close_command_phrases():
    assert CTL.parse_command("/close NVDA") == "close:nvda"
    assert CTL.parse_command("cancel order nvda") == "close:nvda"
    assert CTL.parse_command("please sell NVDA now") == "close:nvda"
    assert CTL.parse_command("sell XRP-USD") == "close:xrp usd"
    assert CTL.parse_command("close all") == "close_all"
    assert CTL.parse_command("cancel all orders") == "close_all"
    assert CTL.parse_command("close") is None
    assert CTL.parse_command("hello Roman") is None


def test_menu_has_a_close_button_for_every_open_position():
    st = run.new_state()
    for sym in ("AAA", "BBB", "CCC"):
        A.trader_buy(st, sym, 100.0, 10000.0, NOW.isoformat(timespec="minutes"), [], _plan())
    m = CTL.apply(st, "menu", NOW)
    assert f"of {C.MAX_POSITIONS}" in m["text"] and "even in loss or before the stop or target" in m["text"]
    buttons = [b for row in m["reply_markup"]["inline_keyboard"] for b in row]
    for sym in ("AAA", "BBB", "CCC"):
        assert any(b["callback_data"] == f"close:{sym}" and b["text"] == f"Close {sym} now" for b in buttons)
    reply = CTL.apply(st, "close:BBB", NOW)
    assert "Closed BBB" in reply and "BBB" not in st["positions"] and len(st["positions"]) == 2


def test_more_trades_allowed_and_thirteenth_is_blocked():
    assert C.MAX_POSITIONS >= 12 and C.MAX_EXPOSURE >= 0.75
    st = run.new_state()
    st["positions"] = {}
    for i in range(8):
        st["positions"][f"S{i}"] = {"qty": 40.0, "entry": 100.0, "last": 100.0, "sl": 95.0, "tp": 110.0,
                                    "opened": "t", "days": 0, "feats": []}
    st["cash"] = 100000.0 - 8 * 4000.0
    ninth = A.checker_risk(st, "XOM", 100.0, 1.0, plan={"sl": 95.0})
    assert ninth["ok"] and ninth["spend"] == 10000.0          # 9th slot is open now (was blocked at 8)

    st2 = run.new_state()
    st2["positions"] = {}
    for i in range(12):
        st2["positions"][f"T{i}"] = {"qty": 25.0, "entry": 100.0, "last": 100.0, "sl": 95.0, "tp": 110.0,
                                     "opened": "t", "days": 0, "feats": []}
    st2["cash"] = 100000.0 - 12 * 2500.0
    blocked = A.checker_risk(st2, "NEW13", 100.0, 1.0, plan={"sl": 95.0})
    assert not blocked["ok"] and "max positions" in blocked["note"]

    st3 = run.new_state()
    A.trader_buy(st3, "X", 100.0, 70000.0, "t")               # 70% invested: another 10% trade passes 75%
    cap = A.checker_risk(st3, "Y", 100.0)
    assert not cap["ok"] and "exposure" in cap["note"] and "75%" in cap["note"]


def test_trailing_stop_locks_gain_near_target_and_counts_exit():
    st = run.new_state()
    pl = XT.plan("AAPL", 100.0, _closes(0.01))
    assert pl["trail_r"] > 0 and pl["trail_dist"] > 0 and pl["trail_r"] < pl["rr"]
    A.trader_buy(st, "AAPL", 100.0, 10000.0, "t", [], pl)
    p = st["positions"]["AAPL"]
    risk = 100.0 - pl["sl0"]
    assert XT.check(p, 100.0 + 1.0 * risk, 1) is None and not p.get("trailing")   # break-even, not trailing yet
    trig = 100.0 + pl["trail_r"] * risk + 0.01
    assert XT.check(p, trig, 1) is None and p["trailing"] and p["sl"] > 100.0
    first_stop = p["sl"]
    assert XT.check(p, trig + 1.5, 1) is None and p["sl"] > first_stop
    higher_stop = p["sl"]
    assert XT.check(p, trig, 1) is None and p["sl"] == higher_stop                # only ever moves up
    assert XT.check(p, higher_stop - 0.01, 2) == "trailing stop"
    run.record_close(st, "AAPL", 30.0, "t", p, "trailing stop")
    e = st["lifetime"]["exits"]["stock|standard"]
    assert e["trail"] == 1 and e["n"] == 1 and e["tp"] == 0 and e["stop"] == 0


def test_get_username_reads_bot_name_and_survives_errors():
    class FakeResp:
        def __init__(self, data):
            self._data = data

        def json(self):
            return self._data

    class FakeHttp:
        def __init__(self, result):
            self.result, self.calls = result, []

        def post(self, url, json=None, timeout=None):
            self.calls.append((url, json))
            if isinstance(self.result, Exception):
                raise self.result
            return FakeResp(self.result)

    old = TG.http
    try:
        TG.http = FakeHttp({"ok": True, "result": {"username": "RomanTradesBot"}})
        assert TG.get_username("TOK") == "RomanTradesBot"
        assert TG.http.calls[0][0].endswith("/getMe")
        TG.http = FakeHttp({"ok": False, "description": "bad token"})
        assert TG.get_username("TOK") is None
        TG.http = FakeHttp(RuntimeError("offline"))
        assert TG.get_username("TOK") is None
    finally:
        TG.http = old
    assert run.new_state()["bot_username"] is None


def test_chat_knows_owner_can_close_any_trade_anytime():
    from roman import chat
    st = run.new_state()
    A.trader_buy(st, "AAA", 100.0, 10000.0, NOW.isoformat(timespec="minutes"), [], _plan())
    reply = chat.rules_reply(st, "Can you close a trade in loss before it hits the stop?")
    assert "/close SYMBOL" in reply and "even in loss or before its stop or target" in reply
    c = chat.context(st, "Can I close my trade anytime?")
    oc = c["owner_controls"]
    assert oc["can_close_any_trade_anytime"] is True
    assert oc["max_open_trades"] == C.MAX_POSITIONS and oc["max_invested"] == C.MAX_EXPOSURE
    assert "/close SYMBOL" in oc["close_one"] and "/closeall" in oc["close_all"]


def test_dashboard_has_ledger_layout_and_trade_controls():
    html = HTML_PATH.read_text()
    for marker in ('id="briefCard"', 'id="briefTitle"', 'id="briefPoints"', 'id="capacity"', 'id="themeBtn"',
                   'id="cmdBtn"', 'id="palette"', 'id="paletteInput"', 'id="paletteList"', 'id="tgUser"',
                   'data-close-all="1"', 'id="posCard"', 'id="chartCard"', 'class="sidebrand"', '--chart-up'):
        assert marker in html, marker
    for fn in ("function manualClose(", "function manualCloseAll(", "function telegramUrlFor(",
               "function briefSummary(", "function capacityInfo(", "function renderBrief(", "function renderCapacity("):
        assert fn in html, fn
    assert 'document.documentElement.setAttribute("data-theme",mode)' in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_dashboard_js_brief_capacity_and_manual_close():
    html = HTML_PATH.read_text()
    consts = "\n".join(re.search(r"^const " + n + r"=.*$", html, re.M).group(0) for n in ("esc", "money", "pct", "cls"))

    def block(start, end):
        i = html.index(start)
        j = html.index(end, i) + len(end)
        return html[i:j]

    js = consts + "\nlet S={bot_username:\"RomanBot\"};\nconst localStorage={getItem:()=>null,setItem:()=>{}};\n" + \
        block("// ---------- manual trade controls ----------", "// ---------- end manual trade controls ----------") + "\n" + \
        block("// ---------- portfolio brief ----------", "// ---------- end portfolio brief ----------") + "\n" + r'''
let opened=[],toasts=[],copied=[];
function toast(m){toasts.push(m)}
const navigator={clipboard:{writeText:t=>{copied.push(t);return Promise.resolve()}}};
const window={open:(u)=>{opened.push(u)}};
manualClose("NVDA");
const first={opened:opened.slice(),toasts:toasts.slice(),copied:copied.slice()};
opened=[];toasts=[];copied=[];
manualCloseAll();
const second={opened:opened.slice(),toasts:toasts.slice(),copied:copied.slice()};
const st={cash:60000,start:100000,
  positions:{NVDA:{qty:100,entry:100,last:110},XYZ:{qty:100,entry:50,last:45}},
  exit_rules:{limits:{max_positions:12,max_exposure:0.75},
              themes:{tech:{exposure:0.25,risk:0.02},energy:{exposure:0.1,risk:0.01}}}};
const b=briefSummary(st),c=capacityInfo(st);
console.log(JSON.stringify({close:closeCommand("NVDA"),all:closeAllCommand(),spaced:closeCommand(" NVDA "),empty:closeCommand(""),
  btn:closeButtonHtml("AAPL"),url:telegramUrlFor("/close NVDA"),urlAll:telegramUrlFor(closeAllCommand()),
  first,second,headline:b.headline,lead:b.lead,points:b.points,open:c.open,maxPositions:c.maxPositions,
  free:c.free,exposure:c.exposure,maxExposure:c.maxExposure,roomCash:c.roomCash,loaded:briefSummary(null).headline}));
'''
    proc = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["close"] == "/close NVDA" and out["all"] == "/closeall" and out["spaced"] == "/close NVDA" and out["empty"] == "/close"
    assert 'data-close-sym="AAPL"' in out["btn"] and ">Close</button>" in out["btn"]
    assert out["url"] == "https://t.me/RomanBot?text=%2Fclose%20NVDA"
    assert out["urlAll"] == "https://t.me/RomanBot?text=%2Fcloseall"
    assert out["first"]["opened"] == [out["url"]] and out["first"]["copied"] == ["/close NVDA"]
    assert "NVDA" in out["first"]["toasts"][0] and "Telegram opened" in out["first"]["toasts"][0]
    assert out["second"]["opened"] == [out["urlAll"]] and out["second"]["copied"] == ["/closeall"]
    assert "every open trade" in out["second"]["toasts"][0]
    assert out["headline"] == "2 open trades · 10 slots free"
    assert "75500.00" in out["lead"].replace(",", "") and "-24.50%" in out["lead"]
    assert any("NVDA" in x and "XYZ" in x and "close any open trade now" in x for x in out["points"])
    assert out["open"] == 2 and out["maxPositions"] == 12 and out["free"] == 10
    assert abs(out["exposure"] - 15500 / 75500) < 1e-9 and out["maxExposure"] == 0.75
    assert abs(out["roomCash"] - (75500 * 0.75 - 15500)) < 1e-6
    assert out["loaded"] == "Roman's read"
