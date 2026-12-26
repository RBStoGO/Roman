"""Heartbeat watchdog: alert when no heartbeat has succeeded for 30 minutes.

Run by its own scheduled workflow (.github/workflows/watchdog.yml), so it still works when the main
heartbeat workflow fails or stops firing. It reads the `updated` time in docs/state.json (saved by the
last successful run). A small tracked file `.watchdog.json` remembers the outage that was alerted, so
one outage sends one alert, and a recovery sends one "back" message. The workflow commits that file.
"""
import argparse, datetime as dt, json, os
from . import config as C

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STATE_PATH = os.path.join(ROOT, "docs", "state.json")
MARKER_PATH = os.path.join(ROOT, ".watchdog.json")
LIMIT_MINUTES = 30


def parse_updated(raw):
    """Parse a state timestamp (naive or aware ISO text) into a naive UTC datetime; None if missing or bad."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        ts = dt.datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is not None:
        ts = ts.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return ts


def check(state, now=None, limit_minutes=LIMIT_MINUTES):
    """Return ok, age_minutes, updated and reason for one state dict. A dead Roman is not an outage."""
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    if now.tzinfo is not None:
        now = now.astimezone(dt.timezone.utc).replace(tzinfo=None)
    updated = state.get("updated") if isinstance(state, dict) else None
    if isinstance(state, dict) and state.get("dead"):
        return {"ok": True, "dead": True, "age_minutes": None, "updated": updated,
                "reason": "Roman is marked dead, so no heartbeat is expected."}
    ts = parse_updated(updated)
    if ts is None:
        return {"ok": False, "dead": False, "age_minutes": None, "updated": updated,
                "reason": f"docs/state.json has no valid heartbeat time (updated={updated!r})."}
    age = (now - ts).total_seconds() / 60
    if age >= limit_minutes:
        return {"ok": False, "dead": False, "age_minutes": round(age, 1), "updated": updated,
                "reason": f"no successful heartbeat for {age:.0f} minutes (last update {updated} UTC)."}
    return {"ok": True, "dead": False, "age_minutes": round(max(0.0, age), 1), "updated": updated,
            "reason": f"heartbeat is {max(0.0, age):.0f} minutes old."}


def channels_configured():
    return bool(C.NTFY_TOPIC or (os.environ.get("TELEGRAM_BOT_TOKEN") and os.environ.get("TELEGRAM_CHAT_ID")))


def default_notify(text):
    """Send via Roman's normal alert channels (ntfy and/or Telegram). Returns False if none is configured or sending fails."""
    if not channels_configured():
        print("WATCHDOG: no alert channel is set (need NTFY_TOPIC or TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID).")
        return False
    try:
        from . import run
        return run.notify(text, important=True) is True
    except Exception as e:
        print("WATCHDOG: alert could not be sent:", e)
        return False


def _read_marker(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _write_marker(path, note):
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(note, f, indent=1)
    os.replace(tmp, path)


def run_check(state_path=STATE_PATH, marker_path=MARKER_PATH, now=None, limit_minutes=LIMIT_MINUTES, notify_fn=None):
    """Check the saved state, send at most one alert per outage and one recovery message, and keep the marker in step.
    Returns a result dict whose action is one of: none, dead, cleared, alerted, already_alerted, alert_failed,
    recovered or recovery_failed."""
    send = notify_fn or default_notify
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    if now.tzinfo is not None:
        now = now.astimezone(dt.timezone.utc).replace(tzinfo=None)
    marker = _read_marker(marker_path)
    state, state_key = None, "unreadable"
    try:
        with open(state_path) as f:
            state = json.load(f)
        if not isinstance(state, dict):
            raise ValueError("state is not a JSON object")
        res = check(state, now, limit_minutes)
        if isinstance(res.get("updated"), str) and res["updated"]:
            state_key = res["updated"]
    except Exception as e:
        res = {"ok": False, "dead": False, "age_minutes": None, "updated": None,
               "reason": f"docs/state.json could not be read ({str(e)[:100]})."}
    base = {"ok": res["ok"], "dead": res.get("dead", False), "age_minutes": res.get("age_minutes"),
            "updated": res.get("updated"), "reason": res["reason"], "alerted": False, "send_failed": False}
    if res.get("dead"):
        if marker is not None and os.path.exists(marker_path):
            try:
                os.remove(marker_path)
            except OSError:
                pass
            base.update(action="cleared", message="Roman is marked dead. Watchdog is silent and cleared the old alert note.")
        else:
            base.update(action="dead", message="Roman is marked dead. Watchdog is silent.")
        return base
    if res["ok"]:
        if marker is None:
            base.update(action="none", message=f"OK: {res['reason']}")
            return base
        text = f"Watchdog: the heartbeat is back. Last update {res['updated']} UTC."
        if not send(text):
            base.update(action="recovery_failed", send_failed=True, message="Recovery message could not be sent; will retry next run.")
            return base
        try:
            os.remove(marker_path)
        except OSError:
            pass
        base.update(action="recovered", alerted=True, message="RECOVERED: " + text)
        return base
    if marker is not None and marker.get("outage_for") == state_key:
        base.update(action="already_alerted", message="Already alerted for this outage; no new alert sent.")
        return base
    text = "Watchdog: " + res["reason"] + " Check GitHub Actions for failed runs."
    if not send(text):
        base.update(action="alert_failed", send_failed=True, message="Alert could not be sent (no channel or send error); will retry next run.")
        return base
    note = {"outage_for": state_key, "alerted_at": now.isoformat(timespec="seconds"), "age_minutes": res.get("age_minutes")}
    try:
        _write_marker(marker_path, note)
    except OSError as e:
        base.update(action="alerted", alerted=True, send_failed=True,
                    message=f"ALERT SENT, but the alert note could not be saved ({e}); the alert may repeat next run.")
        return base
    base.update(action="alerted", alerted=True, message="ALERT SENT: " + res["reason"])
    return base


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m roman.watchdog", description="Alert if Roman has had no successful heartbeat for 30 minutes.")
    ap.add_argument("--state", default=STATE_PATH)
    ap.add_argument("--marker", default=MARKER_PATH)
    ap.add_argument("--limit", type=int, default=LIMIT_MINUTES)
    args = ap.parse_args(argv)
    res = run_check(args.state, args.marker, limit_minutes=args.limit)
    print("WATCHDOG: " + res["message"])
    return 1 if res.get("send_failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
