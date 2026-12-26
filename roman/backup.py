"""Daily dated backups of docs/state.json that can be restored, plus a manual restore command.

The heartbeat workflow saves one copy per New York day under backups/state-YYYY-MM-DD.json before the
day's first run, so it is the state left by the previous session, and keeps the newest 60.
The state is already public in docs/state.json, so these copies add no new exposure.

    python -m roman.backup save           # save today's copy (no-op if today's copy already exists)
    python -m roman.backup list           # list available dates, newest first
    python -m roman.backup restore 2026-12-24
"""
import argparse, datetime as dt, json, os, re, shutil
from zoneinfo import ZoneInfo

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STATE_PATH = os.path.join(ROOT, "docs", "state.json")
BACKUP_DIR = os.path.join(ROOT, "backups")
KEEP_DAYS = 60
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
NAME_RE = re.compile(r"^state-(\d{4}-\d{2}-\d{2})\.json$")
CORE_KEYS = ("cash", "positions", "trades")


def _utc(now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    return now.replace(tzinfo=dt.timezone.utc) if now.tzinfo is None else now.astimezone(dt.timezone.utc)


def _check_date(day):
    if not isinstance(day, str) or not DAY_RE.match(day):
        raise ValueError("date must be in YYYY-MM-DD form")
    dt.date.fromisoformat(day)      # rejects impossible dates like 2026-02-30


def _validate_state(path):
    """A backup must be a JSON object with the three core keys, so a wrong file cannot be restored by mistake."""
    try:
        with open(path) as f:
            data = json.load(f)
    except OSError:
        raise
    except ValueError as e:
        raise ValueError(f"{os.path.basename(path)} is not valid JSON ({e})")
    if not isinstance(data, dict) or not all(k in data for k in CORE_KEYS):
        raise ValueError(f"{os.path.basename(path)} does not look like a Roman state file")
    return data


def save_daily(state_path=STATE_PATH, backup_dir=BACKUP_DIR, day=None, keep=KEEP_DAYS, now=None):
    """Save one dated copy of state.json per day. Existing copies for the day are left alone (a damaged one is replaced)."""
    if keep < 1:
        raise ValueError("keep must be at least 1")
    if day is None:
        day = _utc(now).astimezone(ZoneInfo("America/New_York")).date().isoformat()
    _check_date(day)
    target = os.path.join(backup_dir, f"state-{day}.json")
    if os.path.exists(target):
        try:
            _validate_state(target)
            return {"path": target, "created": False, "removed": []}
        except ValueError:
            pass        # replace a damaged copy with a good one
    _validate_state(state_path)
    os.makedirs(backup_dir, exist_ok=True)
    tmp = target + ".tmp"
    shutil.copyfile(state_path, tmp)
    os.replace(tmp, target)
    dated = sorted(f for f in os.listdir(backup_dir) if NAME_RE.match(f))
    removed = []
    for name in dated[:-keep]:
        try:
            os.remove(os.path.join(backup_dir, name))
            removed.append(name)
        except OSError:
            pass
    return {"path": target, "created": True, "removed": removed}


def list_backups(backup_dir=BACKUP_DIR):
    """Available backup dates, newest first."""
    if not os.path.isdir(backup_dir):
        return []
    days = []
    for name in os.listdir(backup_dir):
        m = NAME_RE.match(name)
        if not m:
            continue
        try:
            _check_date(m.group(1))
        except ValueError:
            continue
        days.append(m.group(1))
    return sorted(days, reverse=True)


def restore_backup(day, state_path=STATE_PATH, backup_dir=BACKUP_DIR, now=None):
    """Replace docs/state.json with the dated backup. The current state is first copied to backups/state-before-restore-*.json."""
    _check_date(day)
    src = os.path.join(backup_dir, f"state-{day}.json")
    if not os.path.exists(src):
        have = ", ".join(list_backups(backup_dir)[:10]) or "none"
        raise FileNotFoundError(f"no backup for {day}. Available dates: {have}")
    _validate_state(src)
    previous = None
    if os.path.exists(state_path):
        os.makedirs(backup_dir, exist_ok=True)
        stamp = _utc(now).strftime("%Y%m%dT%H%M%SZ")
        previous = os.path.join(backup_dir, f"state-before-restore-{stamp}.json")
        shutil.copyfile(state_path, previous)
    os.makedirs(os.path.dirname(os.path.abspath(state_path)), exist_ok=True)
    tmp = state_path + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, state_path)
    return {"date": day, "backup": src, "state": state_path, "previous": previous}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m roman.backup", description="Daily dated copies of Roman's state, and restore.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("save", help="save today's copy of docs/state.json")
    s.add_argument("--state", default=STATE_PATH)
    s.add_argument("--dir", default=BACKUP_DIR)
    s.add_argument("--date", default="", help="override the date (YYYY-MM-DD), useful for tests or manual copies")
    s.add_argument("--keep", type=int, default=KEEP_DAYS)
    ls = sub.add_parser("list", help="list available backup dates")
    ls.add_argument("--dir", default=BACKUP_DIR)
    r = sub.add_parser("restore", help="replace docs/state.json with a dated backup")
    r.add_argument("date")
    r.add_argument("--state", default=STATE_PATH)
    r.add_argument("--dir", default=BACKUP_DIR)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "save":
            info = save_daily(args.state, args.dir, day=args.date or None, keep=args.keep)
            print(("Saved " if info["created"] else "Already saved: ") + info["path"])
            if info["removed"]:
                print("Pruned old backups: " + ", ".join(info["removed"]))
            return 0
        if args.cmd == "list":
            days = list_backups(args.dir)
            print("\n".join(days) if days else "No backups yet.")
            return 0
        info = restore_backup(args.date, args.state, args.dir)
        print(f"Restored {info['state']} from {info['backup']}")
        if info["previous"]:
            print(f"Previous state kept at {info['previous']}")
        print("Commit and push docs/state.json to use it. On GitHub you can also run the Roman heartbeat workflow with restore_date.")
        return 0
    except Exception as e:
        print("Error:", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
