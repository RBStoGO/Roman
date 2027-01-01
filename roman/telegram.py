import requests
http = requests

def call(token, method, **kw):
    return http.post(f"https://api.telegram.org/bot{token}/{method}", json=kw, timeout=25).json()

def get_username(token):
    """Bot username for one-tap Telegram links on the dashboard. Returns None if Telegram cannot answer."""
    try: res = call(token, "getMe")
    except Exception as e:
        print("TELEGRAM getMe failed:", e); return None
    if isinstance(res, dict) and res.get("ok"):
        u = (res.get("result") or {}).get("username") if isinstance(res.get("result"), dict) else None
        return str(u)[:64] if u else None
    return None

def send(token, chat_id, text, reply_markup=None):
    """Returns True only when Telegram accepted the message (so alerts can retry after a failure)."""
    kw = {"chat_id": chat_id, "text": str(text)[:3900]}
    if reply_markup: kw["reply_markup"] = reply_markup
    try:
        res = call(token, "sendMessage", **kw)
    except Exception as e:
        print("telegram send failed", e); return False
    if isinstance(res, dict) and res.get("ok"): return True
    print("telegram send failed:", res.get("description", res) if isinstance(res, dict) else res)
    return False

def _send_reply(token, cid, reply):
    if isinstance(reply, dict): send(token, cid, reply.get("text", ""), reply.get("reply_markup"))
    else: send(token, cid, reply)

def poll(st, token, owner, reply_fn, callback_fn=None):
    """Checks for new messages and button taps (called every 5-minute heartbeat). Only the owner's chat gets answers."""
    try: res = call(token, "getUpdates", offset=st["tg_offset"], timeout=0, allowed_updates=["message", "callback_query"])
    except Exception as e:
        print("TELEGRAM: could not reach Telegram:", e); return
    if not res.get("ok"):
        d = str(res.get("description", res))
        print("TELEGRAM: the instant-reply helper is handling chat (webhook active) - fine." if "webhook" in d.lower()
              else "TELEGRAM: Telegram refused the token -> " + d)
        return
    print(f"TELEGRAM: connected, {len(res.get('result', []))} new message(s), chat id {'set' if owner else 'NOT set yet'}")
    for u in res.get("result", []):
        st["tg_offset"] = u["update_id"] + 1
        cq = u.get("callback_query")
        if cq:      # a button was tapped under a message
            data = cq.get("data") or ""
            chat = (cq.get("message") or {}).get("chat") or {}
            cid = str(chat.get("id", ""))
            if not owner or cid != str(owner): continue      # only the owner's buttons work
            try: reply = callback_fn(data) if callback_fn else "Buttons are not set up."
            except Exception as e:
                print("button reply failed", e); reply = "Sorry mate, that did not work."
            shown = reply.get("text", "") if isinstance(reply, dict) else str(reply)
            try: call(token, "answerCallbackQuery", callback_query_id=cq.get("id", ""), text=shown[:180])
            except Exception as e: print("telegram answer failed", e)
            _send_reply(token, cid, reply)
            continue
        m = u.get("message") or {}
        text, cid = m.get("text"), str((m.get("chat") or {}).get("id", ""))
        if not text or not cid: continue
        if not owner:
            send(token, cid, f"G'day! Your chat id is {cid}. Add it to GitHub as a secret named TELEGRAM_CHAT_ID so I only talk to you.")
        elif cid == str(owner):
            try: reply = reply_fn(text)
            except Exception as e:
                print("chat reply failed", e); reply = "Sorry mate, I had a hiccup. Try again in a bit."
            _send_reply(token, cid, reply)
