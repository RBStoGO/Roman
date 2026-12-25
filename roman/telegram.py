import requests
http = requests

def call(token, method, **kw):
    return http.post(f"https://api.telegram.org/bot{token}/{method}", json=kw, timeout=25).json()

def send(token, chat_id, text):
    try: call(token, "sendMessage", chat_id=chat_id, text=text[:3900])
    except Exception as e: print("telegram send failed", e)

def poll(st, token, owner, reply_fn):
    """Checks for new messages (called every 5-minute heartbeat). Only the owner's chat gets answers."""
    try: res = call(token, "getUpdates", offset=st["tg_offset"], timeout=0, allowed_updates=["message"])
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
        m = u.get("message") or {}
        text, cid = m.get("text"), str((m.get("chat") or {}).get("id", ""))
        if not text or not cid: continue
        if not owner:
            send(token, cid, f"G'day! Your chat id is {cid}. Add it to GitHub as a secret named TELEGRAM_CHAT_ID so I only talk to you.")
        elif cid == str(owner):
            try: reply = reply_fn(text)
            except Exception as e:
                print("chat reply failed", e); reply = "Sorry mate, I had a hiccup. Try again in a bit."
            send(token, cid, reply)
