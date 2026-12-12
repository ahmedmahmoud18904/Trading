"""تنبيهات تليجرام (ليك ولصاحبك): الفرص الساعة 2:00، الهدف/الوقف، الأخبار المهمة، ومشاكل البيانات.

الإعداد (مرة واحدة): اعمل بوت من @BotFather → خد التوكن → حطه في الإعدادات → ابعت أي رسالة للبوت
من كل موبايل → دوس «هات الـ chat IDs» في الإعدادات.
"""
from __future__ import annotations

import json

import pandas as pd
import requests

from . import config

SENT_PATH = config.DATA_DIR / "alerts_sent.json"
API = "https://api.telegram.org/bot{token}/{method}"


def _chats(s: dict) -> list[str]:
    return [c.strip() for c in str(s.get("tg_chats", "")).replace("،", ",").split(",") if c.strip()]


def configured(s: dict) -> bool:
    return bool(s.get("tg_token")) and bool(_chats(s))


def call(token: str, method: str, http_timeout: int = 20, **payload) -> dict:
    try:
        r = requests.post(API.format(token=token, method=method), json=payload, timeout=http_timeout)
        return r.json()
    except (requests.RequestException, ValueError):
        return {"ok": False}


def send_to(token: str, chat, text: str, buttons: list[list[tuple[str, str]]] | None = None) -> bool:
    """buttons = صفوف من (النص، callback_data)."""
    payload = {"chat_id": chat, "text": text[:4000], "parse_mode": "HTML", "disable_web_page_preview": True}
    if buttons:
        payload["reply_markup"] = {"inline_keyboard": [[{"text": t, "callback_data": d[:64]} for t, d in row]
                                                       for row in buttons]}
    return bool(call(token, "sendMessage", **payload).get("ok"))


def send(s: dict, text: str, buttons=None) -> int:
    """بيبعت لكل الـ chats — بيرجّع عدد اللي وصلهم."""
    if not configured(s):
        return 0
    return sum(send_to(s["tg_token"], chat, text, buttons) for chat in _chats(s))


def authorized(s: dict, chat_id) -> bool:
    return str(chat_id) in _chats(s)


PENDING_PATH = config.DATA_DIR / "bot_pending.json"


def add_pending(chat_id, name: str):
    """حد مش متسجل بعت للبوت — بنحفظه عشان تقدر تضيفه من الإعدادات (لو هو صاحبك)."""
    try:
        d = json.loads(PENDING_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    d[str(chat_id)] = name
    tmp = PENDING_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    tmp.replace(PENDING_PATH)


# ───────────── البوت التفاعلي: نبضة عشان نعرف إنه شغال ─────────────
ALIVE_PATH = config.DATA_DIR / "bot.alive"


def bot_alive(max_age_s: int = 180) -> bool:
    try:
        import time
        return time.time() - ALIVE_PATH.stat().st_mtime < max_age_s
    except OSError:
        return False


def pending() -> list[tuple[str, str]]:
    try:
        return list(json.loads(PENDING_PATH.read_text(encoding="utf-8")).items())
    except (OSError, ValueError):
        return []


def discover_chats(token: str) -> list[tuple[str, str]]:
    """(chat_id، الاسم) لكل حد بعت رسالة للبوت."""
    out = dict(pending())          # لو البوت شغال، هو اللي بيستقبل الرسايل وبيحفظ الجداد هنا
    r = requests.get(API.format(token=token, method="getUpdates"), timeout=20)
    if r.status_code == 409:       # البوت التفاعلي شغال وماسك الرسايل — كفاية اللي هو حفظه
        return list(out.items())
    r.raise_for_status()
    for u in r.json().get("result", []):
        m = u.get("message") or u.get("edited_message") or {}
        ch = m.get("chat", {})
        if "id" in ch:
            out[str(ch["id"])] = ch.get("first_name") or ch.get("title") or ch.get("username") or ""
    return list(out.items())


# ───────────── منع التكرار: كل تنبيه بيتبعت مرة واحدة ─────────────
def _sent() -> dict:
    try:
        return json.loads(SENT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def once(key: str) -> bool:
    """True أول مرة بس للمفتاح ده (وبيسجّله)."""
    d = _sent()
    if key in d:
        return False
    cutoff = (pd.Timestamp.now() - pd.Timedelta(days=30)).isoformat()
    d = {k: v for k, v in d.items() if v >= cutoff}       # تنضيف القديم
    d[key] = pd.Timestamp.now().isoformat()
    tmp = SENT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    tmp.replace(SENT_PATH)
    return True


def send_once(s: dict, key: str, text: str, buttons=None) -> bool:
    if not configured(s) or key in _sent():
        return False
    if send(s, text, buttons):
        once(key)
        return True
    return False
