"""متابعة صفقاتك: البرنامج بيقولك إمتى تخرج (هدف / وقف / آخر يوم) عشان الانضباط."""
from __future__ import annotations

import json
import uuid

import pandas as pd

from . import config

PATH = config.DATA_DIR / "trades.json"


def load() -> list[dict]:
    return config.read_json_safe(PATH, [])


def save(trades: list[dict]) -> None:
    config.write_json_safe(PATH, trades)


def add(symbol: str, entry_price: float, qty: int, entry_date: str,
        target_pct: float | None = None, stop_pct: float | None = None) -> None:
    c = config.SWING
    tp = target_pct if target_pct is not None else c["target_pct"]
    sl = stop_pct if stop_pct is not None else c["stop_pct"]
    trades = load()
    trades.append({"id": uuid.uuid4().hex[:8], "symbol": symbol, "entry_price": float(entry_price), "qty": int(qty),
                   "entry_date": entry_date, "target": round(entry_price * (1 + tp / 100), 3),
                   "stop": round(entry_price * (1 - sl / 100), 3), "status": "open"})
    save(trades)


def close(trade_id: str, exit_price: float) -> None:
    trades = load()
    for t in trades:
        if t["id"] == trade_id:
            t.update(status="closed", exit_price=float(exit_price),
                     exit_date=str(pd.Timestamp.now(tz=config.TZ).date()))
    save(trades)


# بصمة باسورد المسح (sha256) — الباسورد نفسه مش متخزّن في الكود
DELETE_HASH = "11cf67150021838b0301bc43e15968e4485f45160af52e0119a606df9eae8209"


def password_ok(password: str) -> bool:
    import hashlib
    import hmac
    return hmac.compare_digest(hashlib.sha256((password or "").encode()).hexdigest(), DELETE_HASH)


def delete(trade_id: str, password: str) -> bool:
    """يمسح الصفقة لو الباسورد صح بس."""
    if not password_ok(password):
        return False
    save([t for t in load() if t["id"] != trade_id])
    return True


def status(trade: dict, clean: dict, plan: dict | None = None, atr_pct: float | None = None) -> dict:
    """الحالة الحالية + النصيحة. plan = خطة الخروج المختارة (تأمين/وقف متحرك) → الوقف بيتحدّث كل يوم."""
    d = clean.get(trade["symbol"])
    out = {"price": None, "pnl_pct": None, "days": None, "advice": "مفيش بيانات", "color": "gray",
           "stop": trade["stop"], "notes": []}
    if d is None or d.empty:
        return out
    since = d[d.index > pd.Timestamp(trade["entry_date"])]
    price = float(d["close"].iloc[-1])
    days = len(since)
    hi = since["high"].max() if len(since) else float("nan")
    lo = since["low"].min() if len(since) else float("nan")
    pnl = (price / trade["entry_price"] - 1) * 100
    out.update(price=price, pnl_pct=pnl, days=days)
    dyn_hit = False
    if plan and len(since):
        from . import forecast
        atr = atr_pct if atr_pct and atr_pct == atr_pct else 3.0
        # الوقف المتحدّث بأعلى سعر لحد امبارح، ونشوف النهارده نزل تحته ولا لأ
        peak_prev = float(since["high"].iloc[:-1].max()) if len(since) > 1 else trade["entry_price"]
        adv = forecast.exit_advice(trade["entry_price"], price, max(peak_prev, trade["entry_price"]), days, atr, plan)
        out["stop"] = max(trade["stop"], adv["stop"])
        out["notes"] = adv["notes"]
        dyn_hit = float(since["low"].iloc[-1]) <= out["stop"] and out["stop"] > trade["stop"]
    if pd.notna(lo) and lo <= trade["stop"]:
        out.update(advice="🛑 ضرب الوقف — اخرج فورًا", color="red")
    elif dyn_hit:
        out.update(advice="🔒 نزل تحت الوقف المتحدّث — بيع واحمي مكسبك", color="red")
    elif plan and plan.get("cut_day") and days >= plan["cut_day"] and pnl < plan.get("cut_min", 0):
        out.update(advice=f"⏱️ عدّى {plan['cut_day']} جلسات ولسه خسران — اخرج بدري", color="orange")
    elif pd.notna(hi) and hi >= trade["target"]:
        out.update(advice="🎯 وصل الهدف — بيع", color="green")
    elif days >= config.SWING["horizon"]:
        out.update(advice=f"⏳ خلصت الـ {config.SWING['horizon']} جلسات — بيع حتى لو خسران (متغيّرش خطتك)",
                   color="orange")
    else:
        out.update(advice=f"✋ استمر — فاضل {config.SWING['horizon'] - days} جلسة", color="blue")
    return out
