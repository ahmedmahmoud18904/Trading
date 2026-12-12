"""سجل الترشيحات = المحفظة الوهمية: كل يوم البرنامج «بيشتري» أعلى 5 أسهم على الورق بسعر الساعة 2:00،
و«بيبيعهم» بخطة الخروج الحالية (هدف / وقف / تأمين / آخر المدة) — ويحسب لو كنت سمعت الكلام كنت كسبت ولا خسرت.

ده أصدق اختبار: الترشيح بيتسجّل *قبل* ما النتيجة تبان، بموديل مشافش الأيام دي خالص.
والنتايج دي نفسها بترجع تعلّم البرنامج (engine.live_learning): لو الحقيقي طلع أضعف من توقعاته بيقلّل ثقته.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, features as F

PATH = config.DATA_DIR / "journal.json"
TOP_N = 5


def load() -> list[dict]:
    return config.read_json_safe(PATH, [])


def record(snap: pd.DataFrame, decision_complete: bool) -> int:
    """يسجّل أعلى TOP_N لجلسة الترتيب — بس لو بيانات الساعة 2:00 كاملة (مش ترتيب مبدئي)."""
    if not decision_complete or snap.empty:
        return 0
    date = str(pd.Timestamp(snap.attrs["date"]).date())
    rows = load()
    if any(r["date"] == date for r in rows):
        return 0
    top = snap[snap["الترتيب"].notna()].nsmallest(TOP_N, "الترتيب")
    num = lambda v: None if v is None or pd.isna(v) else float(v)  # noqa: E731
    for _, r in top.iterrows():
        rows.append({"date": date, "rank": int(r["الترتيب"]), "symbol": r["السهم"],
                     # الاحتمالية والربح المتوقع «الخام» (قبل تصحيح التعلّم) — عشان التعلّم يقيس الموديل نفسه
                     "prob": float(r.get("_prob_raw", r["الاحتمالية"])),
                     "price_2pm": float(r["السعر"]), "verdict": r["الحكم"],
                     "exp": num(r.get("_exp_raw", r.get("الربح المتوقع %"))), "risk": r.get("المخاطرة") if pd.notna(r.get("المخاطرة")) else None,
                     "sector": r.get("_sector"), "star": bool(r.get("⭐")),
                     "recorded_at": str(pd.Timestamp.now(tz=config.TZ))[:16]})
    config.write_json_safe(PATH, rows)
    return len(top)


def _plan() -> dict:
    from . import forecast
    return (forecast.load() or {}).get("exit_plan") or {"target": config.SWING["target_pct"], "stop": config.SWING["stop_pct"]}


BACKFILL_PATH = config.MODEL_DIR / "paper_backfill.json"


def load_backfill() -> dict:
    """«لو كنت مشيت وراه آخر 3 شهور» — محسوب على الماضي بموديل مشافش الأيام دي (research/paper_backfill.py).
    منفصل عن السجل الحقيقي ومش بيدخل في التعلّم."""
    try:
        import json
        return json.loads(BACKFILL_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def evaluate(clean: dict, plan: dict | None = None, rows: list[dict] | None = None) -> pd.DataFrame:
    """كل ترشيح كصفقة على الورق: شراء بسعر 2:00، وخروج بخطة الخروج الحالية.
    status: 🎯 هدف · 🛑 وقف · 🔒 تأمين (خرج متعادل) · ⏱️ انتهت المدة · ⏳ لسه (مفتوحة — بنعرض سعرها دلوقتي)."""
    from . import forecast
    plan = plan or _plan()
    c = config.SWING
    H = c["horizon"]
    out = []
    for r in (load() if rows is None else rows):
        d = clean.get(r["symbol"])
        res = {**r, "status": "⏳ لسه", "net": np.nan, "gross": np.nan, "entry": np.nan, "exit_price": np.nan,
               "held": 0, "now_ret": np.nan, "hit": np.nan}
        date = pd.Timestamp(r["date"])
        if d is not None and date in d.index:
            i = int(d.index.get_loc(date))
            entry = float(d["last"].iloc[i]) if "last" in d else float(d["close"].iloc[i])
            res["entry"] = entry
            ret, k = forecast.simulate_exit(d, i, plan, H, 0.0)
            if np.isnan(ret):                                   # لسه مفتوحة
                res["held"] = len(d) - 1 - i
                res["now_ret"] = (float(d["close"].iloc[-1]) / entry - 1) * 100
            else:
                res.update(gross=ret, net=ret - config.COST_PCT, held=k, exit_price=entry * (1 + ret / 100))
                if ret >= plan["target"] - 1e-6:
                    res["status"] = "🎯 هدف"
                elif ret <= -plan["stop"] + 1e-6:
                    res["status"] = "🛑 وقف"                      # (أو فتح تحته بفجوة)
                elif k < H or abs(ret - config.COST_PCT) < 0.01:
                    res["status"] = "🔒 تأمين"                    # الوقف كان طلع لسعر الشرا
                else:
                    res["status"] = "⏱️ انتهت المدة"
            # للتعلّم: هل وصل لهدف الموديل الأصلي قبل الوقف؟ (ده اللي «الاحتمالية» بتتوقعه)
            lab = F.swing_labels(d, c["target_pct"], c["stop_pct"], H, "close")
            if date in lab.index and pd.notna(lab.at[date, "trade_ret"]):
                res["hit"] = float(lab.at[date, "label"])
        out.append(res)
    df = pd.DataFrame(out)
    for col in ("net", "gross", "entry", "exit_price", "now_ret", "hit"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def paper_money(df: pd.DataFrame, amount: float, trader: bool = False) -> pd.DataFrame:
    """بالجنيه: لو حطيت «amount» في كل صفقة — بعد رسوم ثاندر الحقيقية (شراء + بيع)."""
    from . import engine
    df = df.copy()
    if df.empty:
        return df

    def pnl(ret):
        if pd.isna(ret):
            return np.nan
        buy_fee = engine.side_fee(amount, trader)
        gross_val = (amount - buy_fee) * (1 + ret / 100)
        return gross_val - engine.side_fee(gross_val, trader) - amount

    df["egp"] = df["gross"].map(pnl)                                   # الصفقات اللي خلصت
    df["egp_open"] = df["now_ret"].map(pnl)                            # المفتوحة لو بعتها دلوقتي
    df["net_real"] = df["egp"] / amount * 100
    return df


def scenarios(df: pd.DataFrame) -> list[dict]:
    """لو كنت مشيت ورا البرنامج بطرق مختلفة — كنت هتكسب كام؟"""
    out = []
    for name, m in (("الـ 5 كل يوم", np.ones(len(df), bool)), ("أعلى 3 بس", (df["rank"] <= 3).to_numpy()),
                    ("السهم رقم 1 بس", (df["rank"] == 1).to_numpy()),
                    ("⭐ بس (الفرصة 40% أو أكتر)", (df["prob"] >= 0.40).to_numpy())):
        x = df[m]
        done = x[x["egp"].notna()]
        out.append({"name": name, "n": int(m.sum()), "done": len(done), "open": int(x["egp"].isna().sum()),
                    "win": float((done["egp"] > 0).mean()) if len(done) else None,
                    "egp": float(done["egp"].sum()) if len(done) else 0.0,
                    "avg": float(done["net_real"].mean()) if len(done) else None,
                    "open_egp": float(x.loc[x["egp"].isna(), "egp_open"].sum(skipna=True))})
    return out
