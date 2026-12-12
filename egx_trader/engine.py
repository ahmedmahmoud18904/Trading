"""قلب البرنامج من غير واجهة: تحميل الأسعار → مؤشرات الساعة 2:00 → الترتيب + التوقعات + الأخبار.

بيستخدمه app.py (الصفحة) و worker.py (اللي بيشتغل في الخلفية ويبعت تنبيهات تليجرام) — نفس الحسابات بالظبط.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, data, features as F, forecast, model, news, signals

SETTINGS_PATH = config.DATA_DIR / "settings.json"
DEFAULTS = {"cap": 100_000, "maxpos": 3, "risk": 1.0, "auto": True, "cost_pct": config.COST_PCT,
            "tg_token": "", "tg_chats": "", "alert_picks": True, "alert_trades": True, "alert_news": True,
            "alert_health": True, "paper_start": None, "thndr_trader": False,
            "small_mode": False, "style": "active"}
MIN_EDGE = 0.3          # وضع المبلغ الصغير (نشيط): الربح المتوقع بعد رسوم صفقتك لازم يعدّي 0.3% (research/small_capital_experiment.py)
STRONG_PROB = 0.40      # ⭐ فرصة قوية: تاريخيًا 70% كسبانة (بس صفقتين تقريبًا في الشهر)


# ───────────── الإعدادات (مشتركة بين الصفحة والعامل اللي في الخلفية) ─────────────
def settings() -> dict:
    try:
        s = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        s = {}
    return {**DEFAULTS, **s}


def save_settings(**kw) -> dict:
    s = {**settings(), **kw}
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(SETTINGS_PATH)
    return s


# ───────────── الأسعار ─────────────
LOCK = config.DATA_DIR / ".refresh.lock"


def refresh_prices(progress=None) -> bool:
    """بيحدّث الأسعار — لو حد تاني (الصفحة أو العامل) بيحدّث دلوقتي بيستناه بدل ما الاتنين يكتبوا نفس الملفات."""
    import os
    import time
    for _ in range(90):                       # لو في تحديث شغال: استنى لحد دقيقة ونص
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - LOCK.stat().st_mtime > 300:      # قفل قديم من عملية وقعت
                    LOCK.unlink(missing_ok=True)
                    continue
            except OSError:
                continue
            time.sleep(1)
    else:
        return False                          # التاني لسه بيحدّث — هنقرا اللي هيكتبه
    try:
        syms = data.universe()
        # شموع 15 دقيقة كفاية: الشمعة اليومية بتتبني منها (الإغلاق والحجم متطابقين مع اليومي)
        data.update_many(syms + [config.INDEX_SYMBOL], "15m", workers=14, progress=progress)
        return True
    finally:
        LOCK.unlink(missing_ok=True)


def build_state() -> dict:
    syms = data.universe()
    daily, hourly, m15 = data.load_all(syms, "1d"), data.load_all(syms, "1h"), data.load_all(syms, "15m")
    idx_d = data.load_cached(config.INDEX_SYMBOL, "1d")
    idx_15 = data.load_cached(config.INDEX_SYMBOL, "15m")
    idx_intra = model.merge_intraday(data.load_cached(config.INDEX_SYMBOL, "1h"), idx_15)
    intra = {s: model.merge_intraday(hourly.get(s), m15.get(s)) for s in set(hourly) | set(m15)}
    clean = model.clean_all(daily, hourly, m15)
    # المؤشرات «زي ما كانت الساعة 2:00» — نفس اللي الموديل اتدرب عليه بالظبط
    panel = F.daily_panel_asof(clean, intra, F.clean_daily(idx_d, idx_intra), idx_intra)
    return {"clean": clean, "panel": panel, "m15": m15, "idx_d": idx_d, "idx_15": idx_15,
            "built": pd.Timestamp.now(tz=config.TZ)}


# ───────────── هل الأسعار طازة؟ ─────────────
def is_trading_day(t: pd.Timestamp) -> bool:
    return t.dayofweek not in (4, 5)


def last_bar_time(state: dict) -> pd.Timestamp | None:
    idx = state.get("idx_15")
    if idx is not None and len(idx):
        return pd.Timestamp(idx.index[-1])
    return None


def freshness(state: dict, now: pd.Timestamp | None = None) -> dict:
    """ok=False لو الأسعار أقدم من المفروض — ساعتها متاخدش قرار عليها."""
    now = now if now is not None else pd.Timestamp.now(tz=config.TZ)
    if now.tzinfo is not None:
        now = now.tz_convert(config.TZ).tz_localize(None)      # الشموع متخزنة بتوقيت القاهرة من غير منطقة
    last = last_bar_time(state)
    if last is None:
        return {"ok": False, "last": None, "msg": "مفيش أسعار خالص — اتأكد من النت."}
    mins = now.hour * 60 + now.minute
    in_session = is_trading_day(now) and 10 * 60 + 45 <= mins <= 14 * 60 + 30
    if in_session:
        lag = (now - last).total_seconds() / 60
        ok = lag <= 45
        msg = "" if ok else (f"آخر سعر وصل من {int(lag)} دقيقة والسوق مفتوح — مصدر الأسعار ممكن يكون واقف. "
                             "متشتريش على الأسعار دي.")
        return {"ok": ok, "last": last, "msg": msg}
    # برا الجلسة: لازم يكون عندنا آخر يوم تداول
    d = now.normalize() if (is_trading_day(now) and mins >= 15 * 60) else now.normalize() - pd.Timedelta(days=1)
    while not is_trading_day(d):
        d -= pd.Timedelta(days=1)
    ok = last.normalize() >= d
    msg = "" if ok else (f"آخر أسعار عندنا من {last:%Y-%m-%d} — المفروض يبقى فيه جلسة {d:%Y-%m-%d}. "
                         "لو مكانش إجازة رسمية يبقى التحديث واقف.")
    return {"ok": ok, "last": last, "msg": msg}


# ───────────── الترتيب + التوقعات + الأخبار ─────────────
def snapshot(state: dict, swing, fc=None, allowed: set | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = state["panel"]
    allowed = allowed if allowed is not None else set(data.thndr_universe())
    panel = panel[panel["symbol"].isin(allowed)]
    snap, raw = signals.swing_snapshot(panel, swing)
    attrs = snap.attrs
    snap["⭐"] = snap["الاحتمالية"] >= STRONG_PROB
    if fc is not None:
        pr = forecast.predict(fc, raw)
        pr["السهم"] = raw["symbol"].to_numpy()
        pr = pr.rename(columns={"up50": "هيوصل %", "up80": "أحسن سيناريو %", "down20": "أوحش سيناريو %",
                                "exp": "الربح المتوقع %", "risk": "المخاطرة", "risk_why": "_risk_why"})
        snap = snap.merge(pr, on="السهم", how="left")
        snap["ربح السهم ج"] = snap["السعر"] * snap["الربح المتوقع %"] / 100
    snap = apply_learning(snap)                         # تصحيح من النتايج الحقيقية (لو فيه صفقات كفاية)
    snap["الأخبار"] = [news_badge_text(s) for s in snap["السهم"]]
    v20 = dict(zip(raw["symbol"], np.expm1(raw["log_value20"].astype(float))))
    snap["_value20"] = snap["السهم"].map(v20)          # متوسط قيمة التداول اليومي بالجنيه
    snap["_sector"] = snap["السهم"].map(sector_groups()).fillna("تاني")
    snap.attrs = attrs
    return snap, raw


def news_badge_text(sym: str) -> str:
    s = news.summary(sym, days=5)
    if not s["n"]:
        return "—"
    icon = {"up": "🟢", "down": "🔴"}.get(s["tone"], "⚪")
    return f"{icon} {s['n']} خبر"


def decision_complete(sdate, now: pd.Timestamp | None = None) -> bool:
    """الترتيب نهائي لو الجلسة بتاعته عدّت الساعة 2:00."""
    now = (now or pd.Timestamp.now(tz=config.TZ)).tz_localize(None)
    return sdate < now.normalize() or now.hour >= F.DECISION_HOUR


def market_regime(raw: pd.DataFrame) -> dict:
    """حالة السوق (research/regime_experiment.py): لما المؤشر تحت متوسط 50 يوم، ترشيحات أعلى 3 تاريخيًا
    كسبت ≈ +0.3% للصفقة بس بدل +0.75% → مش بنوقف الشراء (لسه كسبانة)، بنقلّل المبلغ للنص."""
    if raw is None or raw.empty or "idx_dist_ma50" not in raw:
        return {"weak": False, "mult": 1.0, "msg": ""}
    dist = float(raw["idx_dist_ma50"].iloc[0])
    if dist < 0:
        return {"weak": True, "mult": 0.5, "dist": dist,
                "msg": f"المؤشر تحت متوسط 50 يوم ({dist:+.1f}%) — في الأيام دي الصفقات تاريخيًا مكسبها أقل بكتير. "
                       "اشتري بـ<b>نص المبلغ</b> العادي."}
    return {"weak": False, "mult": 1.0, "dist": dist, "msg": ""}


def stake_amount(s: dict, mult: float = 1.0) -> float:
    """حجم الصفقة = الأقل بين (رأس المال ÷ عدد الأسهم) و(أقصى خسارة مقبولة ÷ مسافة الوقف) × حالة السوق.
    وضع المبلغ الصغير: سهم واحد بالمبلغ كله (التقسيم بيضاعف الرسوم الثابتة) × حالة السوق."""
    if s.get("small_mode"):
        return mult * s["cap"]
    return mult * min(s["cap"] / s["maxpos"], s["cap"] * (s["risk"] / 100) / (config.SWING["stop_pct"] / 100))


STYLES = {"active": "⚡ نشيط — أحسن سهم مكسبه المتوقع يغطي الرسوم",
          "careful": "🛡️ حذر — الفرص ⭐ بس (40% أو أكتر)"}


def small_pick(snap: pd.DataFrame, s: dict, stake: float, open_trades: list[dict]) -> dict:
    """وضع المبلغ الصغير: صفقة واحدة في نفس الوقت. بيرجّع {"busy": صفقة مفتوحة} أو {"pick": صف، "skipped": [...]}."""
    if open_trades:
        return {"busy": open_trades[0], "pick": None, "skipped": []}
    trader = bool(s.get("thndr_trader"))
    skipped = []
    for _, r in snap[snap["الحكم"].str.contains("صالح")].head(3).iterrows():
        p = float(r["السعر"])
        value = int(stake // p) * p if p else 0
        if value <= 0:
            skipped.append((r["السهم"], f"المبلغ مش مكفّي سهم واحد بـ {p:.2f}"))
            continue
        if s.get("style") == "careful":
            if not r.get("⭐"):
                skipped.append((r["السهم"], f"فرصته {float(r['الاحتمالية']):.0%} — أقل من 40%"))
                continue
        elif pd.notna(r.get("الربح المتوقع %")):
            e = exp_for_size(float(r["الربح المتوقع %"]), value, trader)
            if e <= MIN_EDGE:
                skipped.append((r["السهم"], f"الربح المتوقع بعد الرسوم {e:+.2f}% — مش مغطّي"))
                continue
        return {"busy": None, "pick": r, "skipped": skipped}
    return {"busy": None, "pick": None, "skipped": skipped}


# ───────────── رسوم ثاندر الحقيقية حسب مبلغ الصفقة (support.thndr.app — أغسطس 2026) ─────────────
# على كل أمر (شراء أو بيع): عمولة ثاندر 2 ج + 0.1% · البورصة 0.01% · المقاصة 0.01% · حماية المستثمر 0.005%
# · الدمغة 0.05% (لو البيع في يوم تاني) · الرقابة المالية 0.005% بحد أدنى 1 ج.  مع اشتراك Thndr Trader العمولة بترجع.
def side_fee(value: float, trader: bool = False) -> float:
    if value <= 0:
        return 0.0
    return (0.0 if trader else 2.0 + 0.001 * value) + 0.00075 * value + max(1.0, 0.00005 * value)


def affordable_qty(cash: float, limit_price: float, trader: bool = False) -> int:
    """أكبر كمية تقدر تشتريها بأمر محدد عند limit_price والفلوس تكفي السعر + رسوم الشراء (وإلا ثاندر يرفض الأمر)."""
    if limit_price <= 0 or cash <= 0:
        return 0
    q = int(cash // limit_price)
    while q > 0 and q * limit_price + side_fee(q * limit_price, trader) > cash:
        q -= 1
    return q


def round_trip_cost_pct(value: float, trader: bool = False) -> float:
    """تكلفة الصفقة كاملة (شراء + بيع) كنسبة من المبلغ. صفقات صغيرة → النسبة أعلى بسبب الجنيهات الثابتة."""
    return 2 * side_fee(value, trader) / value * 100 if value > 0 else config.COST_PCT


def exp_for_size(exp_pct: float, value: float, trader: bool = False) -> float:
    """الربح المتوقع محسوب في الموديل بعد تكلفة ثابتة COST_PCT — نعدّله لتكلفة صفقتك الحقيقية."""
    return exp_pct + config.COST_PCT - round_trip_cost_pct(value, trader)


# ───────────── السيولة: هل مبلغك صغير بالنسبة لتداول السهم؟ ─────────────
def liquidity_note(order_value: float, value20: float) -> str:
    """value20 = متوسط قيمة التداول اليومي (ج). أمر كبير على سهم خفيف → هتشتري أغلى وتبيع أرخص من السعر المعروض."""
    if not value20 or value20 <= 0 or order_value <= 0:
        return ""
    share = order_value / value20 * 100
    if share >= 3:
        return f"🚱 مبلغك {share:.1f}% من تداول السهم اليومي — كبير؛ قسّم الأمر أو قلّل المبلغ"
    if share >= 1:
        return f"💧 مبلغك {share:.1f}% من تداول السهم اليومي — استخدم أمر محدد السعر (Limit) مش سعر السوق"
    return ""


# ───────────── القطاعات: متحطش كل فلوسك في قطاع واحد ─────────────
SECTOR_AR = {"Real Estate Development": "عقارات", "Homebuilding": "عقارات", "Regional Banks": "بنوك", "Major Banks": "بنوك",
             "Investment Banks/Brokers": "خدمات مالية", "Investment Managers": "خدمات مالية",
             "Financial Conglomerates": "خدمات مالية", "Finance/Rental/Leasing": "خدمات مالية",
             "Process Industries": "صناعات تحويلية (أسمدة/كيماويات/غذاء)", "Health Technology": "أدوية",
             "Consumer Non-Durables": "سلع استهلاكية", "Non-Energy Minerals": "أسمنت ومعادن",
             "Industrial Services": "مقاولات", "Producer Manufacturing": "صناعات هندسية",
             "Distribution Services": "توزيع", "Technology Services": "تكنولوجيا", "Consumer Services": "خدمات وتعليم",
             "Communications": "اتصالات", "Utilities": "طاقة ومرافق", "Consumer Durables": "سلع معمرة",
             "Transportation": "نقل", "Commercial Services": "خدمات تجارية", "Retail Trade": "تجارة",
             "Electronic Technology": "إلكترونيات", "Energy Minerals": "بترول", "Miscellaneous": "صناديق",
             "Health Services": "مستشفيات"}


def sector_groups() -> dict[str, str]:
    """قطاع كل سهم بالعربي. Finance واسع جدًا (بنوك + عقارات) فبنستخدم الصناعة جواه."""
    import json as _j
    out = {}
    try:
        for x in _j.loads(data.UNIVERSE_PATH.read_text(encoding="utf-8"))["stocks"]:
            key = x.get("industry") if x.get("sector") == "Finance" or x.get("sector") == "Consumer Durables" else x.get("sector")
            out[x["symbol"]] = SECTOR_AR.get(key, SECTOR_AR.get(x.get("sector"), key or "تاني"))
    except (OSError, ValueError, KeyError):
        pass
    return out


def concentration(picks: list[str], snap: pd.DataFrame) -> dict | None:
    """لو سهمين أو أكتر من الترشيحات في نفس القطاع: تنبيه + أقرب بديل مرشّح من قطاع تاني."""
    g = sector_groups()
    secs = [g.get(s, "تاني") for s in picks]
    dup = next((x for x in set(secs) if secs.count(x) >= 2 and x != "تاني"), None)
    if not dup:
        return None
    alt = None
    rest = snap[snap["الحكم"].str.contains("صالح|راقب") & ~snap["السهم"].isin(picks)].sort_values("الترتيب")
    for s in rest["السهم"]:
        if g.get(s, "تاني") not in secs:
            alt = s
            break
    same = [p for p, x in zip(picks, secs) if x == dup]
    return {"sector": dup, "same": same, "alt": alt}


# ───────────── سعر التنفيذ: اشتريت بكام مقارنة بسعر الترشيح؟ ─────────────
def slippage(trades: list[dict] | None = None) -> dict:
    """لكل صفقة اتسجلت في يوم ترشيح لنفس السهم: (سعر الشراء ÷ سعر الساعة 2:00) − 1."""
    from . import journal, portfolio
    picks = {(r["date"], r["symbol"]): r["price_2pm"] for r in journal.load()}
    rows = []
    for t in trades if trades is not None else portfolio.load():
        p0 = picks.get((t["entry_date"], t["symbol"]))
        if p0:
            rows.append({"symbol": t["symbol"], "date": t["entry_date"], "pick": p0, "paid": t["entry_price"],
                         "slip": (t["entry_price"] / p0 - 1) * 100})
    if not rows:
        return {"n": 0, "avg": None, "rows": []}
    avg = float(np.mean([r["slip"] for r in rows]))
    return {"n": len(rows), "avg": avg, "rows": rows}


# ───────────── لقطة سريعة للبوت (العامل بيكتبها كل ربع ساعة، البوت بيقراها في ثانية) ─────────────
SNAP_PATH = config.DATA_DIR / "snapshot.pkl"


def save_snapshot(snap: pd.DataFrame, raw: pd.DataFrame, state: dict, fresh: dict):
    import pickle
    keep = {s: d.iloc[-120:] for s, d in state["clean"].items()}       # آخر 120 جلسة تكفي لمتابعة الصفقات
    obj = {"snap": snap, "attrs": dict(snap.attrs), "raw": raw, "clean": keep, "fresh": fresh,
           "regime": market_regime(raw), "saved": pd.Timestamp.now(tz=config.TZ)}
    tmp = SNAP_PATH.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(obj))
    tmp.replace(SNAP_PATH)


def load_snapshot() -> dict | None:
    import pickle
    try:
        obj = pickle.loads(SNAP_PATH.read_bytes())
        obj["snap"].attrs = obj["attrs"]
        return obj
    except (OSError, pickle.UnpicklingError, EOFError, KeyError):
        return None


# ───────────── البرنامج بيتعلّم من نتايجه الحقيقية ─────────────
LEARN_PATH = config.DATA_DIR / "live_learning.json"
LEARN_MIN = 100          # أقل عدد صفقات على الورق خلصت قبل ما نعدّل أي حاجة (أقل من كده = حظ)


def live_learning(j: pd.DataFrame | None = None, clean: dict | None = None) -> dict:
    """بيقارن توقعات البرنامج باللي حصل فعلًا في المحفظة الوهمية:
    • الاحتمالية: لو قال 30% والحقيقي 20% → بيقلّل ثقته (معامل ضرب)
    • الربح المتوقع: لو بيبالغ بـ 0.5% في المتوسط → بيطرح الفرق
    التعديل بيكبر تدريجيًا مع عدد الصفقات (n ÷ (n + 200)) ومحدود — عشان كام صفقة محظوظة/منحوسة متغيّرش كل حاجة."""
    from . import journal
    if j is None:
        j = journal.evaluate(clean or {})
    out = {"n": 0, "active": False, "prob_factor": 1.0, "exp_shift": 0.0, "min": LEARN_MIN,
           "pred_prob": None, "real_hit": None, "pred_exp": None, "real_net": None}
    if j is None or j.empty:
        return out
    h = j[j["hit"].notna()]
    out["n"] = len(h)
    if len(h):
        out.update(pred_prob=float(h["prob"].mean()), real_hit=float(h["hit"].mean()))
    e = j[j["net"].notna() & pd.to_numeric(j["exp"], errors="coerce").notna()] if "exp" in j else j.iloc[0:0]
    if len(e):
        out.update(pred_exp=float(e["exp"].mean()), real_net=float(e["net"].mean()))
    if len(h) >= LEARN_MIN:
        w = len(h) / (len(h) + 200)
        raw = out["real_hit"] / max(out["pred_prob"], 1e-6)
        out["prob_factor"] = float(np.clip(1 + (raw - 1) * w, 0.6, 1.25))
        if len(e) >= LEARN_MIN:
            out["exp_shift"] = float(np.clip((out["real_net"] - out["pred_exp"]) * w, -1.0, 1.0))
        out["active"] = True
    return out


def save_learning(clean: dict) -> dict:
    res = live_learning(clean=clean)
    res["updated"] = str(pd.Timestamp.now(tz=config.TZ))[:16]
    tmp = LEARN_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(LEARN_PATH)
    return res


def load_learning() -> dict:
    try:
        return json.loads(LEARN_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"active": False, "prob_factor": 1.0, "exp_shift": 0.0, "n": 0, "min": LEARN_MIN}


def apply_learning(snap: pd.DataFrame) -> pd.DataFrame:
    """بيطبّق التصحيح على الترتيب الحالي (الترتيب نفسه مش بيتغيّر — بس الثقة والربح المتوقع و⭐)."""
    L = load_learning()
    if not L.get("active"):
        return snap
    snap = snap.copy()
    snap["_prob_raw"] = snap["الاحتمالية"]               # السجل بيحفظ الخام — عشان التعلّم ميقيسش نفسه على نفسه
    if "الربح المتوقع %" in snap:
        snap["_exp_raw"] = snap["الربح المتوقع %"]
    snap["الاحتمالية"] = (snap["الاحتمالية"] * L["prob_factor"]).clip(0, 0.95)
    snap["⭐"] = snap["الاحتمالية"] >= STRONG_PROB
    if "الربح المتوقع %" in snap:
        snap["الربح المتوقع %"] = snap["الربح المتوقع %"] + L["exp_shift"]
        snap["ربح السهم ج"] = snap["السعر"] * snap["الربح المتوقع %"] / 100
    return snap


def _plan_expectation() -> tuple[float, float] | None:
    """متوسط الصفقة وكسبانة كام % في الاختبار — بخطة الخروج الحالية (research/exit_robustness.py)."""
    try:
        rep = json.loads((config.MODEL_DIR / "exit_robustness_report.json").read_text(encoding="utf-8"))
        plan = (forecast.load() or {}).get("exit_plan", {})
        row = next(r for r in rep["all"] if r["name"] == plan.get("name"))
        return row["win"], row["avg"]
    except (OSError, ValueError, StopIteration, KeyError):
        return None


# ───────────── متابعة الأداء الحقيقي (فترة التجربة + إنذار لو الموديل بيضعف) ─────────────
def live_health(clean: dict, swing_rep: dict) -> dict:
    """يقارن الترشيحات الحقيقية المسجلة بنتايج الاختبار التاريخي (بنفس خطة الخروج)."""
    from . import journal
    j = journal.evaluate(clean)
    done = j[j["status"] != "⏳ لسه"] if len(j) else j
    top3 = [t for t in swing_rep.get("rank_tiers", []) if t["tier"] in ("1", "2-3")]
    exp_win = (sum(t["win_rate"] * t["n"] for t in top3) / sum(t["n"] for t in top3)) if top3 else 0.47
    exp_net = (sum(t["avg_net_ret"] * t["n"] for t in top3) / sum(t["n"] for t in top3)) if top3 else 0.9
    pe = _plan_expectation()
    if pe:
        exp_win, exp_net = pe
    out = {"n": len(done), "pending": int((j["status"] == "⏳ لسه").sum()) if len(j) else 0,
           "first": str(j["date"].min()) if len(j) else None, "exp_win": exp_win, "exp_net": exp_net,
           "win": None, "net": None, "verdict": "مفيش ترشيحات خلصت لسه", "level": "wait"}
    d3 = done[done["rank"] <= 3] if len(done) else done
    if len(d3):
        win, net = float((d3["net"] > 0).mean()), float(d3["net"].mean())
        out.update(win=win, net=net, n3=len(d3))
        if len(d3) < 30:
            out.update(verdict=f"{len(d3)} صفقة خلصت من أعلى 3 — لسه بدري نحكم (محتاجين 30 على الأقل)", level="wait")
        elif net >= exp_net - 1.0 and win >= exp_win - 0.10:
            out.update(verdict="الأداء الحقيقي قريب من الاختبار ✅ — البرنامج ماشي زي ما هو متوقع", level="ok")
        elif net >= 0:
            out.update(verdict="الأداء الحقيقي أضعف من الاختبار بس لسه كسبان — قلّل المبالغ وراقب", level="warn")
        else:
            out.update(verdict="الأداء الحقيقي خسران وأقل بكتير من الاختبار 🛑 — وقّف الفلوس الحقيقية لحد ما نراجع",
                       level="bad")
    return out
