"""توقعات لكل سهم: «هيوصل لحد فين» و«ممكن ينزل لحد فين» و«الربح المتوقع للسهم الواحد» + تصنيف المخاطرة + خطة الخروج.

كلها بموديلات LightGBM اتدربت على نفس مؤشرات الساعة 2:00، واتقاست بأمانة على فترات مشافتهاش (Walk-Forward):
  up50   = أعلى سعر في الـ 6 جلسات الجاية — التوقع الوسط (نص المرات بيعدّيه)
  up80   = أعلى سعر — السيناريو الكويس (2 من كل 10 مرات بيعدّيه)
  down20 = أقل سعر — السيناريو الوحش (2 من كل 10 مرات بينزل تحته)
  exp    = متوسط صافي ربح الصفقة بخطة البرنامج (هدف/وقف/مدة) بعد العمولة
"""
from __future__ import annotations

import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config

PATH = config.MODEL_DIR / "forecast.pkl"
QUANTS = {"up50": ("up", 0.5), "up80": ("up", 0.8), "down20": ("down", 0.2)}
PARAMS = dict(num_leaves=31, min_child_samples=300, n_estimators=400, learning_rate=0.03,
              colsample_bytree=0.7, reg_lambda=20.0, verbose=-1)


def targets(d: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """أعلى/أقل سعر في الـ horizon جلسة اللي بعد يوم الشراء (الشراء على سعر آخر الجلسة)."""
    entry = d["last"] if "last" in d else d["close"]
    hi = pd.concat([d["high"].shift(-k) for k in range(1, horizon + 1)], axis=1)
    lo = pd.concat([d["low"].shift(-k) for k in range(1, horizon + 1)], axis=1)
    out = pd.DataFrame({"up": (hi.max(axis=1) / entry - 1) * 100, "down": (lo.min(axis=1) / entry - 1) * 100},
                       index=d.index)
    full = hi.notna().all(axis=1)
    jump = pd.concat([(d["open"].shift(-k) / d["close"].shift(-k + 1) - 1).abs() for k in range(1, horizon + 1)], axis=1)
    bad = ~full | (jump.max(axis=1) > 0.2) | (out["up"] > 80) | (out["down"] < -60)   # إجراءات شركات / بيانات ناقصة
    return out[~bad]


def attach_targets(ds: pd.DataFrame, clean: dict, horizon: int) -> pd.DataFrame:
    parts = []
    for sym, d in clean.items():
        t = targets(d, horizon)
        t["symbol"] = sym
        parts.append(t)
    tg = pd.concat(parts)
    tg.index.name = "date"
    return ds.merge(tg.reset_index(), on=["date", "symbol"], how="inner")


def _fit(X, y, alpha=None):
    p = dict(PARAMS, objective="quantile", alpha=alpha) if alpha else dict(PARAMS, objective="regression")
    return lgb.LGBMRegressor(**p).fit(X, y)


def _pinball(y, q, a):
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def walk_forward(ds: pd.DataFrame, feats: list[str], n_folds: int = 6, test_frac: float = 0.6, log=print) -> pd.DataFrame:
    days = np.array(sorted(ds["date"].unique()))
    edges = np.linspace(int(len(days) * (1 - test_frac)), len(days), n_folds + 1).astype(int)
    oof = []
    for i in range(n_folds):
        d0, d1 = days[edges[i]], days[min(edges[i + 1], len(days)) - 1]
        tr, te = ds[ds["date"] < d0], ds[(ds["date"] >= d0) & (ds["date"] <= d1)]
        if te.empty:
            continue
        part = te[["date", "symbol", "up", "down", "trade_ret", "label", "close", "atr_pct"]].copy()
        for k, (col, a) in QUANTS.items():
            part[k] = _fit(tr[feats], tr[col], a).predict(te[feats])
            part[k + "_naive"] = tr[col].quantile(a)
        part["exp"] = _fit(tr[feats], tr["trade_ret"] - config.COST_PCT).predict(te[feats])
        part["fold"] = i
        oof.append(part)
        log(f"  فترة {i + 1}/{n_folds}: {pd.Timestamp(d0).date()} → {pd.Timestamp(d1).date()}")
    return pd.concat(oof)


def evaluate(oof: pd.DataFrame) -> dict:
    rep = {"quantiles": {}}
    for k, (col, a) in QUANTS.items():
        cover = float((oof[col] <= oof[k]).mean())
        pb, pb0 = _pinball(oof[col], oof[k], a), _pinball(oof[col], oof[k + "_naive"], a)
        rep["quantiles"][k] = {"target_cover": a, "actual_cover": cover, "pinball": pb, "pinball_naive": pb0,
                               "skill": 1 - pb / pb0}
    net = oof["trade_ret"] - config.COST_PCT
    oof = oof.assign(net=net)
    rep["exp_corr"] = float(np.corrcoef(oof["exp"], net)[0, 1])
    dec = pd.qcut(oof["exp"].rank(method="first"), 10, labels=False)
    rep["exp_deciles"] = [{"decile": int(d) + 1, "pred": float(g["exp"].mean()), "actual": float(g["net"].mean()),
                           "win": float((g["net"] > 0).mean()), "n": len(g)} for d, g in oof.groupby(dec)]
    return rep


def risk_thresholds(oof: pd.DataFrame) -> dict:
    """حدود التصنيف من توزيع التوقعات نفسها (أعلى 25% صعود متوقع / أعمق 25% نزول متوقع)."""
    return {"hi_up": float(oof["up80"].quantile(0.75)), "deep_down": float(oof["down20"].quantile(0.25)),
            "calm_down": float(oof["down20"].quantile(0.60))}


def classify(up80: float, down20: float, th: dict) -> tuple[str, str]:
    """(التصنيف، الشرح)"""
    big_up, deep = up80 >= th["hi_up"], down20 <= th["deep_down"]
    if big_up and deep:
        return "🔥 مخاطرة عالية · ربح عالي", "السهم بيتحرك جامد في الاتجاهين — ممكن يكسب كتير وممكن يضرب الوقف بسرعة. دخول بمبلغ أصغر."
    if deep:
        return "⚠️ مخاطرة من غير ربح يستاهل", "النزول المتوقع عميق والصعود مش كبير — الأحسن تبعد."
    if big_up:
        return "🚀 صعود قوي محتمل", "فرصة صعود كبيرة والنزول المتوقع مش عميق."
    if down20 >= th["calm_down"]:
        return "🛡️ هادي", "حركته هادية — المكسب غالبًا صغير بس المخاطرة أقل."
    return "⚖️ متوسط", "مخاطرة ومكسب في المعدل الطبيعي."


def class_stats(oof: pd.DataFrame, th: dict) -> dict:
    lab = [classify(u, d, th)[0] for u, d in zip(oof["up80"], oof["down20"])]
    g = oof.assign(cls=lab, net=oof["trade_ret"] - config.COST_PCT).groupby("cls")
    return {k: {"n": len(v), "win": float((v["net"] > 0).mean()), "avg_net": float(v["net"].mean()),
                "hit_target": float(v["label"].mean()), "avg_up": float(v["up"].mean()), "avg_down": float(v["down"].mean())}
            for k, v in g}


# ───────────── خطط الخروج: مقارنة على التاريخ ─────────────
def simulate_exit(d: pd.DataFrame, i: int, rule: dict, horizon: int, atr_pct: float) -> tuple[float, int]:
    """صفقة واحدة على شموع يومية. الشراء على إقفال يوم i. بيرجّع (الربح % قبل التكلفة، عدد الجلسات)."""
    entry = float(d["last"].iloc[i] if "last" in d else d["close"].iloc[i])
    tp = entry * (1 + rule["target"] / 100)
    sl = entry * (1 - rule["stop"] / 100)
    peak = entry
    for k in range(1, horizon + 1):
        if i + k >= len(d):
            return np.nan, k
        o, h, l, c = (float(d[x].iloc[i + k]) for x in ("open", "high", "low", "close"))
        if o <= sl:                                   # فتح تحت الوقف
            return (o / entry - 1) * 100, k
        if l <= sl:                                   # تحفّظ: الوقف قبل الهدف لو الاتنين في نفس اليوم
            return (sl / entry - 1) * 100, k
        if h >= tp:
            return (tp / entry - 1) * 100, k
        peak = max(peak, h)
        gain = (peak / entry - 1) * 100
        if rule.get("be_at") and gain >= rule["be_at"]:          # تأمين: الوقف يطلع لسعر الدخول + العمولة
            sl = max(sl, entry * (1 + config.COST_PCT / 100))
        if rule.get("trail_at") and gain >= rule["trail_at"]:    # وقف متحرك تحت أعلى سعر
            sl = max(sl, peak * (1 - rule["trail_atr"] * atr_pct / 100))
        if rule.get("cut_day") and k == rule["cut_day"] and c < entry * (1 + rule.get("cut_min", 0) / 100):
            return (c / entry - 1) * 100, k                       # مفيش تقدم بعد كام يوم → اخرج بدري
    return (float(d["close"].iloc[i + horizon]) / entry - 1) * 100, horizon


EXIT_RULES = {
    "الخطة الحالية (هدف 7% · وقف 3.5% · 6 جلسات)": {"target": 7, "stop": 3.5},
    "تأمين بعد +3.5% (الوقف يطلع لسعر الدخول)": {"target": 7, "stop": 3.5, "be_at": 3.5},
    "وقف متحرك بعد +4% (تحت أعلى سعر بـ 1 ATR)": {"target": 7, "stop": 3.5, "trail_at": 4, "trail_atr": 1.0},
    "اخرج بدري لو خسران بعد 3 جلسات": {"target": 7, "stop": 3.5, "cut_day": 3, "cut_min": 0},
    "هدف أبعد 10% + تأمين بعد +4%": {"target": 10, "stop": 3.5, "be_at": 4},
    "هدف أبعد 10% + وقف متحرك بعد +5%": {"target": 10, "stop": 3.5, "trail_at": 5, "trail_atr": 1.0},
}


def compare_exits(picks: pd.DataFrame, clean: dict, horizon: int) -> list[dict]:
    """picks: date, symbol, atr_pct (ترشيحات الموديل التاريخية — من فترات مشافهاش)."""
    pos = {s: pd.Series(np.arange(len(d)), index=d.index) for s, d in clean.items()}
    rows = []
    for name, rule in EXIT_RULES.items():
        rets, held = [], []
        for _, p in picks.iterrows():
            d = clean.get(p["symbol"])
            if d is None or p["date"] not in pos[p["symbol"]].index:
                continue
            r, k = simulate_exit(d, int(pos[p["symbol"]][p["date"]]), rule, horizon, float(p["atr_pct"]))
            if not np.isnan(r):
                rets.append(r - config.COST_PCT)
                held.append(k)
        r = np.array(rets)
        yearly = pd.Series(r, index=pd.to_datetime(picks["date"].iloc[:len(r)]).dt.year.values).groupby(level=0).mean() if len(r) else pd.Series()
        rows.append({"name": name, "rule": rule, "n": len(r), "avg_net": float(r.mean()), "win": float((r > 0).mean()),
                     "median": float(np.median(r)), "worst10": float(np.percentile(r, 10)), "days": float(np.mean(held)),
                     "per_day": float(r.mean() / np.mean(held)), "yearly": {int(k): float(v) for k, v in yearly.items()}})
    return rows


# ───────────── الإنتاج ─────────────
def train_final(ds: pd.DataFrame, feats: list[str]) -> dict:
    models = {k: _fit(ds[feats], ds[col], a) for k, (col, a) in QUANTS.items()}
    models["exp"] = _fit(ds[feats], ds["trade_ret"] - config.COST_PCT)
    return models


def save(bundle: dict):
    tmp = PATH.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(bundle))
    tmp.replace(PATH)


def load() -> dict | None:
    try:
        return pickle.loads(PATH.read_bytes())
    except (OSError, pickle.UnpicklingError, EOFError):
        return None


def predict(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    feats = bundle["features"]
    out = pd.DataFrame(index=X.index)
    for k in ("up50", "up80", "down20", "exp"):
        out[k] = bundle["models"][k].predict(X[feats].astype(float))
    out["up80"] = np.maximum(out["up80"], out["up50"])     # الترتيب المنطقي للتوقعات
    out["down20"] = np.minimum(out["down20"], 0)
    cal = bundle.get("exp_cal")
    if cal:   # الموديل بيبالغ في الربح → نحوّله للي حصل فعلًا تاريخيًا في نفس مستوى التوقع
        out["exp"] = np.interp(out["exp"], cal["pred"], cal["actual"])
    cls = [classify(u, d, bundle["thresholds"]) for u, d in zip(out["up80"], out["down20"])]
    out["risk"] = [c[0] for c in cls]
    out["risk_why"] = [c[1] for c in cls]
    return out


def exit_advice(entry: float, price: float, peak: float, days: int, atr_pct: float, plan: dict) -> dict:
    """الوقف المتحدّث لصفقة مفتوحة حسب خطة الخروج اللي اتختارت (بيتحسب كل يوم)."""
    stop = entry * (1 - plan["stop"] / 100)
    target = entry * (1 + plan["target"] / 100)
    gain_peak = (peak / entry - 1) * 100
    notes = []
    if plan.get("be_at") and gain_peak >= plan["be_at"]:
        stop = max(stop, entry * (1 + config.COST_PCT / 100))
        notes.append(f"السهم وصل +{plan['be_at']:g}% قبل كده → الوقف طلع لسعر الدخول (مبقتش هتخسر).")
    if plan.get("trail_at") and gain_peak >= plan["trail_at"]:
        stop = max(stop, peak * (1 - plan["trail_atr"] * atr_pct / 100))
        notes.append("وقف متحرك تحت أعلى سعر وصله السهم — بيحمي المكسب.")
    if plan.get("cut_day") and days >= plan["cut_day"] and price < entry * (1 + plan.get("cut_min", 0) / 100):
        notes.append(f"عدّى {plan['cut_day']} جلسات ولسه خسران → الأحسن تخرج بدري.")
    return {"stop": stop, "target": target, "notes": notes}
