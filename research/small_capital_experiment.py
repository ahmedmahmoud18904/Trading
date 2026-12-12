"""وضع المبلغ الصغير: إزاي نتاجر بـ 5–10 آلاف جنيه من غير ما رسوم ثاندر تاكل المكسب؟

محاكاة محفظة حقيقية على فترات الموديل مشافهاش (walk-forward):
  - ترشيحات الموديل (أعلى 3 كل يوم) + الربح المتوقع من موديل التوقعات (كمان من فترات مشافهاش)
  - كل صفقة بخطة الخروج الحالية على الشموع اليومية (الوقف قبل الهدف لو الاتنين في نفس اليوم)
  - رسوم ثاندر الحقيقية حسب مبلغ كل أمر (engine.side_fee) — مش نسبة ثابتة
  - الفلوس بتتراكم (اللي تكسبه بيدخل في الصفقة الجاية)، ومفيش شراء غير لما يبقى فيه مكان فاضي

بنقارن: عدد الأسهم في نفس الوقت (1/2/3) × فلتر الدخول (من غير / ⭐ / الربح المتوقع بعد الرسوم).
القاعدة تتقبل لو أحسن في أغلب السنين ومش بتعتمد على كام صفقة محظوظة.

    python research/small_capital_experiment.py
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import train  # noqa: E402
from egx_trader import config, engine, forecast, model, features as F  # noqa: E402

c = config.SWING
H = c["horizon"]
feats = F.DAILY_FEATURES
print("بيجهّز البيانات...", flush=True)
clean, m15, idx_d, idx_15, ctx = train.load_everything(update=False)
idx_clean = F.clean_daily(idx_d, ctx["idx_1h"])
panel = F.daily_panel_asof(clean, ctx["hourly"], idx_clean, ctx["idx_1h"])
ds = model.build_swing_dataset(clean, panel, c["target_pct"], c["stop_pct"], H,
                               min_value_mn=c["min_value_mn"], entry_mode=c["entry_mode"], since=c["since"])
ds = forecast.attach_targets(ds, clean, H)

print("ترتيب الموديل على فترات مشافهاش...", flush=True)
sw = model.walk_forward(ds, feats, 6, 0.6, {**model.DEFAULT_PARAMS, **config.SWING_PARAMS}, n_seeds=1, log=lambda m: None)
sw, _ = model.calibrate_oof(sw)                 # الاحتمالية: كل فترة بتتعاير بالفترات اللي قبلها بس
sw["rank"] = sw.groupby("date")["raw"].rank(ascending=False, method="first")
print("الربح المتوقع على فترات مشافهاش...", flush=True)
fo = forecast.walk_forward(ds, feats, log=lambda m: None)
# الربح المتوقع الخام بيبالغ في الأعلى — نعايره (زي الإنتاج) بعُشريات الفترات اللي قبلها بس
fo["net"] = fo["trade_ret"] - config.COST_PCT
fo["exp_raw"] = fo["exp"]
for i in sorted(fo["fold"].unique()):
    prev = fo[fo["fold"] < i]
    src = prev if len(prev) > 5000 else fo[fo["fold"] == i]
    dec = pd.qcut(src["exp_raw"].rank(method="first"), 10, labels=False)
    g = src.groupby(dec)
    pred, act = g["exp_raw"].mean().to_numpy(), np.maximum.accumulate(g["net"].mean().to_numpy())
    m = fo["fold"] == i
    fo.loc[m, "exp"] = np.interp(fo.loc[m, "exp_raw"], pred, act)
cand = (sw[sw["rank"] <= 3][["date", "symbol", "prob", "rank"]]
        .merge(fo[["date", "symbol", "exp", "atr_pct"]], on=["date", "symbol"]).sort_values(["date", "rank"]))

plan = (forecast.load() or {}).get("exit_plan") or {"target": c["target_pct"], "stop": c["stop_pct"]}
print(f"خطة الخروج: {plan}", flush=True)
pos = {s: pd.Series(np.arange(len(d)), index=d.index) for s, d in clean.items()}
res = []
for _, p in cand.iterrows():
    d = clean.get(p["symbol"])
    if d is None or p["date"] not in pos[p["symbol"]].index:
        res.append((np.nan, 0, None))
        continue
    i = int(pos[p["symbol"]][p["date"]])
    r, k = forecast.simulate_exit(d, i, plan, H, float(p["atr_pct"]))
    res.append((r, k, d.index[min(i + k, len(d) - 1)]))
cand["ret"], cand["held"], cand["exit_date"] = zip(*res)
cand = cand.dropna(subset=["ret"])
days = sorted(cand["date"].unique())
print(f"ترشيحات: {len(cand):,} على {len(days)} يوم ({pd.Timestamp(days[0]).date()} → {pd.Timestamp(days[-1]).date()})\n")

FILTERS = {
    "من غير فلتر (أعلى سهم متاح)": lambda r, v: True,
    "⭐ بس (الفرصة ≥ 40%)": lambda r, v: r["prob"] >= 0.40,
    "الفرصة ≥ 35%": lambda r, v: r["prob"] >= 0.35,
    "الربح المتوقع بعد الرسوم > 0": lambda r, v: engine.exp_for_size(r["exp"], v) > 0,
    "الربح المتوقع بعد الرسوم > 0.3%": lambda r, v: engine.exp_for_size(r["exp"], v) > 0.3,
}


def simulate(cap0: float, slots: int, flt, rank1_only: bool = False) -> dict:
    cash, open_, trades, curve = cap0, [], [], []
    for day in days:
        # اقفل اللي خلص (الفلوس بترجع يوم البيع نفسه بعد الإقفال)
        for t in [t for t in open_ if t["exit_date"] <= day]:
            cash += t["proceeds"]
            open_.remove(t)
        held = {t["symbol"] for t in open_}
        free = slots - len(open_)
        if free > 0:
            today = cand[cand["date"] == day]
            if rank1_only:
                today = today[today["rank"] == 1]
            for _, r in today.iterrows():
                if free <= 0 or r["symbol"] in held:
                    continue
                v = cash / free
                if v < 200 or not flt(r, v):
                    continue
                buy_fee = engine.side_fee(v)
                gross = (v - buy_fee) * (1 + r["ret"] / 100)
                proceeds = gross - engine.side_fee(gross)
                open_.append({"symbol": r["symbol"], "exit_date": r["exit_date"], "proceeds": proceeds})
                trades.append({"date": day, "net": (proceeds / v - 1) * 100, "value": v})
                cash -= v
                free -= 1
                held.add(r["symbol"])
        curve.append(cash + sum(t["proceeds"] for t in open_))   # تقريب: الصفقات المفتوحة بقيمة خروجها
    eq = pd.Series(curve, index=pd.to_datetime(days))
    tr = pd.DataFrame(trades)
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    yearly = eq.groupby(eq.index.year).last() / eq.groupby(eq.index.year).first() - 1
    dd = (eq / eq.cummax() - 1).min()
    return {"final": float(eq.iloc[-1]), "cagr": float((eq.iloc[-1] / cap0) ** (1 / yrs) - 1) * 100,
            "max_dd": float(dd) * 100, "n": len(tr), "win": float((tr["net"] > 0).mean()) if len(tr) else 0.0,
            "avg_net": float(tr["net"].mean()) if len(tr) else 0.0,
            "avg_value": float(tr["value"].mean()) if len(tr) else 0.0,
            "yearly": {int(y): round(float(v) * 100, 1) for y, v in yearly.items()}}


rows = []
for cap0 in (5_000, 10_000):
    print(f"═══ رأس مال {cap0:,} ج ═══")
    for slots in (1, 2, 3):
        for name, f in FILTERS.items():
            r = simulate(cap0, slots, f)
            r.update(cap=cap0, slots=slots, rule=name)
            rows.append(r)
            print(f"  {slots} سهم | {name:32s} | سنوي {r['cagr']:+6.1f}% | أقصى هبوط {r['max_dd']:6.1f}% | "
                  f"{r['n']:4d} صفقة | كسبان {r['win']:.0%} | صافي/صفقة {r['avg_net']:+.2f}% | "
                  f"متوسط الصفقة {r['avg_value']:,.0f} ج | {r['yearly']}", flush=True)
    r = simulate(cap0, 1, FILTERS["من غير فلتر (أعلى سهم متاح)"], rank1_only=True)
    r.update(cap=cap0, slots=1, rule="السهم رقم 1 بس (لو مشغول نستنى)")
    rows.append(r)
    print(f"  1 سهم | {r['rule']:32s} | سنوي {r['cagr']:+6.1f}% | أقصى هبوط {r['max_dd']:6.1f}% | {r['n']:4d} صفقة | "
          f"كسبان {r['win']:.0%} | صافي/صفقة {r['avg_net']:+.2f}% | {r['yearly']}\n", flush=True)

(config.MODEL_DIR / "small_capital_report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
print("اتحفظ: models/small_capital_report.json")
