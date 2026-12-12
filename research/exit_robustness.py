"""هل خطة الخروج الحالية «محظوظة»؟ اختبار أمين خارج العينة.

المشكلة: الخطة (هدف 10% + تأمين بعد +4%) اتختارت على نفس الفترة اللي اتقاس عليها أداها → ممكن تكون
أحسن بالصدفة. هنا:
  1) نختار أحسن خطة على 2024 بس (فترة الاختيار)
  2) نشوف أداها على 2025 و2026 (مشافتهمش وقت الاختيار) مقارنة بالخطة الأساسية
  3) «هضبة»: خطط قريبة من المختارة (هدف/تأمين أعلى أو أقل شوية) لازم تكون قريبة منها — لو المختارة قمة
     معزولة يبقى غالبًا صدفة
  4) نفس الكلام على فرص ⭐ بس (اللي بنتاجر بيها في الأسلوب الحذر)

    python research/exit_robustness.py
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import train  # noqa: E402
from egx_trader import config, forecast, model, features as F  # noqa: E402

c = config.SWING
H = c["horizon"]
feats = F.DAILY_FEATURES
print("بيجهّز البيانات...", flush=True)
clean, m15, idx_d, idx_15, ctx = train.load_everything(update=False)
idx_clean = F.clean_daily(idx_d, ctx["idx_1h"])
panel = F.daily_panel_asof(clean, ctx["hourly"], idx_clean, ctx["idx_1h"])
ds = model.build_swing_dataset(clean, panel, c["target_pct"], c["stop_pct"], H,
                               min_value_mn=c["min_value_mn"], entry_mode=c["entry_mode"], since=c["since"])
print("ترتيب الموديل على فترات مشافهاش...", flush=True)
sw = model.walk_forward(ds, feats, 6, 0.6, {**model.DEFAULT_PARAMS, **config.SWING_PARAMS}, n_seeds=1, log=lambda m: None)
sw, _ = model.calibrate_oof(sw)
sw["rank"] = sw.groupby("date")["raw"].rank(ascending=False, method="first")
picks = (sw[sw["rank"] <= 3].merge(ds[["date", "symbol", "atr_pct"]], on=["date", "symbol"])
         .sort_values("date").reset_index(drop=True))
picks["year"] = pd.to_datetime(picks["date"]).dt.year

RULES = dict(forecast.EXIT_RULES)
for tgt in (8, 10, 12):                       # جيران الخطة المختارة (الهضبة)
    for be in (3, 4, 5):
        RULES.setdefault(f"هدف {tgt}% + تأمين بعد +{be}%", {"target": tgt, "stop": 3.5, "be_at": be})
RULES.setdefault("هدف 10% من غير تأمين", {"target": 10, "stop": 3.5})
BASE = "الخطة الحالية (هدف 7% · وقف 3.5% · 6 جلسات)"
CHOSEN = "هدف أبعد 10% + تأمين بعد +4%"

pos = {s: pd.Series(np.arange(len(d)), index=d.index) for s, d in clean.items()}
print(f"ترشيحات: {len(picks):,} ({picks['date'].min():%Y-%m-%d} → {picks['date'].max():%Y-%m-%d})", flush=True)
rets = {}
for name, rule in RULES.items():
    out = []
    for _, p in picks.iterrows():
        d = clean.get(p["symbol"])
        if d is None or p["date"] not in pos[p["symbol"]].index:
            out.append(np.nan)
            continue
        r, _ = forecast.simulate_exit(d, int(pos[p["symbol"]][p["date"]]), rule, H, float(p["atr_pct"]))
        out.append(r - config.COST_PCT if not np.isnan(r) else np.nan)
    rets[name] = np.array(out)


def table(mask, label):
    print(f"\n═══ {label} ═══")
    rows = []
    for name in RULES:
        r = pd.Series(rets[name][mask], index=picks.loc[mask, "year"].values).dropna()
        yr = r.groupby(level=0).mean()
        rows.append({"name": name, "n": len(r), "avg": float(r.mean()), "win": float((r > 0).mean()),
                     "yearly": {int(k): round(float(v), 2) for k, v in yr.items()}})
    rows.sort(key=lambda x: -x["avg"])
    for x in rows:
        mark = " ◀ الحالية" if x["name"] == CHOSEN else (" ◀ الأساسية" if x["name"] == BASE else "")
        print(f"  {x['name']:46s} n={x['n']:5,} | صافي {x['avg']:+.2f}% | كسبان {x['win']:.0%} | {x['yearly']}{mark}")
    return rows


def oos(mask, label):
    """نختار على 2024 بس ونقيس على 2025–2026."""
    sel = mask & (picks["year"] == 2024).to_numpy()
    test = mask & (picks["year"] >= 2025).to_numpy()
    avg = lambda n, m: float(np.nanmean(rets[n][m])) if m.any() else float("nan")
    ranking = sorted(RULES, key=lambda n: -avg(n, sel))
    best = ranking[0]
    test_rank = sorted(RULES, key=lambda n: -avg(n, test))
    res = {"label": label, "n_select": int(sel.sum()), "n_test": int(test.sum()),
           "picked_on_2024": best, "picked_2024": avg(best, sel), "picked_test": avg(best, test),
           "base_test": avg(BASE, test), "chosen_test": avg(CHOSEN, test),
           "chosen_rank_2024": ranking.index(CHOSEN) + 1, "chosen_rank_test": test_rank.index(CHOSEN) + 1,
           "n_rules": len(RULES)}
    print(f"\n── خارج العينة ({label}): اختيار على 2024 ({res['n_select']} صفقة) → قياس على 2025–2026 ({res['n_test']} صفقة)")
    print(f"  اللي كان هيتختار على 2024: «{best}» — على 2025–2026: {res['picked_test']:+.2f}% "
          f"مقابل الأساسية {res['base_test']:+.2f}%")
    print(f"  الخطة الحالية: ترتيبها على 2024 #{res['chosen_rank_2024']} · على 2025–2026 #{res['chosen_rank_test']} "
          f"من {len(RULES)} · صافي {res['chosen_test']:+.2f}%")
    return res


allm = np.ones(len(picks), bool)
star = (picks["prob"] >= 0.40).to_numpy()
rep = {"all": table(allm, "أعلى 3 كل يوم"), "star": table(star, "فرص ⭐ بس (الفرصة ≥ 40%)"),
       "oos_all": oos(allm, "أعلى 3"), "oos_star": oos(star, "⭐ بس")}
(config.MODEL_DIR / "exit_robustness_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
print("\nاتحفظ: models/exit_robustness_report.json")
