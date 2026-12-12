"""فلتر حالة السوق: هل في أيام الأحسن فيها «متشتريش»؟ اختبار أمين على ترشيحات الموديل (أعلى 3 كل يوم)
من فترات مشافهاش. القاعدة تتقبل بس لو حسّنت متوسط الصفقة من غير ما تضيّع جزء كبير من المكسب الكلي،
وكانت أحسن في أغلب السنين.

    python research/regime_experiment.py
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import train  # noqa: E402
from egx_trader import config, model, features as F  # noqa: E402

c = config.SWING
clean, m15, idx_d, idx_15, ctx = train.load_everything(update=False)
idx_clean = F.clean_daily(idx_d, ctx["idx_1h"])
panel = F.daily_panel_asof(clean, ctx["hourly"], idx_clean, ctx["idx_1h"])
ds = model.build_swing_dataset(clean, panel, c["target_pct"], c["stop_pct"], c["horizon"],
                               min_value_mn=c["min_value_mn"], entry_mode=c["entry_mode"], since=c["since"])
oof = model.walk_forward(ds, F.DAILY_FEATURES, 6, 0.6, {**model.DEFAULT_PARAMS, **config.SWING_PARAMS}, n_seeds=1,
                         log=lambda m: None)
oof["rank"] = oof.groupby("date")["raw"].rank(ascending=False, method="first")
cols = ["date", "symbol", "idx_dist_ma50", "idx_ret5", "idx_ret20", "idx_ret1", "xs_breadth"]
picks = oof[oof["rank"] <= 3].merge(ds[cols], on=["date", "symbol"])
picks["net"] = picks["trade_ret"] - config.COST_PCT
picks["year"] = pd.to_datetime(picks["date"]).dt.year
day = picks.groupby("date").first()   # حالة السوق نفسها لكل الأسهم في اليوم

RULES = {
    "من غير فلتر": lambda d: np.ones(len(d), bool),
    "المؤشر فوق متوسط 50": lambda d: d["idx_dist_ma50"] > 0,
    "المؤشر الشهر ده مش نازل": lambda d: d["idx_ret20"] > 0,
    "المؤشر الأسبوع ده مش نازل أكتر من 2%": lambda d: d["idx_ret5"] > -2,
    "أكتر من 40% من الأسهم خضرا": lambda d: d["xs_breadth"] > 0.4,
    "أكتر من 30% من الأسهم خضرا": lambda d: d["xs_breadth"] > 0.3,
    "المؤشر النهارده مش نازل أكتر من 1.5%": lambda d: d["idx_ret1"] > -1.5,
    "فوق متوسط 50 أو الشهر طالع": lambda d: (d["idx_dist_ma50"] > 0) | (d["idx_ret20"] > 0),
}
base = picks["net"]
rows = []
print(f"ترشيحات: {len(picks):,} صفقة على {picks['date'].nunique()} يوم\n")
for name, f in RULES.items():
    keep_days = set(day.index[np.asarray(f(day))])
    k = picks[picks["date"].isin(keep_days)]
    yr = k.groupby("year")["net"].mean()
    yr0 = picks.groupby("year")["net"].mean()
    better_years = int(sum(yr.get(y, -9) >= yr0[y] for y in yr0.index))
    rows.append({"rule": name, "days_kept": len(keep_days) / picks["date"].nunique(), "n": len(k),
                 "avg_net": float(k["net"].mean()), "win": float((k["net"] > 0).mean()), "total": float(k["net"].sum()),
                 "total_share": float(k["net"].sum() / base.sum()), "better_years": better_years, "years": len(yr0),
                 "yearly": {int(y): float(v) for y, v in yr.items()}})
    r = rows[-1]
    print(f"{name:40s} أيام شغالة {r['days_kept']:.0%} | صفقات {r['n']:5,} | متوسط {r['avg_net']:+.2f}% | كسبان {r['win']:.0%} | "
          f"مجموع المكسب {r['total_share']:.0%} من الأصلي | أحسن في {better_years}/{len(yr0)} سنين | {r['yearly']}")

b = rows[0]
ok = [r for r in rows[1:] if r["avg_net"] - b["avg_net"] >= 0.15 and r["total_share"] >= 0.9 and r["better_years"] >= r["years"] - 1]
best = max(ok, key=lambda r: r["total"], default=None)
print("\nالقرار:", f"نضيف «{best['rule']}»" if best else "مفيش فلتر بيحسّن بشكل واضح وثابت — مش هنضيف فلتر")
(config.MODEL_DIR / "regime_report.json").write_text(json.dumps({"rules": rows, "chosen": best["rule"] if best else None},
                                                                ensure_ascii=False, indent=1), encoding="utf-8")
