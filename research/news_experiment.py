"""هل الأخبار بتحسّن التوقع؟ اختبار أمين: نفس البيانات، نفس الفترات (Walk-Forward)، نفس الموديل —
الفرق الوحيد إن النسخة التانية بتشوف مؤشرات الأخبار كمان.

    python -m research.news_experiment
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import train  # noqa: E402
from egx_trader import config, model, news, features as F  # noqa: E402

c = config.SWING
clean, m15, idx_d, idx_15, ctx = train.load_everything(update=False)
idx_clean = F.clean_daily(idx_d, ctx["idx_1h"])
panel = F.daily_panel_asof(clean, ctx["hourly"], idx_clean, ctx["idx_1h"])
ds = model.build_swing_dataset(clean, panel, c["target_pct"], c["stop_pct"], c["horizon"],
                               min_value_mn=c["min_value_mn"], entry_mode=c["entry_mode"], since=c["since"])
ds = news.add_to_panel(ds, date_col="date")
cov = ds.groupby("symbol")["news_days_since"].apply(lambda s: (s < 365).mean())
print(f"عينات {len(ds):,} | أسهم ليها أخبار: {(cov > 0).sum()}/{len(cov)} | "
      f"أيام فيها خبر في آخر 5 أيام: {(ds['news_5d'] > 0).mean():.1%}")

# ── نظرة أولى: الأيام اللي فيها أخبار نتيجتها مختلفة؟ (من غير موديل) ──
cost = config.COST_PCT
print("\nنظرة أولى (كل البيانات):")
for name, m in [("مفيش خبر 5 أيام", ds["news_5d"] == 0), ("فيه خبر", ds["news_5d"] > 0),
                ("أخبار أكتر من المعتاد (surge≥2)", ds["news_surge"] >= 2),
                ("خبر أرباح", ds["ev_earn5"] > 0), ("خبر توزيعات", ds["ev_div5"] > 0),
                ("خبر أسهم مجانية/تجزئة", ds["ev_bonus5"] > 0), ("خبر صفقة/عقد", ds["ev_deal5"] > 0),
                ("خبر سلبي", ds["ev_bad5"] > 0), ("نبرة إيجابية", ds["news_tone5"] > 0), ("نبرة سلبية", ds["news_tone5"] < 0)]:
    g = ds[m]
    if len(g) >= 50:
        print(f"  {name:32s} n={len(g):6,} | وصل الهدف {g['label'].mean():.1%} | صافي {(g['trade_ret'] - cost).mean():+.2f}%")


def run(feats, label):
    params = {**model.DEFAULT_PARAMS, **config.SWING_PARAMS}
    oof = model.walk_forward(ds, feats, 6, 0.6, params, log=lambda *_: None, n_seeds=c["n_seeds"])
    oof, _ = model.calibrate_oof(oof)
    rep = model.summarize(oof, cost, "date")
    p1 = rep["portfolio"]["top1"]
    t1 = rep["rank_tiers"][0]
    out = {"AUC": round(rep["auc"], 4), "folds": [round(f["auc"], 3) for f in rep["folds"]],
           "rank1_win": round(t1["win_rate"], 3), "rank1_net": round(t1["avg_net_ret"], 3),
           "top3_net": round(rep["rank_tiers"][1]["avg_net_ret"], 3),
           "cagr": round(p1["cagr"], 1), "max_dd": round(p1["max_dd"], 1), "yearly": {k: round(v, 1) for k, v in p1["yearly"].items()}}
    print(f"\n[{label}]", json.dumps(out, ensure_ascii=False))
    return out, oof


base, oof_b = run(F.DAILY_FEATURES, "الموديل الحالي")
with_news, oof_n = run(F.DAILY_FEATURES + news.NEWS_FEATURES, "الموديل + الأخبار")

# ثبات: كام فترة الأخبار كسبت فيها؟
wins = sum(n > b for n, b in zip(with_news["folds"], base["folds"]))
print(f"\nالأخبار حسّنت AUC في {wins}/{len(base['folds'])} فترات | "
      f"AUC {base['AUC']} → {with_news['AUC']} | السهم رقم 1: {base['rank1_net']:+.2f}% → {with_news['rank1_net']:+.2f}% | "
      f"سنوي {base['cagr']}% → {with_news['cagr']}%")
json.dump({"base": base, "news": with_news, "fold_wins": wins},
          open(config.DATA_DIR / "news_experiment.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
