"""تحديث البيانات + تدريب الموديلين + تقرير أمين.   python train.py  [--no-update]"""
import sys
import warnings

import numpy as np

from egx_trader import config, data, model, features as F

warnings.filterwarnings("ignore")


def load_everything(update: bool, log=print):
    syms = data.universe()
    if update:
        try:
            syms = data.refresh_universe()
        except Exception as e:
            log(f"مقدرتش أحدّث قائمة الأسهم ({e}) — هكمل بالقديمة")
        for iv in ("1d", "1h", "15m"):  # (الساعة للمؤشر كمان — مطلوبة لقرار 2:00)
            log(f"بيحدّث شموع {iv} لـ {len(syms)} سهم...")
            data.update_many(syms + [config.INDEX_SYMBOL], iv, workers=5)
    daily = data.load_all(syms, "1d")
    hourly = data.load_all(syms, "1h")
    m15 = data.load_all(syms, "15m")
    idx_d = data.load_cached(config.INDEX_SYMBOL, "1d")
    idx_15 = data.load_cached(config.INDEX_SYMBOL, "15m")
    idx_1h = data.load_cached(config.INDEX_SYMBOL, "1h")
    clean = model.clean_all(daily, hourly)
    ctx = {"hourly": hourly, "idx_1h": idx_1h}
    return clean, m15, idx_d, idx_15, ctx


def train_swing(clean, idx_d, ctx, log=print):
    c = config.SWING
    log("بيحسب المؤشرات «زي ما كانت الساعة 2:00» لكل يوم...")
    idx_clean = F.clean_daily(idx_d, ctx["idx_1h"])
    panel = F.daily_panel_asof(clean, ctx["hourly"], idx_clean, ctx["idx_1h"])
    ds = model.build_swing_dataset(clean, panel, c["target_pct"], c["stop_pct"], c["horizon"],
                                   min_value_mn=c["min_value_mn"], entry_mode=c["entry_mode"], since=c["since"])
    meta = {**c, "cost_pct": config.COST_PCT}
    return model.train("swing", ds, F.DAILY_FEATURES, meta, n_folds=6, test_frac=0.6,
                       params=config.SWING_PARAMS, log=log, n_seeds=c["n_seeds"])


def train_intraday(clean, m15, idx_15, idx_d, log=print):
    c = config.INTRADAY
    ds = model.build_intraday_dataset(m15, c["interval"], clean, idx_15, idx_d, c["target_pct"], c["stop_pct"])
    n = ds.groupby("date")["symbol"].nunique()
    ds = ds[ds["date"].isin(n[n >= 50].index)]
    ds = ds[ds["d_log_value20"] >= np.log1p(c["min_value_mn"] * 1e6)]
    meta = {**c, "cost_pct": config.COST_PCT}
    return model.train("intraday", ds, F.INTRADAY_ALL, meta, n_folds=5, test_frac=0.5, log=log)


if __name__ == "__main__":
    clean, m15, idx_d, idx_15, ctx = load_everything(update="--no-update" not in sys.argv)
    _, rep = train_swing(clean, idx_d, ctx)
    print("\n═══ سوينج — ترتيب السهم في اليوم → النتيجة التاريخية (بعد التكلفة) ═══")
    for t in rep["rank_tiers"]:
        print(f"  ترتيب {t['tier']:>6}: {t['n']:>6} صفقة | كسبانة {t['win_rate']:.0%} | صافي متوسط {t['avg_net_ret']:+.2f}%")
    for k, p in rep["portfolio"].items():
        print(f"  محفظة {k}/يوم (5 مراكز): {p['trades']} صفقة | سنوي {p['cagr']:+.1f}% | أقصى هبوط {p['max_dd']:.1f}% | {p['yearly']}")
    pr = rep["portfolio_random"]
    print(f"  عشوائي للمقارنة: سنوي {pr['cagr']:+.1f}% | أقصى هبوط {pr['max_dd']:.1f}%")
    _, rep2 = train_intraday(clean, m15, idx_15, idx_d)
    print("\n═══ لحظي (تجريبي) ═══")
    for b in rep2["buckets"]:
        if b["threshold"] >= 0.3:
            print(f"  احتمالية ≥ {b['threshold']:.0%}: {b['trades']:>6} | نجاح {b['win_rate']:.0%} | صافي {b['avg_net_ret']:+.2f}%")
