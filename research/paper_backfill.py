"""المحفظة الوهمية بأثر رجعي: «لو كنت مشيت ورا البرنامج آخر 3 شهور».

مهم — من غير غش: الموديل الحالي اتدرّب على الأيام دي نفسها، فلو رتّبناها بيه النتيجة هتطلع أحلى من الحقيقة.
عشان كده بنستخدم walk-forward: كل فترة بتترتّب بموديل اتدرّب على اللي قبلها بس (زي small_capital_experiment).
الفرق عن السجل الحقيقي: الترتيب هنا تقريبي (نفس الموديل والأسهم المتاحة على ثاندر، من غير فلاتر الصفحة)،
فبيتعرض منفصل وبعلامة واضحة «محسوب على الماضي».

    python research/paper_backfill.py          ← بيكتب models/paper_backfill.json
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import train  # noqa: E402
from egx_trader import config, data, forecast, journal, model, features as F  # noqa: E402

DAYS = 92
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

print("ترتيب على فترات مشافهاش...", flush=True)
sw = model.walk_forward(ds, feats, 6, 0.6, {**model.DEFAULT_PARAMS, **config.SWING_PARAMS}, n_seeds=1, log=lambda m: None)
sw, _ = model.calibrate_oof(sw)
print("الربح المتوقع على فترات مشافهاش...", flush=True)
fo = forecast.walk_forward(ds, feats, log=lambda m: None)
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

uni = set(data.thndr_universe())
real = {r["date"] for r in journal.load()}
first_real = min(real) if real else None
last = sw["date"].max()
start = last - pd.Timedelta(days=DAYS)
x = sw[(sw["date"] >= start) & sw["symbol"].isin(uni)].copy()
if first_real:
    x = x[x["date"] < pd.Timestamp(first_real)]
x["rank"] = x.groupby("date")["raw"].rank(ascending=False, method="first")
x = x[x["rank"] <= journal.TOP_N].merge(fo[["date", "symbol", "exp"]], on=["date", "symbol"], how="left")

rows = []
for _, r in x.sort_values(["date", "rank"]).iterrows():
    d = clean.get(r["symbol"])
    if d is None or r["date"] not in d.index:
        continue
    i = int(d.index.get_loc(r["date"]))
    price = float(d["last"].iloc[i] if "last" in d else d["close"].iloc[i])
    rows.append({"date": str(pd.Timestamp(r["date"]).date()), "rank": int(r["rank"]), "symbol": r["symbol"],
                 "prob": float(r["prob"]), "price_2pm": price, "verdict": "",
                 "exp": None if pd.isna(r["exp"]) else float(r["exp"]), "star": bool(r["prob"] >= 0.40),
                 "backfill": True})
out = {"built": str(pd.Timestamp.now(tz=config.TZ))[:16], "from": rows[0]["date"] if rows else None,
       "to": rows[-1]["date"] if rows else None, "days": len({r["date"] for r in rows}), "rows": rows}
(config.MODEL_DIR / "paper_backfill.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"اتحفظ: {len(rows)} ترشيح على {out['days']} يوم ({out['from']} → {out['to']})")
