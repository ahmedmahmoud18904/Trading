"""تدريب موديلات التوقع (هيوصل لفين / ينزل لفين / الربح المتوقع) + مقارنة خطط الخروج على التاريخ.

    python train_forecast.py
بيحفظ models/forecast.pkl و models/forecast_report.json
"""
import json
import warnings

import numpy as np
import pandas as pd

import train
from egx_trader import config, forecast, model, features as F

warnings.filterwarnings("ignore")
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
print(f"عينات: {len(ds):,}", flush=True)

print("\n① توقعات الصعود/النزول/الربح — اختبار على فترات مشافهاش:", flush=True)
oof = forecast.walk_forward(ds, feats)
rep = forecast.evaluate(oof)
names = {"up50": "هيوصل لحد (الوسط)", "up80": "هيوصل لحد (السيناريو الكويس)", "down20": "ممكن ينزل لحد (السيناريو الوحش)"}
for k, q in rep["quantiles"].items():
    print(f"  {names[k]:34s} المفروض يغطي {q['target_cover']:.0%} → فعليًا {q['actual_cover']:.1%} | "
          f"أحسن من التخمين الثابت بـ {q['skill']:.1%}")
print(f"  الربح المتوقع: الارتباط بالحقيقة {rep['exp_corr']:.3f}")
for d in rep["exp_deciles"]:
    print(f"    عُشر {d['decile']:2d}: متوقع {d['pred']:+.2f}% → فعلي {d['actual']:+.2f}% | كسبان {d['win']:.0%}")

th = forecast.risk_thresholds(oof)
cs = forecast.class_stats(oof, th)
print("\n② تصنيف المخاطرة — اللي حصل فعلًا في كل فئة:")
for k, v in sorted(cs.items(), key=lambda x: -x[1]["avg_net"]):
    print(f"  {k:30s} n={v['n']:6,} | كسبان {v['win']:.0%} | وصل الهدف {v['hit_target']:.0%} | صافي {v['avg_net']:+.2f}% | "
          f"متوسط أعلى صعود {v['avg_up']:+.1f}% | أعمق نزول {v['avg_down']:+.1f}%")

print("\n③ خطط الخروج — على ترشيحات الموديل الحقيقية (أعلى 3 كل يوم، من فترات مشافهاش):", flush=True)
sw = model.walk_forward(ds, feats, 6, 0.6, {**model.DEFAULT_PARAMS, **config.SWING_PARAMS}, n_seeds=1, log=lambda m: None)
sw["rank"] = sw.groupby("date")["raw"].rank(ascending=False, method="first")
picks = sw[sw["rank"] <= 3].merge(ds[["date", "symbol", "atr_pct"]], on=["date", "symbol"]).sort_values("date")
exits = forecast.compare_exits(picks, clean, H)
for e in exits:
    print(f"  {e['name']:44s} n={e['n']:5,} | كسبان {e['win']:.0%} | صافي {e['avg_net']:+.2f}% | "
          f"أسوأ 10% {e['worst10']:+.1f}% | {e['days']:.1f} جلسة | لكل جلسة {e['per_day']:+.3f}% | {e['yearly']}")

base = exits[0]
best = max(exits, key=lambda e: e["avg_net"])
yrs = [y for y in base["yearly"] if y in best["yearly"]]
wins = sum(best["yearly"][y] >= base["yearly"][y] for y in yrs)
chosen = best if (best is not base and best["avg_net"] - base["avg_net"] >= 0.10 and wins >= len(yrs) - 1) else base
print(f"\nالخطة المختارة: {chosen['name']}  (أحسن في {wins}/{len(yrs)} سنين)" if chosen is best
      else f"\nمفيش خطة أحسن بفرق واضح وثابت — هنفضل على: {base['name']}")

print("\nبيدرّب النسخة النهائية على كل البيانات...", flush=True)
dec = rep["exp_deciles"]
exp_cal = {"pred": [d["pred"] for d in dec], "actual": list(np.maximum.accumulate([d["actual"] for d in dec]))}
bundle = {"models": forecast.train_final(ds, feats), "features": feats, "thresholds": th, "class_stats": cs,
          "exp_cal": exp_cal,
          "exit_plan": {"name": chosen["name"], **chosen["rule"]}, "horizon": H,
          "trained_at": pd.Timestamp.now(tz=config.TZ).strftime("%Y-%m-%d %H:%M")}
forecast.save(bundle)
report = {**rep, "thresholds": th, "class_stats": cs, "exits": exits, "chosen_exit": chosen["name"],
          "test_from": str(oof["date"].min().date()), "test_to": str(oof["date"].max().date())}
(config.MODEL_DIR / "forecast_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float),
                                                       encoding="utf-8")
print("خلص ✔", flush=True)
