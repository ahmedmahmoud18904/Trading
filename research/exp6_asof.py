from harness import *
from exp3_exits import general_labels
clean = load_clean()
syms = list(clean)
hourly = data.load_all(syms, "1h")
idx_clean = F.clean_daily(data.load_cached(config.INDEX_SYMBOL, "1d"), data.load_cached(config.INDEX_SYMBOL, "1h"))
p = CACHE / "panel_asof.pkl"
if p.exists():
    panel = pd.read_pickle(p)
else:
    panel = F.daily_panel_asof(clean, hourly, idx_clean, data.load_cached(config.INDEX_SYMBOL, "1h")); panel.to_pickle(p)
B = F.DAILY_FEATURES
fn = lambda d, a, b, c, e: general_labels(d, 6, 3, 5, "close")
ds = dataset(clean, panel, label_fn=fn); ds.to_pickle(CACHE / "ds_asof.pkl")
oof = run(ds, B); oof.to_pickle(CACHE / "oof_asof.pkl")
show(stats(oof, label="قرار 2:00 → شراء على سعر الإقفال"))
# لو اشتريت على سعر الساعة 2:00 نفسه (بدل الإقفال)
t = topk(oof, 1).merge(ds[["date", "symbol", "close"]], on=["date", "symbol"])
alt = []
for s, dte, px in zip(t["symbol"], t["date"], t["close"]):
    d = clean[s]; i = d.index.get_loc(dte); e = px; tpv, slv = e * 1.06, e * 0.97
    last = d.iloc[i]; r = None
    if last["low"] <= slv: r = -3.0     # باقي اليوم (تحفّظ: لو لمس الوقف بعد 2 يبقى خسارة)
    for k in range(1, 6):
        if r is not None or i + k >= len(d): break
        b = d.iloc[i + k]
        if b["low"] <= slv: r = (min(slv, b["open"]) / e - 1) * 100
        elif b["high"] >= tpv: r = 6.0
    if r is None and i + 5 < len(d): r = (d["close"].iloc[i + 5] / e - 1) * 100
    if r is not None: alt.append(r - config.COST_PCT)
alt = np.array(alt)
print(f"  لو اشتريت على سعر الساعة 2:00 نفسه: صافي {alt.mean():+.2f}% كسبان {(alt>0).mean():.0%} (n={len(alt)})")
