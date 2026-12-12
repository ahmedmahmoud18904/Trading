from harness import *
from exp3_exits import general_labels
clean = load_clean(); idx_d = data.load_cached(config.INDEX_SYMBOL, "1d")
panel = panel_with_extras(clean, idx_d)
B = F.DAILY_FEATURES
print("── حوالين TP6/SL3/5d (هل هي قمة معزولة؟) ──")
for tp, sl, H in [(6, 3, 5), (7, 3, 5), (6, 3, 6), (6, 3.5, 5), (5.5, 3, 5), (7, 3.5, 6)]:
    fn = lambda d, a, b, c, e, tp=tp, sl=sl, H=H: general_labels(d, tp, sl, H, e)
    ds = dataset(clean, panel, label_fn=fn)
    oof = run(ds, B)
    show(stats(oof, label=f"TP{tp}/SL{sl}/{H}d"))
    if (tp, sl, H) == (6, 3, 5):
        ds.to_pickle(CACHE / "ds_tp6.pkl"); oof.to_pickle(CACHE / "oof_tp6.pkl")

print("\n── فلتر «مفيش صفقة النهارده» (على TP6/SL3/5d) ──")
ds = pd.read_pickle(CACHE / "ds_tp6.pkl"); oof = pd.read_pickle(CACHE / "oof_tp6.pkl")
o = oof.merge(ds[["date", "symbol", "idx_dist_ma50", "xs_breadth", "idx_ret5", "idx_ret20", "atr_pct", "log_value20", "ret1", "ret5"]], on=["date", "symbol"])
t = topk(o, 1).copy(); t["net"] = t["trade_ret"] - config.COST_PCT
def by(col, bins, labels):
    g = t.groupby(pd.cut(t[col], bins, labels=labels), observed=True)["net"]
    print(f"  {col:14s}", {k: f"{v['mean']:+.2f}% n={int(v['count'])}" for k, v in g.agg(['mean', 'count']).iterrows()})
by("prob", [0, .30, .35, .40, .45, 1], ["<30", "30-35", "35-40", "40-45", "45+"])
by("idx_dist_ma50", [-99, -3, 0, 3, 99], ["<-3", "-3..0", "0..3", ">3"])
by("xs_breadth", [0, .3, .5, .7, 1], ["<30%", "30-50", "50-70", ">70%"])
by("idx_ret5", [-99, -2, 0, 2, 99], ["<-2", "-2..0", "0..2", ">2"])
by("atr_pct", [0, 3, 4, 5, 7, 99], ["<3", "3-4", "4-5", "5-7", ">7"])
by("log_value20", [0, np.log1p(10e6), np.log1p(25e6), np.log1p(100e6), 99], ["5-10M", "10-25M", "25-100M", ">100M"])
by("ret1", [-99, -5, -2, 0, 2, 99], ["<-5", "-5..-2", "-2..0", "0..2", ">2"])
