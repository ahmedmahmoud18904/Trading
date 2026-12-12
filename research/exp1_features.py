from harness import *
clean = load_clean(); idx_d = data.load_cached(config.INDEX_SYMBOL, "1d")
panel = panel_with_extras(clean, idx_d)
ds = dataset(clean, panel); ds.to_pickle(CACHE / "ds_base.pkl")
print("samples", len(ds), ds.date.min().date(), ds.date.max().date())
B = F.DAILY_FEATURES
CAL = ["dom", "days_to_eom", "hijri_month", "is_ramadan"]
SEC = ["grp_ret1", "grp_ret5", "grp_ret20", "rel_grp5", "rel_grp20", "grp_breadth"]
EXT = ["max_ret10", "min_ret10", "n_big_up10", "n_big_dn10"]
for name, feats in [("base", B), ("+calendar", B + CAL), ("+sector", B + SEC), ("+extremes", B + EXT),
                    ("+all extras", B + CAL + SEC + EXT)]:
    show(stats(run(ds, feats), label=name))
