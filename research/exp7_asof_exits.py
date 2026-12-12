from harness import *
from exp3_exits import general_labels
from exp2_models import seeds
clean = load_clean(); panel = pd.read_pickle(CACHE / "panel_asof.pkl")
B = F.DAILY_FEATURES
for tp, sl, H in [(5, 3, 5), (6, 3, 5), (7, 3, 5), (7, 3.5, 6), (8, 4, 10)]:
    fn = lambda d, a, b, c, e, tp=tp, sl=sl, H=H: general_labels(d, tp, sl, H, "close")
    ds = dataset(clean, panel, label_fn=fn)
    show(stats(run(ds, B), label=f"asof TP{tp}/SL{sl}/{H}d"))
    if (tp, sl, H) == (6, 3, 5):
        show(stats(run(ds, B, fit=lambda *a: seeds(*a)), label=f"asof TP6/SL3/5d + 5 seeds"))
