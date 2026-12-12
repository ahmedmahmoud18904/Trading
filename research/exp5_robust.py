from harness import *
clean = load_clean()
ds = pd.read_pickle(CACHE / "ds_tp6.pkl"); oof = pd.read_pickle(CACHE / "oof_tp6.pkl")
B = F.DAILY_FEATURES; TP, SL, H = 6, 3, 5; COST = config.COST_PCT
picks = topk(oof, 1)

def execute(sym, date, mode, x=0.0):
    d = clean[sym]; i = d.index.get_loc(date)
    if i + 1 >= len(d): return None
    c0 = d["close"].iloc[i]; nxt = d.iloc[i + 1]
    if mode == "close": e, start, first_day_tp = c0, 1, True
    elif mode == "open": e, start, first_day_tp = nxt["open"], 1, True
    else:  # limit x% تحت إغلاق يوم الإشارة، صالح يوم واحد
        lim = c0 * (1 - x / 100)
        if not (nxt["low"] <= lim): return "nofill"
        e, start, first_day_tp = min(nxt["open"], lim), 1, False
    if not np.isfinite(e): return None
    tpv, slv = e * (1 + TP / 100), e * (1 - SL / 100)
    for k in range(start, start + H):
        if i + k >= len(d): return None
        b = d.iloc[i + k]
        if not np.isfinite(b["high"]): return None
        if b["low"] <= slv: return (min(slv, b["open"]) / e - 1) * 100 if not (k == 1 and mode == "limit") else (slv / e - 1) * 100
        if b["high"] >= tpv and (k > 1 or first_day_tp): return TP * 1.0
    return (d["close"].iloc[min(i + start + H - 1, len(d) - 1)] / e - 1) * 100

print("── تنفيذ الدخول (نفس اختيارات الموديل) ──")
for name, mode, x in [("شراء قبل القفل", "close", 0), ("شراء افتتاح بكرة", "open", 0),
                      ("أمر محدد −1% بكرة", "limit", 1), ("أمر محدد −2% بكرة", "limit", 2)]:
    r = [execute(s, d, mode, x) for s, d in zip(picks["symbol"], picks["date"])]
    fills = [v for v in r if isinstance(v, float)]
    nofill = sum(1 for v in r if v == "nofill")
    net = np.array(fills) - COST
    print(f"  {name:20s} نفّذ {len(fills)}/{len(r)} | صافي {net.mean():+.2f}% | كسبان {(net>0).mean():.0%} | لكل إشارة {net.sum()/len(r):+.2f}%")

print("\n── حساسية التكلفة/الانزلاق (top1) ──")
for cost in (0.4, 0.6, 0.8, 1.0):
    net = picks["trade_ret"] - cost
    print(f"  تكلفة {cost:.1f}%: صافي {net.mean():+.2f}% كسبان {(net>0).mean():.0%}")

print("\n── Bootstrap بالشهور (فترة الثقة 95% لمتوسط صافي الصفقة) ──")
net = (picks["trade_ret"] - COST).to_numpy(); months = picks["date"].dt.to_period("M").to_numpy()
um = np.unique(months); rng = np.random.default_rng(0); boots = []
by_m = {m: net[months == m] for m in um}
for _ in range(5000):
    s = rng.choice(um, len(um)); boots.append(np.concatenate([by_m[m] for m in s]).mean())
lo, hi = np.percentile(boots, [2.5, 97.5])
mpos = np.mean([by_m[m].mean() > 0 for m in um])
print(f"  المتوسط {net.mean():+.2f}% — فترة الثقة 95%: [{lo:+.2f}% , {hi:+.2f}%] — شهور موجبة {mpos:.0%} من {len(um)} شهر")

print("\n── اختبار التسريب: تدريب على نتايج متلخبطة (لازم يطلع ≈ صفر) ──")
for seed in (1, 2):
    sh = ds.copy()
    sh["label"] = sh.groupby("date")["label"].transform(lambda s: s.sample(frac=1, random_state=seed).to_numpy())
    o = run(sh, B)
    t = topk(o, 1); t = t.merge(ds[["date", "symbol", "trade_ret"]], on=["date", "symbol"], suffixes=("_x", ""))
    print(f"  shuffle {seed}: top1 صافي {(t['trade_ret'] - COST).mean():+.2f}% (المتوسط العام {(ds['trade_ret'] - COST).mean():+.2f}%)")
