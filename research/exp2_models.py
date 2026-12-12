from harness import *
import lightgbm as lgb
ds = pd.read_pickle(CACHE / "ds_base.pkl")
B = F.DAILY_FEATURES

def folds(ds, n_folds, test_frac):
    days = np.array(sorted(ds["date"].unique()))
    start = int(len(days) * (1 - test_frac)); edges = np.linspace(start, len(days), n_folds + 1).astype(int)
    for i in range(n_folds):
        d0, d1 = days[edges[i]], days[min(edges[i + 1], len(days)) - 1]
        yield i, ds[ds["date"] < d0], ds[(ds["date"] >= d0) & (ds["date"] <= d1)]

def wrap(i, te, raw):
    part = te[["date", "symbol", "label", "trade_ret", "days_held"]].copy(); part["raw"], part["fold"] = raw, i
    return part

def seeds(ds, feats, nf, tf, params, n=5):
    out = []
    for i, tr, te in folds(ds, nf, tf):
        raw = np.mean([lgb.LGBMClassifier(**{**params, "random_state": s}).fit(tr[feats], tr["label"]).predict_proba(te[feats])[:, 1] for s in range(n)], axis=0)
        out.append(wrap(i, te, raw))
    return pd.concat(out)

def sig(x): return 1 / (1 + np.exp(-x))

def ranker(ds, feats, nf, tf, params):
    out = []
    p = {k: v for k, v in params.items() if k not in ("objective",)}
    for i, tr, te in folds(ds, nf, tf):
        tr = tr.sort_values("date")
        # الدرجة: 0 خسارة، 1 تعادل، 2 ربح، 3 وصل الهدف
        rel = np.select([tr["label"] == 1, tr["trade_ret"] > 0.4, tr["trade_ret"] > -1], [3, 2, 1], 0)
        m = lgb.LGBMRanker(**p, objective="lambdarank").fit(tr[feats], rel, group=tr.groupby("date").size().to_numpy())
        out.append(wrap(i, te, sig(m.predict(te[feats]))))
    return pd.concat(out)

def regress(ds, feats, nf, tf, params):
    out = []
    p = {k: v for k, v in params.items() if k not in ("objective",)}
    for i, tr, te in folds(ds, nf, tf):
        m = lgb.LGBMRegressor(**p, objective="huber").fit(tr[feats], tr["trade_ret"].clip(-6, 6))
        out.append(wrap(i, te, sig(m.predict(te[feats]))))
    return pd.concat(out)

show(stats(run(ds, B), label="classifier (baseline)"))
show(stats(run(ds, B, fit=lambda *a: seeds(*a)), label="5-seed ensemble"))
show(stats(run(ds, B, fit=ranker), label="LambdaRank"))
show(stats(run(ds, B, fit=regress), label="regression on return"))
