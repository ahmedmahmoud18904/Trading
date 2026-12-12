"""أداة التجارب: كل فكرة بتتختبر بنفس الطريقة الأمينة (Walk-Forward + مقارنة بالعشوائي)."""
import sys, warnings, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from egx_trader import config, data, model, features as F

CACHE = Path(__file__).parent / "cache"; CACHE.mkdir(exist_ok=True)
Q = lambda *a, **k: None


def load_clean():
    p = CACHE / "clean.pkl"
    if p.exists():
        return pd.read_pickle(p)
    syms = data.universe()
    clean = model.clean_all(data.load_all(syms, "1d"), data.load_all(syms, "1h"))
    pd.to_pickle(clean, p)
    return clean


def panel_with_extras(clean, idx_d):
    p = CACHE / "panel_x.pkl"
    if p.exists():
        return pd.read_pickle(p)
    groups = data.sectors()
    panel = F.add_extra_features(F.daily_panel(clean, idx_d), groups)
    panel.to_pickle(p)
    return panel


def dataset(clean, panel, tp=5, sl=3, H=5, entry="close", min_mn=5, since="2022-01-01", label_fn=None):
    parts = []
    for sym, d in clean.items():
        if len(d) < 300:
            continue
        lab = (label_fn or F.swing_labels)(d, tp, sl, H, entry)
        lab["symbol"] = sym
        parts.append(lab)
    lab = pd.concat(parts).dropna(subset=["label"])
    lab.index.name = "ctx_date"
    ds = lab.reset_index().merge(panel, on=["ctx_date", "symbol"]).rename(columns={"ctx_date": "date"})
    ds["dow"] = model.next_session(ds["date"]).dt.dayofweek
    ds = ds.dropna(subset=["ret20", "atr_pct"])
    ds = ds[(ds["log_value20"] >= np.log1p(min_mn * 1e6)) & (ds["date"] >= since)]
    return ds.sort_values("date").reset_index(drop=True)


def run(ds, feats, params=None, n_folds=6, test_frac=0.6, fit=None):
    params = {**model.DEFAULT_PARAMS, **config.SWING_PARAMS, **(params or {})}
    if fit is None:
        oof = model.walk_forward(ds, feats, n_folds, test_frac, params, Q)
    else:
        oof = fit(ds, feats, n_folds, test_frac, params)
    oof, _ = model.calibrate_oof(oof)
    return oof


def topk(oof, k=1, cost=config.COST_PCT, col="prob"):
    return oof.sort_values(["date", col], ascending=[True, False]).groupby("date").head(k)


def stats(oof, cost=config.COST_PCT, label=""):
    out = {"name": label, "auc": roc_auc_score(oof["label"], oof["prob"])}
    for k in (1, 3):
        t = topk(oof, k)
        net = t["trade_ret"] - cost
        out[f"top{k}"] = net.mean()
        out[f"top{k}_win"] = (net > 0).mean()
        if k == 1:
            out["t_stat"] = net.mean() / (net.std() / np.sqrt(len(net)))
            out["years"] = {int(y): round(v, 2) for y, v in net.groupby(t["date"].dt.year).mean().items()}
    p = model.simulate_portfolio(oof, 0.0, cost, max_pos=5, top_k=1)
    out["cagr"], out["dd"] = p["cagr"], p["max_dd"]
    return out


def show(r):
    print(f"{r['name']:42s} AUC {r['auc']:.3f} | top1 {r['top1']:+.2f}% ({r['top1_win']:.0%}) t={r['t_stat']:.1f} | "
          f"top3 {r['top3']:+.2f}% | CAGR {r['cagr']:+.0f}% DD {r['dd']:.0f}% | {r['years']}", flush=True)
