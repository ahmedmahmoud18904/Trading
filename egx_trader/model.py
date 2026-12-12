"""تدريب + تقييم Walk-Forward أمين + حفظ/تحميل الموديلات.

موديلين:
  swing    — «السهم صالح النهارده؟» شراء على الافتتاح والاحتفاظ لحد 5 أيام (متدرب من 2012)
  intraday — «أدخل دلوقتي؟» توقيت الدخول جوه الجلسة (شموع 15 دقيقة)

التقييم: Walk-Forward — كل فترة اختبار الموديل بيتدرب على اللي قبلها بس، وبيتختبر على فترة
ماشافهاش، وبعدين نجمع كل فترات الاختبار. ده أقرب حاجة للي هيحصل فعلًا في المستقبل.
"""
from __future__ import annotations

import json
import pickle
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from . import config, features as F

warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_PARAMS = dict(
    objective="binary", learning_rate=0.03, n_estimators=500, num_leaves=31, min_child_samples=300,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=-1,
)
MAX_GAP_PCT = 20.0  # فجوة أكبر من كده = أسهم مجانية/تجزئة — مش حركة سوق حقيقية


def _paths(kind: str):
    return config.MODEL_DIR / f"{kind}.pkl", config.MODEL_DIR / f"{kind}_report.json"


class SeedEnsemble:
    """متوسط كذا موديل بـ seeds مختلفة — نفس المتوسط تقريبًا بس أثبت (أقصى هبوط أقل في التجارب)."""

    def __init__(self, params: dict, n: int = 5):
        self.models = [lgb.LGBMClassifier(**{**params, "random_state": i}) for i in range(n)]

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    def contributions(self, X):
        return np.mean([m.booster_.predict(X, pred_contrib=True) for m in self.models], axis=0)

    @property
    def booster_(self):
        return self.models[0].booster_


def make_clf(params: dict, n_seeds: int = 1):
    return SeedEnsemble(params, n_seeds) if n_seeds > 1 else lgb.LGBMClassifier(**params)


class Platt:
    """بيحوّل سكور الموديل لاحتمالية حقيقية (متعايرة على بيانات ماشافهاش)."""

    def fit(self, raw, y):
        self.lr = LogisticRegression(C=1e4).fit(self._logit(raw), y)
        return self

    @staticmethod
    def _logit(raw):
        raw = np.clip(np.asarray(raw, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(raw / (1 - raw)).reshape(-1, 1)

    def predict(self, raw):
        return self.lr.predict_proba(self._logit(raw))[:, 1]


# ═══════════════════════ تجهيز البيانات ═══════════════════════
def merge_intraday(h: pd.DataFrame | None, q: pd.DataFrame | None) -> pd.DataFrame | None:
    """شموع الساعة للتاريخ القديم + شموع 15 دقيقة للأيام اللي عندنا منها (أحدث وأدق)."""
    if q is not None and h is not None:
        h = h[~h.index.normalize().isin(q.index.normalize().unique())]
        return pd.concat([h, q]).sort_index()
    return q if q is not None else h


def clean_all(daily: dict, hourly: dict, m15: dict | None = None) -> dict:
    """شموع يومية نضيفة لكل سهم. الأيام اللي فيها شموع 15 دقيقة بتتبني منها (أحدث)، والباقي من الساعة."""
    out = {}
    for s in set(daily) | set(m15 or {}):
        intra = merge_intraday(hourly.get(s), (m15 or {}).get(s))
        base = daily.get(s)
        if base is None:
            if intra is None:
                continue
            base = intra.iloc[:0][["close", "volume"]]
        out[s] = F.clean_daily(base, intra)
    return out


def build_swing_dataset(clean: dict, panel: pd.DataFrame, target_pct: float, stop_pct: float, horizon: int,
                        min_value_mn: float = 0.0, entry_mode: str = "close",
                        since: str | None = None) -> pd.DataFrame:
    """كل صف = (سهم، يوم D): المؤشرات «زي ما كانت الساعة 2:00» (panel = F.daily_panel_asof)
    + نتيجة الصفقة لو اشتريت على سعر إقفال D. clean = شموع يومية نضيفة (clean_all)."""
    daily = clean
    parts = []
    for sym, d in daily.items():
        if len(d) < 300:
            continue
        lab = F.swing_labels(d, target_pct, stop_pct, horizon, entry_mode)
        lab["symbol"] = sym
        parts.append(lab)
    lab = pd.concat(parts).dropna(subset=["label"])
    lab.index.name = "ctx_date"
    ds = lab.reset_index().merge(panel, on=["ctx_date", "symbol"]).rename(columns={"ctx_date": "date"})
    ds["dow"] = next_session(ds["date"]).dt.dayofweek
    ds = ds.dropna(subset=["ret20", "atr_pct"])
    if min_value_mn:
        ds = ds[ds["log_value20"] >= np.log1p(min_value_mn * 1e6)]
    if since:
        ds = ds[ds["date"] >= since]
    return ds.sort_values("date").reset_index(drop=True)


def next_session(dates: pd.Series) -> pd.Series:
    """اليوم التالي للتداول (الأحد→الخميس)."""
    nxt = dates + pd.Timedelta(days=1)
    return nxt.where(~nxt.dt.dayofweek.isin([4, 5]), nxt + pd.to_timedelta(np.where(nxt.dt.dayofweek == 4, 2, 1), unit="D"))


def build_intraday_dataset(bars: dict, interval: str, daily: dict, idx_i, idx_d,
                           target_pct: float, stop_pct: float, with_labels: bool = True,
                           dpanel: pd.DataFrame | None = None) -> pd.DataFrame:
    idx_feat = F.index_intraday(idx_i, interval)
    last_slot = F.last_entry_slot(interval)
    parts = []
    for sym, df in bars.items():
        if len(df) < 300:
            continue
        f = F.intraday_features(df, interval, idx_feat)
        if with_labels:
            f = f.join(F.triple_barrier(df, interval, target_pct, stop_pct))
        f["symbol"] = sym
        parts.append(f)
    panel = pd.concat(parts)
    panel.index.name = "ts"
    panel = F.add_intraday_cross_section(panel)
    panel = panel[(panel["slot"] >= 0) & (panel["slot"] <= last_slot)]
    if with_labels:
        panel = panel[panel["gap"].abs() <= MAX_GAP_PCT]
    if dpanel is None:
        dpanel = F.daily_panel(daily, idx_d)  # daily هنا لازم تكون نضيفة
    ds = F.attach_context(panel.reset_index().rename_axis("row"), dpanel, date_col="date",
                          cols=F.CONTEXT_FOR_INTRADAY, prefix="d_")
    ds = ds.dropna(subset=["rvol", "d_atr_pct"])
    if with_labels:
        ds = ds.dropna(subset=["label"])
    return ds.sort_values("ts").reset_index(drop=True)


# ═══════════════════════ Walk-Forward ═══════════════════════
def walk_forward(ds: pd.DataFrame, feats: list[str], n_folds: int, test_frac: float, params: dict,
                 log=print, n_seeds: int = 1) -> pd.DataFrame:
    """بيرجّع توقعات «خام» على كل فترات الاختبار (Out-Of-Fold) — كل واحدة من موديل ماشافهاش."""
    days = np.array(sorted(ds["date"].unique()))
    start = int(len(days) * (1 - test_frac))
    edges = np.linspace(start, len(days), n_folds + 1).astype(int)
    oof = []
    for i in range(n_folds):
        d0, d1 = days[edges[i]], days[min(edges[i + 1], len(days)) - 1]
        tr = ds[ds["date"] < d0]
        te = ds[(ds["date"] >= d0) & (ds["date"] <= d1)]
        if te.empty or tr["label"].nunique() < 2:
            continue
        clf = make_clf(params, n_seeds).fit(tr[feats], tr["label"])
        raw = clf.predict_proba(te[feats])[:, 1]
        extra = [c for c in ("ts", "days_held") if c in te]
        part = te[["date", "symbol", "label", "trade_ret"] + extra].copy()
        part["raw"], part["fold"] = raw, i
        oof.append(part)
        auc = roc_auc_score(te["label"], raw) if te["label"].nunique() > 1 else float("nan")
        log(f"  فترة {i + 1}/{n_folds}: {pd.Timestamp(d0).date()} → {pd.Timestamp(d1).date()} "
            f"| تدريب {len(tr):,} | اختبار {len(te):,} | AUC {auc:.3f}")
    return pd.concat(oof)


def calibrate_oof(oof: pd.DataFrame) -> tuple[pd.DataFrame, Platt]:
    """كل فترة بتتعاير بالفترات اللي قبلها بس (أول فترة: بنفسها — بس 2 معامل فالتأثير تافه)."""
    oof = oof.copy()
    oof["prob"] = np.nan
    for i in sorted(oof["fold"].unique()):
        prev = oof[oof["fold"] < i]
        src = prev if len(prev) > 1000 and prev["label"].nunique() > 1 else oof[oof["fold"] == i]
        cal = Platt().fit(src["raw"], src["label"])
        m = oof["fold"] == i
        oof.loc[m, "prob"] = cal.predict(oof.loc[m, "raw"])
    final = Platt().fit(oof["raw"], oof["label"])
    return oof, final


def summarize(oof: pd.DataFrame, cost: float, pick_key: str) -> dict:
    y, p, r = oof["label"].to_numpy(), oof["prob"].to_numpy(), oof["trade_ret"].to_numpy()
    rep = {"auc": float(roc_auc_score(y, p)), "base_rate": float(y.mean()), "logloss": float(log_loss(y, p)),
           "n_test": int(len(oof)), "test_from": str(oof["date"].min().date()), "test_to": str(oof["date"].max().date())}
    rep["folds"] = [{"fold": int(k), "from": str(g["date"].min().date()), "to": str(g["date"].max().date()),
                     "auc": float(roc_auc_score(g["label"], g["prob"])) if g["label"].nunique() > 1 else None,
                     "base": float(g["label"].mean())} for k, g in oof.groupby("fold")]
    buckets = []
    for thr in np.round(np.arange(0.20, 0.81, 0.05), 2):
        m = p >= thr
        if m.sum() >= 30:
            buckets.append({"threshold": float(thr), "trades": int(m.sum()), "win_rate": float(y[m].mean()),
                            "avg_net_ret": float((r[m] - cost).mean())})
    rep["buckets"] = buckets
    edges = [0, .1, .2, .3, .4, .5, .6, .7, .8, 1.0]
    cal = []
    for b, g in oof.groupby(pd.cut(oof["prob"], edges), observed=True):
        if len(g) >= 30:
            cal.append({"bin": str(b), "predicted": float(g["prob"].mean()), "actual": float(g["label"].mean()),
                        "n": int(len(g)), "avg_net_ret": float((g["trade_ret"] - cost).mean())})
    rep["calibration"] = cal
    # سهم واحد في اليوم
    daily = {}
    for thr in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        t = oof[oof["prob"] >= thr]
        if t.empty:
            continue
        if pick_key == "ts":   # لحظي: أول لحظة سهم يعدّي العتبة → الأعلى احتمالية فيها
            first = t.groupby("date")["ts"].transform("min")
            t = t[t["ts"] == first]
        pick = t.loc[t.groupby("date")["prob"].idxmax()]
        if len(pick) < 10:
            continue
        net = pick["trade_ret"] - cost
        daily[f"{thr:.2f}"] = {"trades": int(len(pick)), "win_rate": float((net > 0).mean()),
                               "avg_net_ret": float(net.mean()),
                               "total_ret": float(((1 + net / 100).prod() - 1) * 100),
                               "max_dd": float(_max_drawdown(net)),
                               "curve": [{"date": str(d.date()), "symbol": s, "prob": float(pp), "net_ret": float(n)}
                                         for d, s, pp, n in zip(pick["date"], pick["symbol"], pick["prob"], net)]}
    rep["daily_pick"] = daily
    by_year = []
    for yv, g in oof.groupby(oof["date"].dt.year):
        top = g[g["prob"] >= g["prob"].quantile(0.9)]
        by_year.append({"year": int(yv), "auc": float(roc_auc_score(g["label"], g["prob"])) if g["label"].nunique() > 1 else None,
                        "base": float(g["label"].mean()), "top10_win": float(top["label"].mean()),
                        "top10_net": float((top["trade_ret"] - cost).mean())})
    rep["by_year"] = by_year
    if "days_held" in oof:
        # ترتيب السهم وسط كل الأسهم في نفس اليوم → نتيجته التاريخية
        o = oof.assign(rank=oof.groupby("date")["prob"].rank(ascending=False, method="first"))
        tiers = [("1", 1, 1), ("2-3", 2, 3), ("4-10", 4, 10), ("11-25", 11, 25), ("26+", 26, 10_000)]
        rep["rank_tiers"] = []
        for name, lo, hi in tiers:
            g = o[(o["rank"] >= lo) & (o["rank"] <= hi)]
            if len(g):
                net = g["trade_ret"] - cost
                rep["rank_tiers"].append({"tier": name, "lo": lo, "hi": hi, "n": int(len(g)),
                                          "win_rate": float((net > 0).mean()), "hit_target": float(g["label"].mean()),
                                          "avg_net_ret": float(net.mean())})
        rep["portfolio"] = {f"top{k}": simulate_portfolio(oof, 0.0, cost, max_pos=5, top_k=k) for k in (1, 2, 3)}
        rnd = oof.assign(prob=np.random.default_rng(0).random(len(oof)))
        rep["portfolio_random"] = simulate_portfolio(rnd, 0.0, cost, max_pos=5, top_k=1)
    return rep


def simulate_portfolio(oof: pd.DataFrame, threshold: float, cost: float, max_pos: int = 5,
                       top_k: int | None = None) -> dict:
    """محاكاة واقعية للسوينج: بحد أقصى max_pos صفقات مفتوحة، كل صفقة = 1/max_pos من رأس المال.

    كل يوم: لو فيه مكان فاضي → ادخل أعلى الأسهم احتمالية (فوق العتبة) اللي مش معاك.
    """
    days = np.array(sorted(oof["date"].unique()))
    pos_of = {d: i for i, d in enumerate(days)}
    cands = oof[oof["prob"] >= threshold].sort_values(["date", "prob"], ascending=[True, False])
    if top_k:
        cands = cands.groupby("date").head(top_k)
    by_day = {d: g for d, g in cands.groupby("date")}
    equity, open_pos, trades, curve = 1.0, [], [], []
    for i, d in enumerate(days):
        still = []
        for p in open_pos:                      # اقفل اللي خلصت
            if p["exit_i"] <= i:
                equity += p["stake"] * p["net"] / 100
                trades.append(p)
            else:
                still.append(p)
        open_pos = still
        held = {p["symbol"] for p in open_pos}
        g = by_day.get(d)
        if g is not None:
            for _, r in g.iterrows():
                if len(open_pos) >= max_pos:
                    break
                if r["symbol"] in held:
                    continue
                open_pos.append({"symbol": r["symbol"], "date": d, "prob": float(r["prob"]),
                                 "net": float(r["trade_ret"] - cost), "stake": equity / max_pos,
                                 "exit_i": i + 1 + int(r.get("days_held", 1))})
                held.add(r["symbol"])
        curve.append({"date": str(pd.Timestamp(d).date()), "equity": equity})
    eq = pd.Series([c["equity"] for c in curve], index=pd.to_datetime([c["date"] for c in curve]))
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.1)
    yearly = (eq.groupby(eq.index.year).last() / eq.groupby(eq.index.year).first() - 1) * 100
    nets = np.array([t["net"] for t in trades]) if trades else np.array([0.0])
    step = max(1, len(curve) // 400)
    return {"threshold": threshold, "max_pos": max_pos, "top_k": top_k, "trades": len(trades),
            "win_rate": float((nets > 0).mean()), "avg_net_ret": float(nets.mean()),
            "total_ret": float((equity - 1) * 100), "cagr": float((equity ** (1 / years) - 1) * 100),
            "max_dd": float(((eq / eq.cummax()) - 1).min() * 100),
            "yearly": {int(k): float(v) for k, v in yearly.items()},
            "curve": curve[::step] + [curve[-1]]}


def _max_drawdown(net_pct: pd.Series) -> float:
    eq = (1 + net_pct / 100).cumprod()
    return float(((eq / eq.cummax()) - 1).min() * 100)


# ═══════════════════════ التدريب الكامل ═══════════════════════
def train(kind: str, ds: pd.DataFrame, feats: list[str], meta: dict, n_folds: int, test_frac: float,
          params: dict | None = None, log=print, n_seeds: int = 1):
    params = {**DEFAULT_PARAMS, **(params or {})}
    cost = meta["cost_pct"]
    log(f"[{kind}] عينات {len(ds):,} — أسهم {ds['symbol'].nunique()} — أيام {ds['date'].nunique()} "
        f"({ds['date'].min().date()} → {ds['date'].max().date()})")
    oof = walk_forward(ds, feats, n_folds, test_frac, params, log, n_seeds)
    oof, platt = calibrate_oof(oof)
    rep = summarize(oof, cost, "ts" if "ts" in oof else "date")
    log(f"[{kind}] AUC إجمالي على الاختبار: {rep['auc']:.3f} — عشوائي: {rep['base_rate']:.1%}")
    clf = make_clf(params, n_seeds).fit(ds[feats], ds["label"])  # الإنتاج: كل البيانات
    imp = pd.Series(clf.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
    rep.update(meta)
    rep.update({"kind": kind, "n_samples": int(len(ds)), "n_symbols": int(ds["symbol"].nunique()),
                "params": {k: v for k, v in params.items() if k != "n_jobs"},
                "importance": {k: float(v) for k, v in imp.head(20).items()},
                "trained_at": pd.Timestamp.now(tz=config.TZ).strftime("%Y-%m-%d %H:%M")})
    bundle = {"clf": clf, "cal": platt, "features": feats, **meta, "tiers": rep["calibration"],
              "rank_tiers": rep.get("rank_tiers", [])}
    mp, rp = _paths(kind)
    # كتابة آمنة: الملف القديم ميتمسحش غير لما الجديد يتكتب كامل (لو حاجة قطعت التدريب، الموديل القديم يفضل سليم)
    tmp = mp.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(bundle))
    tmp.replace(mp)
    tmp = rp.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(rp)
    return bundle, rep


def predict_proba(bundle, X: pd.DataFrame) -> np.ndarray:
    raw = bundle["clf"].predict_proba(X[bundle["features"]].astype(float))[:, 1]
    return bundle["cal"].predict(raw)


def load(kind: str):
    mp, rp = _paths(kind)
    if not mp.exists():
        return None, None
    with open(mp, "rb") as fh:
        bundle = pickle.load(fh)
    rep = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else None
    return bundle, rep


def rank_record(bundle, rank: int) -> dict | None:
    for t in bundle.get("rank_tiers", []):
        if t["lo"] <= rank <= t["hi"]:
            return t
    return None


def track_record(bundle, prob: float) -> dict | None:
    """«لما الموديل قال رقم زي ده قبل كده — حصل إيه فعلًا؟»"""
    for t in bundle.get("tiers", []):
        lo, hi = (float(x) for x in t["bin"].strip("(]").split(","))
        if lo < prob <= hi:
            return t
    return None
