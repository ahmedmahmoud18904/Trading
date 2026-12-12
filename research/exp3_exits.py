from harness import *
clean = load_clean(); idx_d = data.load_cached(config.INDEX_SYMBOL, "1d")
panel = panel_with_extras(clean, idx_d)
B = F.DAILY_FEATURES

def general_labels(d, tp, sl, H, entry, atr_mult=None, be=None):
    """tp/sl بالنسبة المئوية، أو مضروبين في ATR لو atr_mult. be = لما يطلع be% الوقف يتنقل لسعر الدخول."""
    e = (d["last"] if "last" in d else d["close"]).to_numpy()
    n = len(d)
    if atr_mult:
        pc = d["close"].shift()
        tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1).fillna((d["close"] - pc).abs())
        atr = (tr.rolling(14, min_periods=8).mean() / d["close"] * 100).to_numpy()
        tpp, slp = atr * atr_mult[0], atr * atr_mult[1]
    else:
        tpp, slp = np.full(n, tp), np.full(n, sl)
    tpv, slv = e * (1 + tpp / 100), e * (1 - slp / 100)
    stop = slv.copy()
    res = np.full(n, np.nan); lab = np.full(n, np.nan); held = np.full(n, H, float)
    done = np.zeros(n, bool); corp = np.abs(d["open"].shift(-1).to_numpy() / e - 1) > 0.2
    for k in range(1, H + 1):
        o, h, l, c = (d[x].shift(-k).to_numpy() for x in ("open", "high", "low", "close"))
        pend = ~done
        corp |= pend & (np.isnan(h) & ~np.isnan(c))
        hit_sl = pend & (l <= stop)
        fill = np.minimum(stop, o)
        res[hit_sl] = (fill[hit_sl] / e[hit_sl] - 1) * 100; lab[hit_sl] = 0; held[hit_sl] = k; done |= hit_sl
        pend = ~done
        hit_tp = pend & (h >= tpv)
        res[hit_tp] = (tpv[hit_tp] / e[hit_tp] - 1) * 100; lab[hit_tp] = 1; held[hit_tp] = k; done |= hit_tp
        if be is not None:   # بعد يوم فيه قمة ≥ be% → الوقف عند الدخول (من اليوم اللي بعده)
            stop = np.where(~done & (h >= e * (1 + be / 100)), np.maximum(stop, e), stop)
        if k == H:
            last = ~done & ~np.isnan(c)
            res[last] = (c[last] / e[last] - 1) * 100; lab[last] = 0; done |= last
    out = pd.DataFrame({"label": lab, "trade_ret": res, "days_held": held}, index=d.index)
    out.loc[corp | np.isnan(e), ["label", "trade_ret"]] = np.nan
    return out

variants = [("TP5/SL3/5d (current)", dict(tp=5, sl=3, H=5)), ("TP6/SL3/5d", dict(tp=6, sl=3, H=5)),
            ("TP4/SL3/5d", dict(tp=4, sl=3, H=5)), ("TP5/SL2.5/5d", dict(tp=5, sl=2.5, H=5)),
            ("TP5/SL4/5d", dict(tp=5, sl=4, H=5)), ("TP5/SL3/3d", dict(tp=5, sl=3, H=3)),
            ("TP5/SL3/8d", dict(tp=5, sl=3, H=8)), ("TP8/SL4/10d", dict(tp=8, sl=4, H=10)),
            ("ATR 1.5x / 1x /5d", dict(tp=0, sl=0, H=5, atr_mult=(1.5, 1.0))),
            ("ATR 2x / 1x /5d", dict(tp=0, sl=0, H=5, atr_mult=(2.0, 1.0))),
            ("TP5/SL3/5d + breakeven@3%", dict(tp=5, sl=3, H=5, be=3)),
            ("TP6/SL3/7d + breakeven@3%", dict(tp=6, sl=3, H=7, be=3))]
for name, kw in variants:
    fn = lambda d, tp, sl, H, entry, kw=kw: general_labels(d, kw["tp"], kw["sl"], kw["H"], entry, kw.get("atr_mult"), kw.get("be"))
    ds = dataset(clean, panel, label_fn=fn)
    show(stats(run(ds, B), label=name))
