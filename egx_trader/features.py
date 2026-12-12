"""المؤشرات (features) + تعريف الهدف (Triple Barrier).

قاعدة ذهبية: كل feature بتتحسب من بيانات متاحة *قبل* لحظة القرار — مفيش أي نظرة للمستقبل.

نوعين:
  • يومي  (DAILY_FEATURES)   : سياق السهم لحد إغلاق امبارح — بيجاوب «السهم صالح النهارده؟»
  • لحظي (INTRADAY_FEATURES): اللي بيحصل جوه الجلسة — بيجاوب «أدخل دلوقتي؟»
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

MINUTES = {"15m": 15, "30m": 30, "1h": 60}
SESSION_MIN = 270  # 10:00 → 14:30


def bars_per_session(interval: str) -> int:
    return -(-SESSION_MIN // MINUTES[interval])


def last_entry_slot(interval: str) -> int:
    """آخر شمعة ينفع تدخل عند إغلاقها — لازم يفضل ≥ 45 دقيقة عشان الصفقة تلحق تشتغل."""
    return (SESSION_MIN - 45) // MINUTES[interval] - 1


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


# ═══════════════════════════ يومي ═══════════════════════════
DAILY_FEATURES = [
    "ret1", "ret3", "ret5", "ret10", "ret20", "ret60", "dist_ma20", "dist_ma50", "dist_ma200", "ma20_slope",
    "atr_pct", "vol20", "range_pct", "close_pos", "body_pct", "gap_prev", "rvol_d", "rvol_d5", "log_value20",
    "dist_high20", "dist_high60", "dist_high250", "dist_low20", "up_days10", "rsi14", "streak",
    "idx_ret1", "idx_ret5", "idx_ret20", "idx_dist_ma50", "rs5", "rs20", "xs_breadth", "xs_rank_ret5", "xs_rank_rvol",
    "xs_rank_ret1", "last_hr_ret", "vwap_dist_d", "dow",
]


def clean_daily(d: pd.DataFrame, intraday: pd.DataFrame | None) -> pd.DataFrame:
    """⚠️ TradingView بيحط «افتتاح» الشمعة اليومية للأسهم المصرية = إغلاق امبارح في ~86% من الأيام
    (مش سعر الافتتاح الحقيقي)، والـ high/low اليومي بيتلوّث بيه. فبنبني الشمعة اليومية من
    الشموع اللحظية (ساعة/ربع ساعة): الافتتاح/الأعلى/الأدنى/VWAP الحقيقيين، والإغلاق والحجم من اليومي.
    لو النهارده مش موجود في اليومي لسه (وسط الجلسة) بنبنيه من اللحظي."""
    d = d.copy()
    d.index = pd.DatetimeIndex(d.index).normalize()
    d = d[~d.index.duplicated(keep="last")][["close", "volume"]]
    cols = ["open", "high", "low", "last", "last_bar_open", "vwap"]
    if intraday is None or intraday.empty:
        d[cols] = np.nan
        return d
    day = intraday.index.normalize()
    g = intraday.groupby(day)
    pv = ((intraday["high"] + intraday["low"] + intraday["close"]) / 3 * intraday["volume"]).groupby(day).sum()
    # «آخر ساعة» = من شمعة الساعة 2 لحد القفل — نفس المعنى سواء الشموع ساعة أو ربع ساعة
    late = intraday[intraday.index.hour >= 14]
    agg = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "last": g["close"].last(), "vwap": pv / g["volume"].sum().replace(0, np.nan),
                        "last_bar_open": late.groupby(late.index.normalize())["open"].first(),
                        "i_volume": g["volume"].sum()})
    missing = agg.index.difference(d.index)
    if len(missing):
        d = pd.concat([d, pd.DataFrame({"close": agg.loc[missing, "last"],
                                        "volume": agg.loc[missing, "i_volume"]})]).sort_index()
    # الأيام اللي ليها شموع لحظية: الإغلاق والحجم منها (متطابقين مع اليومي، بس أحدث لو اليومي اتجاب وسط الجلسة)
    common = agg.index.intersection(d.index)
    d.loc[common, "close"] = agg.loc[common, "last"]
    d.loc[common, "volume"] = agg.loc[common, "i_volume"]
    d = d.join(agg.drop(columns="i_volume"), how="left")
    d["last_bar_open"] = d["last_bar_open"].fillna(d["open"])
    d["high"] = d[["high", "close"]].max(axis=1).where(d["high"].notna())
    d["low"] = d[["low", "close"]].min(axis=1).where(d["low"].notna())
    return d


def daily_features(d: pd.DataFrame) -> pd.DataFrame:
    """مؤشرات كل يوم محسوبة على إغلاقه. الصف D = اللي عرفناه بعد جلسة D (يُستخدم لليوم اللي بعده)."""
    d = d.copy()
    d.index = pd.DatetimeIndex(d.index).normalize()
    d = d[~d.index.duplicated(keep="last")]
    c, h, l, o, v = d["close"], d["high"], d["low"], d["open"], d["volume"]
    pc = c.shift()
    f = pd.DataFrame(index=d.index)
    for k in (1, 3, 5, 10, 20, 60):
        f[f"ret{k}"] = c.pct_change(k) * 100
    ma20, ma50, ma200 = c.rolling(20, min_periods=15).mean(), c.rolling(50, min_periods=35).mean(), c.rolling(200, min_periods=120).mean()
    f["dist_ma20"] = (c / ma20 - 1) * 100
    f["dist_ma50"] = (c / ma50 - 1) * 100
    f["dist_ma200"] = (c / ma200 - 1) * 100
    f["ma20_slope"] = (ma20 / ma20.shift(5) - 1) * 100
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    tr = tr.fillna((c - pc).abs())  # قبل ما يبقى فيه شموع ساعة: تقريب من الإغلاقات
    f["atr_pct"] = tr.rolling(14, min_periods=8).mean() / c * 100
    f["vol20"] = c.pct_change().rolling(20, min_periods=10).std() * 100
    f["range_pct"] = (h - l) / c * 100
    f["close_pos"] = (c - l) / (h - l).replace(0, np.nan)
    f["body_pct"] = (c / o - 1) * 100
    f["gap_prev"] = (o / pc - 1) * 100
    avgv = v.rolling(20, min_periods=10).mean().shift()
    f["rvol_d"] = v / avgv.replace(0, np.nan)
    f["rvol_d5"] = v.rolling(5).mean() / avgv.replace(0, np.nan)
    f["log_value20"] = np.log1p((c * v).rolling(20, min_periods=10).mean())
    f["dist_high20"] = (c / c.rolling(20, min_periods=10).max() - 1) * 100
    f["dist_high60"] = (c / c.rolling(60, min_periods=30).max() - 1) * 100
    f["dist_high250"] = (c / c.rolling(250, min_periods=120).max() - 1) * 100
    f["dist_low20"] = (c / c.rolling(20, min_periods=10).min() - 1) * 100
    f["up_days10"] = (c.diff() > 0).rolling(10).sum()
    f["rsi14"] = _rsi(c)
    sign = np.sign(c.diff()).fillna(0)
    grp = (sign != sign.shift()).cumsum()
    f["streak"] = sign.groupby(grp).cumsum()
    # حركة آخر الجلسة (مهمة جدًا لو هتشتري قبل القفل)
    f["last_hr_ret"] = (d["last"] / d["last_bar_open"] - 1) * 100 if "last_bar_open" in d else np.nan
    f["vwap_dist_d"] = (c / d["vwap"] - 1) * 100 if "vwap" in d else np.nan
    f["close"] = c
    return f


def index_daily(idx_d: pd.DataFrame | None) -> pd.DataFrame | None:
    if idx_d is None or idx_d.empty:
        return None
    x = daily_features(clean_daily(idx_d, None))
    return pd.DataFrame({"idx_ret1": x["ret1"], "idx_ret5": x["ret5"], "idx_ret20": x["ret20"],
                         "idx_dist_ma50": x["dist_ma50"]})


def add_cross_section(panel: pd.DataFrame, key: str) -> pd.DataFrame:
    """مقارنة السهم بباقي السوق في نفس اللحظة (key = عمود الوقت/اليوم)."""
    g = panel.groupby(key)
    panel["xs_breadth"] = g["ret1"].transform(lambda s: (s > 0).mean())
    panel["xs_rank_ret5"] = g["ret5"].rank(pct=True)
    panel["xs_rank_rvol"] = g["rvol_d"].rank(pct=True)
    panel["xs_rank_ret1"] = g["ret1"].rank(pct=True)
    return panel


def daily_panel(daily: dict[str, pd.DataFrame], idx_d: pd.DataFrame | None) -> pd.DataFrame:
    """كل الأسهم × كل الأيام، مع المؤشر والمقارنة بالسوق. الصف (D, سهم) = المعروف بعد إغلاق D.
    daily لازم تكون شموع «نضيفة» (clean_daily)."""
    idx_f = index_daily(idx_d)
    parts = []
    for sym, d in daily.items():
        if len(d) < 60:
            continue
        f = daily_features(d)
        if idx_f is not None:
            f = f.join(idx_f, how="left")
        else:
            f[["idx_ret1", "idx_ret5", "idx_ret20", "idx_dist_ma50"]] = np.nan
        f["rs5"] = f["ret5"] - f["idx_ret5"]
        f["rs20"] = f["ret20"] - f["idx_ret20"]
        f["symbol"] = sym
        parts.append(f)
    panel = pd.concat(parts)
    panel.index.name = "ctx_date"
    panel = panel.reset_index()
    return add_cross_section(panel, "ctx_date")


# ─────────── عوامل إضافية (من الأبحاث على السوق المصري) ───────────
EXTRA_FEATURES = [
    # تقويم: يوم الشهر / آخر الشهر / الشهر الهجري (رمضان وشوال ليهم أثر موثّق في مصر)
    "dom", "days_to_eom", "hijri_month", "is_ramadan",
    # القطاع: أداء القطاع وقوة السهم جوه قطاعه
    "grp_ret1", "grp_ret5", "grp_ret20", "rel_grp5", "rel_grp20", "grp_breadth",
    # حركات عنيفة / الحد الأقصى (أثر المغناطيس والمبالغة في رد الفعل)
    "max_ret10", "min_ret10", "n_big_up10", "n_big_dn10",
]


def _hijri_month(dates: pd.Series) -> pd.Series:
    from hijridate import Gregorian
    uniq = pd.Series(dates.unique())
    m = {d: Gregorian(d.year, d.month, d.day).to_hijri().month for d in uniq}
    return dates.map(m)


def add_extra_features(panel: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """panel = daily_panel(...). groups = سهم → قطاع."""
    p = panel
    nxt = p["ctx_date"] + pd.Timedelta(days=1)          # الجلسة اللي هنشتغل فيها تقريبًا
    p["dom"] = nxt.dt.day
    p["days_to_eom"] = (nxt + pd.offsets.MonthEnd(0) - nxt).dt.days
    p["hijri_month"] = _hijri_month(nxt.dt.normalize())
    p["is_ramadan"] = (p["hijri_month"] == 9).astype(float)
    p["grp"] = p["symbol"].map(groups).fillna("Other")
    g = p.groupby(["ctx_date", "grp"])
    for k in (1, 5, 20):
        p[f"grp_ret{k}"] = g[f"ret{k}"].transform("mean")
    p["rel_grp5"] = p["ret5"] - p["grp_ret5"]
    p["rel_grp20"] = p["ret20"] - p["grp_ret20"]
    p["grp_breadth"] = g["ret1"].transform(lambda x: (x > 0).mean())
    p = p.sort_values(["symbol", "ctx_date"])
    r = p.groupby("symbol")["ret1"]
    p["max_ret10"] = r.transform(lambda x: x.rolling(10, min_periods=3).max())
    p["min_ret10"] = r.transform(lambda x: x.rolling(10, min_periods=3).min())
    p["n_big_up10"] = r.transform(lambda x: (x >= 9).rolling(10, min_periods=3).sum())
    p["n_big_dn10"] = r.transform(lambda x: (x <= -9).rolling(10, min_periods=3).sum())
    return p


def attach_context(rows: pd.DataFrame, panel: pd.DataFrame, date_col: str = "date",
                   cols: list[str] | None = None, prefix: str = "") -> pd.DataFrame:
    """لكل (سهم، يوم D) هات سياق آخر يوم *قبل* D. مفيش نظرة لنفس اليوم."""
    cols = cols or DAILY_FEATURES
    use = [c for c in cols if c != "dow"]
    right = panel[["symbol", "ctx_date"] + use].sort_values("ctx_date")
    left = rows.reset_index().sort_values(date_col)
    m = pd.merge_asof(left, right, left_on=date_col, right_on="ctx_date", by="symbol",
                      allow_exact_matches=False, direction="backward")
    m = m.rename(columns={c: prefix + c for c in use})
    m = m.set_index(rows.index.name or "index").sort_index()
    return m


def swing_labels(d: pd.DataFrame, target_pct: float, stop_pct: float, horizon: int,
                 entry_mode: str = "next_open") -> pd.DataFrame:
    """القرار بعد إغلاق يوم D → شراء على افتتاح اليوم اللي بعده → خروج عند الهدف أو الوقف أو بعد horizon يوم.

    d = شموع نضيفة (clean_daily). الأيام اللي مالهاش افتتاح حقيقي (قبل بيانات الساعة) مش بتتحسب.
    لو الهدف والوقف اتلمسوا في نفس اليوم نعتبرها خسارة (تحفّظ).
    """
    # next_open: افتتاح بكرة الحقيقي · close: آخر سعر في جلسة النهارده (شراء في آخر دقايق الجلسة)
    entry = d["open"].shift(-1) if entry_mode == "next_open" else d["last"] if "last" in d else d["close"]
    tp, sl = entry * (1 + target_pct / 100), entry * (1 - stop_pct / 100)
    n = len(d)
    e, tpv, slv = entry.to_numpy(), tp.to_numpy(), sl.to_numpy()
    first_tp = np.full(n, 99)
    first_sl = np.full(n, 99)
    sl_fill = np.full(n, np.nan)   # سعر الخروج الفعلي بالوقف — لو فتح بفجوة تحت الوقف بتخرج بسعر الفتح (أوحش)
    tp_fill = np.full(n, np.nan)   # لو فتح بفجوة فوق الهدف: بنحسبها على الهدف بس (تحفّظ)
    corp = np.abs(e / d["close"].to_numpy() - 1) > 0.20
    for k in range(1, horizon + 1):
        o_k = d["open"].shift(-k).to_numpy()
        h, l = d["high"].shift(-k).to_numpy(), d["low"].shift(-k).to_numpy()
        prev_c = d["close"].shift(-k + 1).to_numpy()
        pending = (first_sl == 99) & (first_tp == 99)
        corp |= (np.abs(o_k / prev_c - 1) > 0.20) & pending
        corp |= np.isnan(h) & pending & ~np.isnan(d["close"].shift(-k).to_numpy())  # يوم ناقص بيانات ساعة
        new_sl = (l <= slv) & (first_sl == 99)
        first_sl[new_sl] = k
        sl_fill[new_sl] = np.minimum(slv, o_k)[new_sl]
        new_tp = (h >= tpv) & (first_tp == 99)
        first_tp[new_tp] = k
        tp_fill[new_tp] = tpv[new_tp]
    win = first_tp < first_sl
    lose = (first_sl <= first_tp) & (first_sl < 99)
    exit_close = d["close"].shift(-horizon).to_numpy()
    ret = np.where(win, (tp_fill / e - 1) * 100,
                   np.where(lose, (sl_fill / e - 1) * 100, (exit_close / e - 1) * 100))
    held = np.where(win, first_tp, np.where(lose, first_sl, horizon))
    out = pd.DataFrame({"label": win.astype(float), "trade_ret": ret, "days_held": held}, index=d.index)
    # آخر أيام مالهاش مستقبل كفاية + إجراءات الشركات (مجانية/تجزئة) جوه فترة الصفقة → مش عينات صالحة
    unresolved = ~(win | lose) & np.isnan(exit_close)
    out.loc[unresolved | np.isnan(e) | corp, ["label", "trade_ret"]] = np.nan
    return out


# ═══════════════════════════ لحظي ═══════════════════════════
INTRADAY_FEATURES = [
    "r1", "r2", "r4", "r8", "ret_open", "gap", "vwap_dist", "ema9_dist", "ema21_dist", "ema_spread",
    "rsi14_i", "bar_range_atr", "rvol", "bar_rvol", "range_pos", "day_high_dist", "or_high_dist",
    "or_low_dist", "slot", "dow", "idx_ret_open", "idx_r4", "idx_gap", "rel_strength",
    "xs_vwap_breadth", "xs_rank_ret_open", "xs_rank_rvol_i",
]
CONTEXT_FOR_INTRADAY = ["ret1", "ret5", "ret20", "dist_ma50", "dist_ma200", "atr_pct", "rvol_d", "log_value20",
                        "dist_high20", "dist_high250", "dist_low20", "rsi14", "close_pos", "xs_breadth",
                        "idx_ret5", "rs20"]
INTRADAY_ALL = INTRADAY_FEATURES + ["d_" + c for c in CONTEXT_FOR_INTRADAY]


def _intraday_base(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    df = df.copy()
    idx = df.index
    df["date"] = idx.normalize()
    df["slot"] = ((idx.hour * 60 + idx.minute) - 600) // minutes
    g = df.groupby("date", sort=False)
    df["day_open"] = g["open"].transform("first")
    df["cum_high"] = g["high"].cummax()
    df["cum_low"] = g["low"].cummin()
    df["cum_vol"] = g["volume"].cumsum()
    df["_pv"] = (df["high"] + df["low"] + df["close"]) / 3 * df["volume"]
    df["vwap"] = df.groupby("date", sort=False)["_pv"].cumsum() / df["cum_vol"].replace(0, np.nan)
    last_close = g["close"].last()
    df["prev_close"] = df["date"].map(last_close.shift(1))
    return df


def _slot_relative_volume(b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """RVOL: حجم النهارده لحد الشمعة دي ÷ متوسط نفس الوقت في آخر 20 يوم."""
    cum = b.pivot_table(index="date", columns="slot", values="cum_vol", aggfunc="last")
    bar = b.pivot_table(index="date", columns="slot", values="volume", aggfunc="last")
    cum_avg = cum.rolling(20, min_periods=5).mean().shift(1)
    bar_avg = bar.rolling(20, min_periods=5).mean().shift(1)
    key = pd.MultiIndex.from_arrays([b["date"], b["slot"]])
    ca = cum_avg.stack().reindex(key).to_numpy()
    ba = bar_avg.stack().reindex(key).to_numpy()
    rvol = b["cum_vol"].to_numpy() / np.where(ca > 0, ca, np.nan)
    bar_rvol = b["volume"].to_numpy() / np.where(ba > 0, ba, np.nan)
    return rvol, bar_rvol


def index_intraday(idx_df: pd.DataFrame | None, interval: str) -> pd.DataFrame | None:
    if idx_df is None or idx_df.empty:
        return None
    b = _intraday_base(idx_df, MINUTES[interval])
    return pd.DataFrame({"idx_ret_open": (b["close"] / b["day_open"] - 1) * 100,
                         "idx_r4": b["close"].pct_change(4) * 100,
                         "idx_gap": (b["day_open"] / b["prev_close"] - 1) * 100}, index=b.index)


def intraday_features(df: pd.DataFrame, interval: str, idx_feat: pd.DataFrame | None = None) -> pd.DataFrame:
    m = MINUTES[interval]
    b = _intraday_base(df, m)
    c = b["close"]
    f = pd.DataFrame(index=b.index)
    for k in (1, 2, 4, 8):
        f[f"r{k}"] = c.pct_change(k) * 100
    f["ret_open"] = (c / b["day_open"] - 1) * 100
    f["gap"] = (b["day_open"] / b["prev_close"] - 1) * 100
    f["vwap_dist"] = (c / b["vwap"] - 1) * 100
    ema9, ema21 = c.ewm(span=9, adjust=False).mean(), c.ewm(span=21, adjust=False).mean()
    f["ema9_dist"] = (c / ema9 - 1) * 100
    f["ema21_dist"] = (c / ema21 - 1) * 100
    f["ema_spread"] = (ema9 / ema21 - 1) * 100
    f["rsi14_i"] = _rsi(c)
    tr = pd.concat([b["high"] - b["low"], (b["high"] - c.shift()).abs(), (b["low"] - c.shift()).abs()], axis=1).max(axis=1)
    f["bar_range_atr"] = (b["high"] - b["low"]) / tr.rolling(14, min_periods=5).mean().replace(0, np.nan)
    f["rvol"], f["bar_rvol"] = _slot_relative_volume(b)
    rng = (b["cum_high"] - b["cum_low"]).replace(0, np.nan)
    f["range_pos"] = (c - b["cum_low"]) / rng
    f["day_high_dist"] = (c / b["cum_high"] - 1) * 100
    # نطاق الافتتاح = أول 30 دقيقة
    or_last = max(0, 30 // m - 1)
    orh = b["high"].where(b["slot"] <= or_last).groupby(b["date"]).transform("max")
    orl = b["low"].where(b["slot"] <= or_last).groupby(b["date"]).transform("min")
    ready = b["slot"] >= or_last
    f["or_high_dist"] = ((c / orh - 1) * 100).where(ready)
    f["or_low_dist"] = ((c / orl - 1) * 100).where(ready)
    f["slot"] = b["slot"]
    f["dow"] = b.index.dayofweek
    if idx_feat is not None:
        f = f.join(idx_feat, how="left")
        f["rel_strength"] = f["ret_open"] - f["idx_ret_open"]
    else:
        f[["idx_ret_open", "idx_r4", "idx_gap", "rel_strength"]] = np.nan
    # للعرض
    f["open"], f["high"], f["low"], f["close"], f["volume"] = b["open"], b["high"], b["low"], c, b["volume"]
    f["vwap"], f["ema9"], f["ema21"] = b["vwap"], ema9, ema21
    f["or_high"], f["or_low"] = orh.where(ready), orl.where(ready)
    f["date"] = b["date"]
    return f


def add_intraday_cross_section(panel: pd.DataFrame) -> pd.DataFrame:
    g = panel.groupby(level=0)
    panel["xs_vwap_breadth"] = g["vwap_dist"].transform(lambda s: (s > 0).mean())
    panel["xs_rank_ret_open"] = g["ret_open"].rank(pct=True)
    panel["xs_rank_rvol_i"] = g["rvol"].rank(pct=True)
    return panel


def triple_barrier(df: pd.DataFrame, interval: str, target_pct: float, stop_pct: float,
                   entry: str = "next_open") -> pd.DataFrame:
    """لو قررت تشتري عند إغلاق الشمعة دي: الهدف اتضرب قبل الوقف قبل نهاية الجلسة؟

    entry="next_open": الدخول على افتتاح الشمعة الجاية (واقعي — البيانات متأخرة وانت محتاج وقت تنفّذ).
    لو الهدف والوقف اتضربوا في نفس الشمعة بنعتبرها خسارة (تحفّظ).
    """
    date = df.index.normalize()
    g = df.groupby(date)
    shift = 1 if entry == "next_open" else 0
    entry_px = (g["open"].shift(-1) if shift else df["close"]).to_numpy()
    tp = entry_px * (1 + target_pct / 100)
    sl = entry_px * (1 - stop_pct / 100)
    n = len(df)
    first_tp = np.full(n, 99)
    first_sl = np.full(n, 99)
    last_close = g["close"].transform("last").to_numpy()
    for k in range(1, bars_per_session(interval) + 1):
        h = g["high"].shift(-k).to_numpy()
        l = g["low"].shift(-k).to_numpy()
        hit_sl = (l <= sl) & (first_sl == 99)
        hit_tp = (h >= tp) & (first_tp == 99)
        first_sl[hit_sl] = k
        first_tp[hit_tp] = k
    win = first_tp < first_sl
    lose = (first_sl <= first_tp) & (first_sl < 99)
    ret = np.where(win, target_pct, np.where(lose, -stop_pct, (last_close / entry_px - 1) * 100))
    out = pd.DataFrame({"label": win.astype(int), "trade_ret": ret}, index=df.index)
    out.loc[np.isnan(entry_px), ["label", "trade_ret"]] = np.nan  # مفيش شمعة بعدها
    return out


# ═══════════════ قرار الساعة 2:00 (قبل مزاد الإقفال) ═══════════════
DECISION_HOUR = 14   # بنقرر بالبيانات لحد 2:00، وبنشتري في مزاد/جلسة التداول على سعر الإقفال (2:15–2:30)


def early_bars(intraday: pd.DataFrame | None) -> pd.DataFrame:
    """ملخص كل يوم لحد الساعة 2:00 بس (السعر ساعتها، الأعلى/الأدنى/الحجم/VWAP لحد ساعتها، وافتتاح شمعة 1:00)."""
    if intraday is None or intraday.empty:
        return pd.DataFrame(columns=["e_close", "e_high", "e_low", "e_vol", "e_vwap", "e_open", "e_h13"])
    x = intraday[intraday.index.hour < DECISION_HOUR]
    day = x.index.normalize()
    g = x.groupby(day)
    pv = ((x["high"] + x["low"] + x["close"]) / 3 * x["volume"]).groupby(day).sum()
    h13 = x[x.index.hour == DECISION_HOUR - 1]
    return pd.DataFrame({"e_close": g["close"].last(), "e_high": g["high"].max(), "e_low": g["low"].min(),
                         "e_vol": g["volume"].sum(), "e_vwap": pv / g["volume"].sum().replace(0, np.nan),
                         "e_open": g["open"].first(),
                         "e_h13": h13.groupby(h13.index.normalize())["open"].first()})


def _asof(final: pd.Series, today: pd.Series, n: int, how: str) -> pd.Series:
    """نافذة n يوم: (n−1) أيام نهائية قبل النهارده + قيمة النهارده «لحد 2:00»."""
    prev = final.shift(1)
    if how == "sum":
        return prev.rolling(n - 1, min_periods=max(1, (n - 1) // 2)).sum() + today
    if how == "max":
        return np.maximum(prev.rolling(n - 1, min_periods=max(1, (n - 1) // 2)).max(), today)
    if how == "min":
        return np.minimum(prev.rolling(n - 1, min_periods=max(1, (n - 1) // 2)).min(), today)
    raise ValueError(how)


def daily_features_asof(d: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    """نفس DAILY_FEATURES بس محسوبة زي ما كانت الساعة 2:00 يوم D:
    تاريخ الأيام اللي فاتت نهائي، واليوم نفسه لحد 2:00 بس. d = clean_daily، e = early_bars."""
    d = d.join(e, how="left")      # التاريخ كله يفضل (للمتوسطات الطويلة) — بنشيل الأيام الناقصة في الآخر
    c, v = d["close"], d["volume"]                # نهائي (للأيام اللي فاتت)
    ec, eh, el, ev = d["e_close"], d["e_high"], d["e_low"], d["e_vol"]
    pc = c.shift(1)
    f = pd.DataFrame(index=d.index)
    for k in (1, 3, 5, 10, 20, 60):
        f[f"ret{k}"] = (ec / c.shift(k) - 1) * 100
    ma = {n: _asof(c, ec, n, "sum") / n for n in (20, 50, 200)}
    f["dist_ma20"], f["dist_ma50"], f["dist_ma200"] = [(ec / ma[n] - 1) * 100 for n in (20, 50, 200)]
    f["ma20_slope"] = (ma[20] / c.rolling(20, min_periods=15).mean().shift(5) - 1) * 100
    tr_final = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1).fillna((c - pc).abs())
    tr_today = pd.concat([eh - el, (eh - pc).abs(), (el - pc).abs()], axis=1).max(axis=1)
    f["atr_pct"] = _asof(tr_final, tr_today, 14, "sum") / 14 / ec * 100
    r_final = c.pct_change() * 100
    r_today = (ec / pc - 1) * 100
    s1 = _asof(r_final, r_today, 20, "sum")
    s2 = _asof(r_final ** 2, r_today ** 2, 20, "sum")
    f["vol20"] = np.sqrt(((s2 - s1 ** 2 / 20) / 19).clip(lower=0))
    f["range_pct"] = (eh - el) / ec * 100
    f["close_pos"] = (ec - el) / (eh - el).replace(0, np.nan)
    f["body_pct"] = (ec / d["e_open"] - 1) * 100
    f["gap_prev"] = (d["e_open"] / pc - 1) * 100
    avgv = v.rolling(20, min_periods=10).mean().shift(1)
    f["rvol_d"] = ev / avgv.replace(0, np.nan)              # حجم لحد 2:00 ÷ متوسط يوم كامل
    f["rvol_d5"] = _asof(v, ev, 5, "sum") / 5 / avgv.replace(0, np.nan)
    f["log_value20"] = np.log1p(_asof(c * v, ec * ev, 20, "sum") / 20)
    for n in (20, 60, 250):
        f[f"dist_high{n}"] = (ec / _asof(c, ec, n, "max") - 1) * 100
    f["dist_low20"] = (ec / _asof(c, ec, 20, "min") - 1) * 100
    f["up_days10"] = _asof((c.diff() > 0).astype(float), (ec > pc).astype(float), 10, "sum")
    # RSI: نكمّل المتوسطات الأسية من امبارح بحركة النهارده
    a = 1 / 14
    dlt = c.diff()
    up = dlt.clip(lower=0).ewm(alpha=a, adjust=False).mean().shift(1)
    dn = (-dlt.clip(upper=0)).ewm(alpha=a, adjust=False).mean().shift(1)
    dt = ec - pc
    up_t = up * (1 - a) + a * dt.clip(lower=0)
    dn_t = dn * (1 - a) + a * (-dt).clip(lower=0)
    f["rsi14"] = 100 - 100 / (1 + up_t / dn_t.replace(0, np.nan))
    sign = np.sign(c.diff()).fillna(0)
    streak = sign.groupby((sign != sign.shift()).cumsum()).cumsum().shift(1).fillna(0)
    st = np.sign(dt).fillna(0)
    f["streak"] = np.where(st == 0, 0, np.where(np.sign(streak) == st, streak + st, st))
    f["last_hr_ret"] = (ec / d["e_h13"] - 1) * 100
    f["vwap_dist_d"] = (ec / d["e_vwap"] - 1) * 100
    f["close"] = ec
    return f[ec.notna()]


def daily_panel_asof(clean: dict, intraday: dict, idx_clean: pd.DataFrame | None,
                     idx_intraday: pd.DataFrame | None) -> pd.DataFrame:
    """زي daily_panel بس «زي ما كان الساعة 2:00» — ده اللي بيتدرب عليه الموديل وبيتستخدم لايف."""
    idx_f = None
    if idx_clean is not None and idx_intraday is not None:
        xi = daily_features_asof(idx_clean, early_bars(idx_intraday))
        ic = idx_clean["close"]
        idx_f = pd.DataFrame({"idx_ret1": xi["ret1"], "idx_ret5": xi["ret5"], "idx_ret20": xi["ret20"],
                              "idx_dist_ma50": xi["dist_ma50"]})
    parts = []
    for sym, d in clean.items():
        if len(d) < 60 or sym not in intraday:
            continue
        f = daily_features_asof(d, early_bars(intraday[sym]))
        if f.empty:
            continue
        if idx_f is not None:
            f = f.join(idx_f, how="left")
        else:
            f[["idx_ret1", "idx_ret5", "idx_ret20", "idx_dist_ma50"]] = np.nan
        f["rs5"] = f["ret5"] - f["idx_ret5"]
        f["rs20"] = f["ret20"] - f["idx_ret20"]
        f["symbol"] = sym
        parts.append(f)
    panel = pd.concat(parts)
    panel.index.name = "ctx_date"
    return add_cross_section(panel.reset_index(), "ctx_date")
