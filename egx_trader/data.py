"""جلب البيانات من TradingView مع كاش على الديسك.

الفواصل المتاحة من غير تسجيل (حد ~5000 شمعة):
  15m ≈ 14 شهر · 30m ≈ من 2024 · 1h ≈ من 2022 · 1d ≈ من 2006
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from . import config

logging.getLogger("tvDatafeed").setLevel(logging.CRITICAL)
logging.getLogger("tvDatafeed.main").setLevel(logging.CRITICAL)

BARS_PER_DAY = {"15m": 18, "30m": 9, "1h": 5, "1d": 1}
UNIVERSE_PATH = config.DATA_DIR / "universe.json"

_local = threading.local()


def _client():
    # TvDatafeed بيحتفظ بالـ websocket جوه الأوبجكت، فكل thread لازم يبقى ليه نسخته
    if getattr(_local, "tv", None) is None:
        from .tv import TvDatafeed
        _local.tv = TvDatafeed()
    return _local.tv


def _interval(interval: str):
    from .tv import Interval
    return {"15m": Interval.in_15_minute, "30m": Interval.in_30_minute,
            "1h": Interval.in_1_hour, "1d": Interval.in_daily}[interval]


def _fetch(symbol: str, interval: str, n_bars: int, retries: int = 4) -> pd.DataFrame | None:
    for attempt in range(retries):
        try:
            df = _client().get_hist(symbol, config.EXCHANGE, interval=_interval(interval), n_bars=n_bars)
            if df is not None and len(df):
                df = df[["open", "high", "low", "close", "volume"]].copy()
                df.index = pd.DatetimeIndex(df.index).tz_localize(None)
                return df[~df.index.duplicated(keep="last")].sort_index()
        except Exception:
            _local.tv = None  # websocket بايظ — ابدأ واحد جديد
        time.sleep(0.25 * (attempt + 1))
    return None


def _cache_path(symbol: str, interval: str):
    return config.DATA_DIR / f"{symbol}_{interval}.pkl"


def load_cached(symbol: str, interval: str = "15m") -> pd.DataFrame | None:
    p = _cache_path(symbol, interval)
    return pd.read_pickle(p) if p.exists() else None


def update(symbol: str, interval: str = "15m", full: bool = False) -> pd.DataFrame | None:
    """يحدّث الكاش: أول مرة يجيب أقصى تاريخ، بعد كده الشموع الناقصة بس ويدمجهم."""
    cached = None if full else load_cached(symbol, interval)
    if cached is None or cached.empty:
        n = 5000
    else:
        days_missing = max(1, (pd.Timestamp.now(tz=config.TZ).tz_localize(None) - cached.index[-1]).days + 1)
        n = min(5000, (days_missing + 3) * BARS_PER_DAY[interval] + 20)
    fresh = _fetch(symbol, interval, n)
    if fresh is None:
        return cached
    df = fresh if cached is None else pd.concat([cached, fresh])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_pickle(_cache_path(symbol, interval))
    return df


def update_many(symbols, interval: str = "15m", workers: int = 4, progress=None) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {s: ex.submit(update, s, interval) for s in symbols}
        for s, f in futs.items():
            try:
                df = f.result()
            except Exception:
                df = load_cached(s, interval)
            if df is not None and len(df):
                out[s] = df
            done += 1
            if progress:
                progress(done / len(symbols), s)
    return out


def load_all(symbols, interval: str = "15m") -> dict[str, pd.DataFrame]:
    out = {}
    for s in symbols:
        df = load_cached(s, interval)
        if df is not None and len(df):
            out[s] = df
    return out


# ───────────── قائمة الأسهم (من TradingView Scanner) ─────────────
def refresh_universe(min_value_mn: float = config.MIN_VALUE_MN) -> list[str]:
    """أسهم البورصة المصرية المتاحة على ثاندر (بالجنيه بس — ثاندر مش بيدعم الأسهم المقيّدة بالدولار)
    اللي متوسط قيمة تداولها ≥ min_value_mn مليون جنيه."""
    body = {"columns": ["name", "description", "close", "average_volume_30d_calc", "sector", "industry", "currency"],
            "range": [0, 500], "filter": [{"left": "type", "operation": "equal", "right": "stock"}],
            "sort": {"sortBy": "Value.Traded", "sortOrder": "desc"}}
    r = requests.post("https://scanner.tradingview.com/egypt/scan", json=body, timeout=20)
    r.raise_for_status()
    rows = []
    for item in r.json()["data"]:
        name, desc, close, avgvol, sector, industry, currency = item["d"]
        value_mn = (close or 0) * (avgvol or 0) / 1e6
        if value_mn >= min_value_mn and is_regular(name) and currency == "EGP":
            rows.append({"symbol": name, "desc": desc, "value_mn": round(value_mn, 1),
                         "sector": sector or "Other", "industry": industry or "Other"})
    UNIVERSE_PATH.write_text(json.dumps({"updated": str(pd.Timestamp.now(tz=config.TZ)), "stocks": rows},
                                        ensure_ascii=False, indent=1), encoding="utf-8")
    return [x["symbol"] for x in rows]


def is_regular(symbol: str) -> bool:
    """رموز الأسهم العادية حروف بس (COMI، VLMRA). الرموز اللي شكلها ISIN زي EGS3I0S1C019
    دي حقوق اكتتاب/أوراق خاصة — مش بتظهر كسهم عادي في تطبيقات زي ثاندر."""
    return bool(re.fullmatch(r"[A-Z]{2,6}", symbol))


def universe() -> list[str]:
    if UNIVERSE_PATH.exists():
        stocks = json.loads(UNIVERSE_PATH.read_text(encoding="utf-8"))["stocks"]
        return [x["symbol"] for x in stocks if is_regular(x["symbol"])]
    try:
        return refresh_universe()
    except Exception:
        return list(config.UNIVERSE)


THNDR_HIDE_PATH = config.DATA_DIR / "thndr_hidden.json"


def thndr_hidden() -> list[str]:
    """أسهم المستخدم شالها بنفسه لأنها مش ظاهرة عنده في ثاندر."""
    if THNDR_HIDE_PATH.exists():
        return json.loads(THNDR_HIDE_PATH.read_text(encoding="utf-8"))
    return []


def set_thndr_hidden(symbols) -> None:
    THNDR_HIDE_PATH.write_text(json.dumps(sorted(set(symbols)), ensure_ascii=False), encoding="utf-8")


def thndr_universe() -> list[str]:
    hidden = set(thndr_hidden())
    return [s for s in universe() if s not in hidden]


def sectors() -> dict[str, str]:
    if UNIVERSE_PATH.exists():
        return {x["symbol"]: x.get("sector", "Other") for x in json.loads(UNIVERSE_PATH.read_text(encoding="utf-8"))["stocks"]}
    return {}


def english_names() -> dict[str, str]:
    if UNIVERSE_PATH.exists():
        return {x["symbol"]: x["desc"] for x in json.loads(UNIVERSE_PATH.read_text(encoding="utf-8"))["stocks"]}
    return {}
