"""عميل TradingView بسيط (بديل مكتبة tvDatafeed اللي اتمسحت من GitHub).

بيفتح websocket على TradingView من غير تسجيل دخول ويجيب الشموع التاريخية.
نفس الواجهة: TvDatafeed().get_hist(symbol, exchange, interval, n_bars) → DataFrame
"""
from __future__ import annotations

import json
import random
import string
from enum import Enum

import pandas as pd
from websocket import create_connection

from . import config

WS_URL = "wss://data.tradingview.com/socket.io/websocket"
HEADERS = {"Origin": "https://data.tradingview.com"}


class Interval(Enum):
    in_15_minute = "15"
    in_30_minute = "30"
    in_1_hour = "60"
    in_daily = "1D"


def _sid(prefix: str) -> str:
    return prefix + "".join(random.choices(string.ascii_lowercase, k=12))


def _frame(func: str, params: list) -> str:
    msg = json.dumps({"m": func, "p": params}, separators=(",", ":"))
    return f"~m~{len(msg)}~m~{msg}"


def _split(raw: str) -> list[str]:
    """رسالة الـ websocket ممكن تبقى فيها كذا رسالة: ~m~len~m~payload~m~len~m~payload"""
    out, i = [], 0
    while raw.startswith("~m~", i):
        j = raw.index("~m~", i + 3)
        n = int(raw[i + 3:j])
        out.append(raw[j + 3:j + 3 + n])
        i = j + 3 + n
    return out


class TvDatafeed:
    def __init__(self, timeout: float = 20):
        self.timeout = timeout

    def get_hist(self, symbol: str, exchange: str, interval: Interval = Interval.in_daily,
                 n_bars: int = 5000) -> pd.DataFrame | None:
        ws = create_connection(WS_URL, header=HEADERS, timeout=self.timeout)
        try:
            cs = _sid("cs_")
            send = lambda f, p: ws.send(_frame(f, p))
            send("set_auth_token", ["unauthorized_user_token"])
            send("chart_create_session", [cs, ""])
            sym = json.dumps({"symbol": f"{exchange}:{symbol}", "adjustment": "splits", "session": "regular"})
            send("resolve_symbol", [cs, "sym_1", "=" + sym])
            send("create_series", [cs, "s1", "s1", "sym_1", interval.value, int(n_bars)])

            bars: dict[float, list] = {}
            while True:
                raw = ws.recv()
                for part in _split(raw):
                    if part.startswith("~h~"):          # heartbeat لازم يترد
                        ws.send(f"~m~{len(part)}~m~{part}")
                        continue
                    try:
                        msg = json.loads(part)
                    except ValueError:
                        continue
                    m = msg.get("m") if isinstance(msg, dict) else None
                    if m in ("timescale_update", "du"):
                        for b in msg["p"][1].get("s1", {}).get("s", []):
                            bars[b["v"][0]] = b["v"]
                    elif m in ("symbol_error", "series_error", "critical_error", "protocol_error"):
                        return None
                    elif m == "series_completed":
                        return self._to_df(bars, symbol, exchange)
        finally:
            try:
                ws.close()
            except Exception:
                pass

    @staticmethod
    def _to_df(bars: dict, symbol: str, exchange: str) -> pd.DataFrame | None:
        if not bars:
            return None
        rows = [v[:6] + [0.0] * (6 - len(v[:6])) for _, v in sorted(bars.items())]
        df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])
        # الوقت بتوقيت القاهرة من غير timezone (شمعة 10:00 = افتتاح الجلسة)
        t = pd.to_datetime(df.pop("time"), unit="s", utc=True)
        df.index = pd.DatetimeIndex(t.dt.tz_convert(config.TZ).dt.tz_localize(None), name="datetime")
        df.insert(0, "symbol", f"{exchange}:{symbol}")
        return df
