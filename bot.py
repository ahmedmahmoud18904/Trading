"""البوت التفاعلي على تليجرام — تكلّمه من الموبايل وتاخد قرارك من غير ما تفتح البرنامج.

بيقرا «اللقطة» اللي العامل (worker.py) بيكتبها كل ربع ساعة → الرد في ثانية.
بيرد بس على الـ chats المتسجلة في الإعدادات (إنت وصاحبك). أي حد تاني بيتقاله «مش مسموح» وبيتحفظ
عشان تقدر تضيفه من الإعدادات لو هو صاحبك.

العامل بيشغّله لوحده لو مش شغال. تقدر تشغّله بإيدك:  python bot.py
"""
from __future__ import annotations

import os
import re
import sys
import time
import traceback
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from egx_trader import config, engine, forecast, lessons, messages, model, news, notify, portfolio  # noqa: E402

LOG = config.DATA_DIR / "bot.log"
MAX_LIFE_S = 20 * 3600          # بيقفل نفسه بعد 20 ساعة والعامل بيشغّله تاني (بيلقط أي موديل/كود جديد)
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫،", "0123456789.,")


def log(msg: str):
    try:
        if LOG.exists() and LOG.stat().st_size > 1_000_000:
            LOG.replace(LOG.with_suffix(".old.log"))
        with LOG.open("a", encoding="utf-8") as f:
            f.write(f"{pd.Timestamp.now(tz=config.TZ):%Y-%m-%d %H:%M:%S}  {msg}\n")
    except OSError:
        pass


def beat():
    notify.ALIVE_PATH.write_text(str(os.getpid()), encoding="utf-8")
    keep_awake()


def keep_awake():
    """في ساعات السوق بس (أيام التداول 9:15 – 15:30): الويندوز مايناموش — الشاشة عادي تطفي.
    برا الساعات دي بنرجّع الجهاز لإعداداته العادية."""
    if os.name != "nt":
        return
    import ctypes
    now = pd.Timestamp.now(tz=config.TZ)
    mins = now.hour * 60 + now.minute
    on = engine.is_trading_day(now) and 9 * 60 + 15 <= mins <= 15 * 60 + 30
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except (AttributeError, OSError):
        pass


class Bot:
    def __init__(self):
        self.s = engine.settings()
        self.swing, self.swing_rep = model.load("swing")
        self.fc = forecast.load()
        self.plan = messages.plan_of(self.fc)
        self.wait: dict[str, tuple[str, str]] = {}      # chat → (نوع، قيمة): مستني سعر/كمية
        self._snap, self._snap_mtime = None, 0.0

    # ───────── أدوات ─────────
    def snap(self):
        try:
            m = engine.SNAP_PATH.stat().st_mtime
        except OSError:
            return None
        if m != self._snap_mtime:
            self._snap, self._snap_mtime = engine.load_snapshot(), m
        return self._snap

    def reply(self, chat, text, buttons=None):
        notify.send_to(self.s["tg_token"], chat, text, buttons)

    def others(self, chat, text):
        for c in notify._chats(self.s):
            if c != str(chat):
                notify.send_to(self.s["tg_token"], c, text)

    @staticmethod
    def nums(text: str) -> list[float]:
        return [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", text.translate(_AR_DIGITS))]

    def no_data(self, chat):
        self.reply(chat, "⏳ البيانات لسه بتتجهز — العامل بيحدّثها كل ربع ساعة. جرّب كمان شوية.")

    # ───────── الصفقات ─────────
    def do_buy(self, chat, who, sym, price, qty):
        if price <= 0 or qty <= 0:
            return self.reply(chat, "السعر والكمية لازم يبقوا أكبر من صفر.")
        snap = self.snap()
        if snap is not None and sym in set(snap["snap"]["السهم"]):
            last = float(snap["snap"].set_index("السهم").loc[sym, "السعر"])
            if not (0.5 * last <= price <= 1.5 * last):
                return self.reply(chat, f"⚠️ السعر {price:g} بعيد جدًا عن آخر سعر ({last:.2f}) — اتأكد وابعته تاني.")
        today = str(pd.Timestamp.now(tz=config.TZ).date())
        portfolio.add(sym, price, int(qty), today, target_pct=self.plan["target"], stop_pct=self.plan["stop"])
        tp, sl = price * (1 + self.plan["target"] / 100), price * (1 - self.plan["stop"] / 100)
        txt = (f"✅ <b>اتسجّلت: {sym}</b> {int(qty):,} سهم × {price:g} = {price * qty:,.0f} ج\n"
               f"🎯 الهدف {tp:.2f} · 🛑 الوقف {sl:.2f}\n\n"
               + messages.exit_instructions(sym, price, tp, sl, self.s))
        if self.plan.get("be_at"):
            txt += f"\n\n🔒 لو وصل {price * (1 + self.plan['be_at'] / 100):.2f} الوقف بيطلع لـ {price:g} (سعر شراك) — هبعتلك."
        txt += f"\nأقصى مدة {config.SWING['horizon']} جلسات — هتابعها وأبعتلك."
        cost = engine.round_trip_cost_pct(price * qty, bool(self.s.get("thndr_trader")))
        txt += f"\n🧾 رسوم ثاندر (شراء+بيع) ≈ {cost:.2f}% = {cost * price * qty / 100:,.0f} ج — يعني محتاج السهم يطلع {cost:.2f}% عشان تتعادل."
        sl = engine.slippage([{"entry_date": today, "symbol": sym, "entry_price": price}])
        if sl["n"]:
            x = sl["rows"][0]
            v = x["slip"]
            txt += (f"\n🎯 سعر الترشيح كان {x['pick']:.2f} — اشتريت "
                    + ("بنفس السعر تقريبًا 👌" if abs(v) < 0.15 else f"{'أغلى' if v > 0 else 'أرخص'} بـ {abs(v):.2f}%")
                    + (" (حاول تستخدم أمر محدد السعر)" if v >= 0.5 else ""))
        self.reply(chat, txt, [[("💼 صفقاتي", "trades")]])
        self.others(chat, f"ℹ️ {escape(who)} سجّل شراء <b>{sym}</b> {int(qty):,} × {price:g}")
        log(f"buy {sym} {price} {qty} by {chat}")

    def open_trade(self, sym):
        return next((t for t in portfolio.load() if t["status"] == "open" and t["symbol"] == sym), None)

    def do_sell(self, chat, who, trade_id, price):
        t = next((t for t in portfolio.load() if t["id"] == trade_id and t["status"] == "open"), None)
        if t is None:
            return self.reply(chat, "الصفقة دي مش مفتوحة (يمكن اتقفلت قبل كده).")
        if price <= 0:
            return self.reply(chat, "سعر البيع لازم يبقى أكبر من صفر.")
        portfolio.close(trade_id, price)
        trader = bool(self.s.get("thndr_trader"))
        fees = engine.side_fee(t["entry_price"] * t["qty"], trader) + engine.side_fee(price * t["qty"], trader)
        money = (price - t["entry_price"]) * t["qty"] - fees
        pnl = money / (t["entry_price"] * t["qty"]) * 100
        mood = "🟢" if pnl > 0 else "🔴"
        snap = self.snap()
        lesson = lessons.after_trade(t, price, snap["clean"] if snap else {}, self.plan, pnl)
        self.reply(chat, f"{mood} <b>اتقفلت {t['symbol']}</b> بـ {price:g}\n"
                         f"صافي بعد رسوم ثاندر ({fees:,.1f} ج): {pnl:+.2f}% ≈ {money:+,.0f} ج\n\n{lesson}",
                   [[("📚 اتعلّم أكتر", "learn")]])
        self.others(chat, f"ℹ️ {escape(who)} قفل <b>{t['symbol']}</b> بـ {price:g} ({pnl:+.1f}%)")
        log(f"sell {t['symbol']} {price} by {chat}")

    def ask_sell(self, chat, t):
        snap = self.snap()
        last = None
        d = (snap or {}).get("clean", {}).get(t["symbol"]) if snap is not None else None
        if d is not None and len(d):
            last = float(d["close"].iloc[-1])          # نفس السعر اللي في «صفقاتي»
        self.wait[str(chat)] = ("sell", t["id"])
        btn = [[(f"✅ بعت بـ {last:.2f}", f"sellok:{t['id']}:{last:.3f}")]] if last else None
        self.reply(chat, f"💰 بيع <b>{t['symbol']}</b> — ابعت السعر اللي بعت بيه"
                         + (f"، أو دوس الزرار لو بعت بآخر سعر ({last:.2f})" if last else ""), btn)

    # ───────── الرسايل ─────────
    def handle_text(self, chat, who, text):
        raw_t = text.strip()
        t = raw_t.translate(_AR_DIGITS)
        low = news._norm(t).lower().lstrip("/")
        key = str(chat)

        # مستني رد على «اشتريت» أو «بعت»
        if key in self.wait and re.fullmatch(r"[\d.,\s×xX*@]+(?:ج|جنيه)?\s*", t):
            kind, val = self.wait.pop(key)
            n = self.nums(t)
            if kind == "buy":
                if len(n) < 2:
                    self.wait[key] = (kind, val)
                    return self.reply(chat, "ابعت السعر والكمية مع بعض، مثلًا: <code>52.3 200</code>")
                return self.do_buy(chat, who, val, n[0], n[1])
            return self.do_sell(chat, who, val, n[0])
        self.wait.pop(key, None)

        if low in ("start", "help", "مساعده", "الاوامر", "اوامر", "?", "؟"):
            return self.reply(chat, messages.HELP, [[("🎯 فرص", "picks"), ("💼 صفقاتي", "trades"), ("🌡️ السوق", "market")],
                                                    [("📚 اتعلّم", "learn")]])
        if low in ("اتعلم", "تعلم", "learn", "دروس", "دليل"):
            return self.reply(chat, *lessons.guide_index())

        snap = self.snap()
        if snap is None:
            return self.no_data(chat)

        if low in ("بروفه", "بروفا", "rehearsal", "تجربه يوم"):
            for msg in messages.rehearsal(snap, self.s, self.fc):
                self.reply(chat, msg)
                time.sleep(0.6)
            return None
        if low in ("فرص", "الفرص", "picks", "today", "النهارده", "ترشيحات", "اشتري ايه"):
            return self.picks(chat)
        if low in ("صفقاتي", "صفقات", "trades", "محفظتي"):
            txt, btn = messages.trades(snap, self.fc)
            return self.reply(chat, txt, btn)
        if low in ("السوق", "سوق", "market"):
            return self.reply(chat, messages.market(snap), [[("🎯 فرص", "picks")]])
        if low in ("النتايج", "النتائج", "results", "التجربه"):
            return self.reply(chat, messages.results(engine.live_health(snap["clean"], self.swing_rep),
                                                     messages.paper_text(snap["clean"], self.s)))

        m = re.match(r"^(?:/)?(?:اخبار|خبر|news)\s+(.+)$", low)
        if m:
            sym = messages.resolve(t.split(None, 1)[1], snap["snap"])
            return self.reply(chat, messages.news_list(sym) if sym else "مش لاقي السهم ده — اكتب الرمز (مثلًا TMGH).")

        m = re.match(r"^(?:/)?(?:اشتريت|شريت|buy)\s+(.+)$", low)
        if m:
            rest = t.split(None, 1)[1]
            sym = messages.resolve(re.sub(r"[\d.,]+", " ", rest), snap["snap"])
            if not sym:
                return self.reply(chat, "مش لاقي السهم — اكتب كده: <code>اشتريت TMGH 52.3 200</code>")
            n = self.nums(rest)
            if len(n) >= 2:
                return self.do_buy(chat, who, sym, n[0], n[1])
            self.wait[key] = ("buy", sym)
            return self.reply(chat, f"🛒 <b>{sym}</b> — ابعت السعر والكمية، مثلًا: <code>52.3 200</code>")

        m = re.match(r"^(?:/)?(?:بعت|بيع|sell|sold)\s+(.+)$", low)
        if m:
            rest = t.split(None, 1)[1]
            sym = messages.resolve(re.sub(r"[\d.,]+", " ", rest), snap["snap"])
            tr = self.open_trade(sym) if sym else None
            if tr is None:
                return self.reply(chat, "مفيش صفقة مفتوحة على السهم ده. ابعت «صفقاتي» تشوف المفتوح.")
            n = self.nums(rest)
            return self.do_sell(chat, who, tr["id"], n[0]) if n else self.ask_sell(chat, tr)

        sym = messages.resolve(t, snap["snap"])
        if sym:
            return self.stock(chat, sym)
        self.reply(chat, "مش فاهم 🤔 — اكتب اسم سهم أو رمزه، أو «فرص» / «صفقاتي» / «السوق»، أو «مساعدة».")

    def picks(self, chat):
        snap = self.snap()
        final = engine.decision_complete(pd.Timestamp(snap["attrs"]["date"]))
        txt, btn = messages.picks(snap, self.s, self.fc, final=final)
        self.reply(chat, txt, btn)

    def stock(self, chat, sym):
        txt, btn = messages.stock(sym, self.snap(), self.s, self.fc, self.swing)
        self.reply(chat, txt, btn)

    def handle_callback(self, chat, who, data):
        snap = self.snap()
        kind, _, arg = data.partition(":")
        if kind == "learn":
            return self.reply(chat, *(lessons.guide_page(int(arg)) if arg.isdigit() else lessons.guide_index()))
        if kind in ("picks", "trades", "market") or snap is None:
            if snap is None:
                return self.no_data(chat)
            return self.handle_text(chat, who, {"picks": "فرص", "trades": "صفقاتي", "market": "السوق"}[kind])
        if kind == "stock" and arg in set(snap["snap"]["السهم"]):
            return self.stock(chat, arg)
        if kind == "news":
            return self.reply(chat, messages.news_list(arg))
        if kind == "exec":
            sym, _, step = arg.partition(":")
            return self.reply(chat, *messages.exec_steps(sym, int(step or 0), snap, self.s, self.fc))
        if kind == "skip":
            self.wait.pop(str(chat), None)
            return self.reply(chat, f"👌 تمام — سيبنا <b>{escape(arg)}</b>. عدم المطاردة قرار صح؛ الفلوس مستنياك لفرصة جاية.\n"
                                    "<i>مش هيتسجّل كصفقة.</i>")
        if kind == "buy":
            self.wait[str(chat)] = ("buy", arg)
            p = float(snap["snap"].set_index("السهم").loc[arg, "السعر"]) if arg in set(snap["snap"]["السهم"]) else None
            return self.reply(chat, f"🛒 <b>{arg}</b> — ابعت السعر اللي اتنفذ بيه والكمية"
                                    + (f"، مثلًا: <code>{p:.2f} 100</code>" if p else "")
                                    + "\n<i>(من صفحة الأوامر في ثاندر — السعر الفعلي مش اللي كتبته في الأمر)</i>")
        if kind == "sell":
            t = next((t for t in portfolio.load() if t["id"] == arg and t["status"] == "open"), None)
            return self.ask_sell(chat, t) if t else self.reply(chat, "الصفقة دي اتقفلت خلاص.")
        if kind == "sellok":
            tid, _, price = arg.partition(":")
            self.wait.pop(str(chat), None)
            return self.do_sell(chat, who, tid, float(price))

    # ───────── اللفة الأساسية ─────────
    def run(self):
        token = self.s["tg_token"]
        notify.call(token, "setMyCommands", commands=[
            {"command": "picks", "description": "فرص النهارده"},
            {"command": "trades", "description": "صفقاتي"},
            {"command": "market", "description": "حالة السوق"},
            {"command": "results", "description": "نتايج فترة التجربة"},
            {"command": "learn", "description": "اتعلّم — دروس للمبتدئين"},
            {"command": "rehearsal", "description": "بروفة يوم تداول كامل"},
            {"command": "help", "description": "الأوامر"}])
        offset, born = None, time.time()
        log(f"البوت اشتغل (pid {os.getpid()})")
        while time.time() - born < MAX_LIFE_S:
            beat()
            r = notify.call(token, "getUpdates", http_timeout=70, timeout=50, offset=offset,
                            allowed_updates=["message", "callback_query"])
            if not r.get("ok"):
                if r.get("error_code") == 409:          # نسخة تانية شغالة
                    log("في نسخة تانية من البوت شغالة — هقفل")
                    return
                time.sleep(10)
                continue
            self.s = engine.settings()                   # لو ضفت صاحبك من الإعدادات يشتغل على طول
            for u in r.get("result", []):
                offset = u["update_id"] + 1
                try:
                    self.dispatch(u)
                except Exception:
                    log("خطأ:\n" + traceback.format_exc())
        log("البوت قفل نفسه (إعادة تشغيل دورية)")

    def dispatch(self, u):
        cq = u.get("callback_query")
        msg = u.get("message") or (cq or {}).get("message") or {}
        chat = (msg.get("chat") or {}).get("id")
        frm = (cq or msg).get("from") or {}
        who = frm.get("first_name") or frm.get("username") or "حد"
        if chat is None:
            return
        if cq:
            notify.call(self.s["tg_token"], "answerCallbackQuery", callback_query_id=cq["id"])
        if not notify.authorized(self.s, chat):
            notify.add_pending(chat, who)
            log(f"رسالة من chat مش متسجل: {chat} ({who})")
            return self.reply(chat, "🔒 البوت ده خاص. لو إنت صاحب البرنامج، ضيف الرقم ده من الإعدادات:\n"
                                    f"<code>{chat}</code>")
        if cq:
            return self.handle_callback(chat, who, cq.get("data", ""))
        if msg.get("text"):
            return self.handle_text(chat, who, msg["text"])


def main():
    if notify.bot_alive(120):
        try:
            other = int(notify.ALIVE_PATH.read_text())
        except (OSError, ValueError):
            other = -1
        if other != os.getpid():
            print("البوت شغال بالفعل.")
            return
    s = engine.settings()
    if not notify.configured(s):
        print("تليجرام مش متظبط في الإعدادات.")
        return
    Bot().run()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("وقع:\n" + traceback.format_exc())
        raise
