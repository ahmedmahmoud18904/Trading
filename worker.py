"""العامل اللي بيشتغل في الخلفية (من «جدولة المهام» في ويندوز كل ربع ساعة) — مش محتاج الصفحة تبقى مفتوحة.

كل مرة:
  1) أخبار جديدة من المصادر الموثوقة
  2) وقت السوق: تحديث الأسعار + الترتيب + تسجيل الترشيحات
  3) تنبيهات تليجرام: الفرص الساعة 2:00 · الهدف/الوقف لصفقاتك · خبر مهم عن سهم معاك أو مرشّح · الأسعار واقفة
  4) يوم الجمعة: لو الموديل عدّى عليه 30 يوم → إعادة تدريب تلقائية + تقرير صحة الموديل

    python worker.py            ← مرة واحدة (ده اللي الجدولة بتشغّله)
    python worker.py --force    ← يحدّث الأسعار حتى برا وقت السوق
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import traceback
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from egx_trader import backup, config, engine, forecast, journal, messages, model, news, notify, portfolio  # noqa: E402

LOG = config.DATA_DIR / "worker.log"


def log(msg: str):
    line = f"{pd.Timestamp.now(tz=config.TZ):%Y-%m-%d %H:%M:%S}  {msg}"
    try:
        if LOG.exists() and LOG.stat().st_size > 2_000_000:
            LOG.replace(LOG.with_suffix(".old.log"))
        with LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass
    print(line, flush=True)


def fmt_pct(v: float) -> str:
    return f"{v:+.1f}%"


PICKS_PATH = config.DATA_DIR / "today_picks.json"


def ensure_bot(s: dict):
    """البوت التفاعلي لازم يفضل شغال — لو نبضته وقفت أكتر من 3 دقايق نشغّله تاني (في الخلفية من غير شباك)."""
    if not notify.configured(s) or notify.bot_alive(180):
        return
    py = sys.executable
    if py.lower().endswith("python.exe"):
        py = py[:-10] + "pythonw.exe"
    flags = 0x00000008 | 0x00000200          # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    for extra in (0x01000000, 0):             # CREATE_BREAKAWAY_FROM_JOB عشان يفضل عايش بعد ما العامل يخلص
        try:
            subprocess.Popen([py, str(ROOT / "bot.py")], cwd=ROOT, creationflags=flags | extra, close_fds=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log("شغّلت البوت التفاعلي")
            return
        except OSError:
            continue


def scheduled(snapobj, s: dict, fc, now: pd.Timestamp, fr_ok: bool, complete: bool):
    """رسايل المواعيد: 9:35 الصبح · 1:45 مبدئي · 2:00 الفرص · 3:15 ملخص اليوم."""
    if not engine.is_trading_day(now):
        return
    mins, day = now.hour * 60 + now.minute, f"{now:%Y-%m-%d}"
    sdate = pd.Timestamp(snapobj["attrs"]["date"])
    today_snap = sdate.normalize() == now.tz_localize(None).normalize()

    if s["alert_picks"] and 9 * 60 + 25 <= mins <= 10 * 60 + 5:
        notify.send_once(s, f"morning:{day}", messages.morning(snapobj, fc), [[("🎯 فرص امبارح", "picks"), ("💼 صفقاتي", "trades")]])

    if s["alert_picks"] and 13 * 60 + 35 <= mins < 14 * 60 and today_snap and fr_ok:
        txt, btn = messages.picks(snapobj, s, fc, final=False)
        notify.send_once(s, f"prelim:{day}", txt, btn)

    # الفرص النهائية: مرة واحدة لما ترتيب النهارده يبقى نهائي (2:00) والأسعار طازة
    if s["alert_picks"] and complete and today_snap and fr_ok:
        txt, btn = messages.picks(snapobj, s, fc, final=True)
        if notify.send_once(s, f"picks:{sdate:%Y-%m-%d}", txt, btn):
            snap = snapobj["snap"]
            chosen = snap[snap["الحكم"].str.contains("صالح")].head(3)
            PICKS_PATH.write_text(json.dumps({"date": day, "picks": dict(zip(chosen["السهم"], chosen["السعر"].astype(float)))}),
                                  encoding="utf-8")
            log("اتبعتت فرص النهارده")

    if s["alert_picks"] and 15 * 60 + 5 <= mins <= 16 * 60 and today_snap:
        try:
            tp = json.loads(PICKS_PATH.read_text(encoding="utf-8"))
            tp = tp["picks"] if tp.get("date") == day else {}
        except (OSError, ValueError, KeyError):
            tp = {}
        notify.send_once(s, f"eod:{day}", messages.evening(snapobj, fc, tp), [[("💼 صفقاتي", "trades")]])

    # تقرير الأسبوع: الخميس (آخر يوم تداول) بعد الإقفال
    if s["alert_picks"] and now.dayofweek == 3 and 15 * 60 + 5 <= mins <= 17 * 60:
        _, rep = model.load("swing")
        h = engine.live_health(snapobj["clean"], rep or {})
        notify.send_once(s, f"weekly:{day}", messages.weekly(snapobj, fc, h, s))


def check_trades(state: dict, raw: pd.DataFrame, s: dict, plan: dict):
    atr = raw.set_index("symbol")["atr_pct"] if len(raw) else pd.Series(dtype=float)
    for t in portfolio.load():
        if t["status"] != "open":
            continue
        st = portfolio.status(t, state["clean"], plan, atr.get(t["symbol"]))
        if st["price"] is None:
            continue
        today = pd.Timestamp.now(tz=config.TZ).strftime("%Y-%m-%d")
        if st["color"] in ("red", "green", "orange"):
            trader = bool(s.get("thndr_trader"))
            how = {"red": ("" if trader else "\n👉 <b>الغي أمر الهدف الأول</b> (حاجز الأسهم) وبعدين بيع بأمر محدد قريب من السعر ده."),
                   "green": ("\n👉 أمر الهدف المفروض اتنفذ لوحده — اتأكد في ثاندر وسجّل البيع." if not trader
                             else "\n👉 الغي أمر الوقف وبيع عند الهدف."),
                   "orange": ("" if trader else "\n👉 لو هتبيع: الغي أمر الهدف الأول وبعدين بيع.")}[st["color"]]
            notify.send_once(s, f"trade:{t['id']}:{st['advice'][:12]}",
                             f"💼 <b>{t['symbol']}</b>: {st['advice']}\nالسعر دلوقتي {st['price']:.2f} "
                             f"({fmt_pct(st['pnl_pct'])}) · اشتريت بـ {t['entry_price']:.2f}{how}",
                             [[(f"💰 بعت {t['symbol']}", f"sell:{t['id']}"),
                               (f"📊 {t['symbol']}", f"stock:{t['symbol']}")]])
        if st["stop"] > t["stop"] + 1e-9:
            notify.send_once(s, f"trade:{t['id']}:stop:{st['stop']:.2f}",
                             f"🔒 <b>{t['symbol']}</b>: الوقف اتحدّث لـ <b>{st['stop']:.2f}</b> — "
                             + ("عدّل أمر الوقف عندك على ثاندر.\n" if s.get("thndr_trader")
                                else "مش محتاج تعمل حاجة على ثاندر — أنا اللي بقيت براقب الوقف الجديد.\n")
                             + "\n".join(st["notes"]))
        del today


def check_news(snap: pd.DataFrame, s: dict):
    """خبر جديد ومهم (نبرة واضحة) عن سهم معاك أو من أعلى 5 النهارده."""
    held = {t["symbol"] for t in portfolio.load() if t["status"] == "open"}
    top = set(snap.nsmallest(5, "الترتيب")["السهم"]) if "الترتيب" in snap else set()
    cut = pd.Timestamp.now(tz=config.TZ).tz_localize(None) - pd.Timedelta(hours=6)
    for sym in held | top:
        df = news.frame(sym)
        if df.empty:
            continue
        for _, n in df[df["ts"] >= cut].iterrows():
            if abs(n["tone"]) < 0.3 and not (n.get("bad") or n.get("earn_up") or n.get("earn_down") or n.get("div")):
                continue
            mood = "🟢" if n["tone"] > 0 else "🔴" if n["tone"] < 0 else "⚪"
            why = "معاك في صفقة" if sym in held else "من أعلى ترشيحات النهارده"
            tags = " · ".join(news.tags(n))
            link = f'\n<a href="{escape(str(n["link"]))}">افتح الخبر</a>' if str(n.get("link", "")).startswith("http") else ""
            notify.send_once(s, f"news:{sym}:{n['t'][:60]}",
                             f"{mood} <b>{sym}</b> ({why})\n{escape(str(n['t']))}\n<i>{escape(str(n['src']))}</i>"
                             f"{' · ' + tags if tags else ''}{link}", [[(f"📊 حلّل {sym}", f"stock:{sym}")]])


def maybe_retrain(s: dict):
    """الجمعة: لو الموديل أقدم من 30 يوم → تدريب جديد (بياخد حوالي نص ساعة) + تنبيه."""
    now = pd.Timestamp.now(tz=config.TZ)
    if now.dayofweek != 4 or not (10 <= now.hour <= 20):
        return
    _, rep = model.load("swing")
    trained = pd.Timestamp(rep.get("trained_at", "2000-01-01")).tz_localize(config.TZ)
    if (now - trained).days < 30 or not notify.once(f"retrain:{now:%Y-%m-%d}"):
        return
    log("إعادة تدريب شهرية...")
    backup.models()                                   # نسخة من الموديل الحالي قبل ما يتغيّر
    py = sys.executable.replace("pythonw.exe", "python.exe")
    for script in ("train.py", "train_forecast.py"):
        r = subprocess.run([py, script], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        log(f"{script}: exit {r.returncode}")
        if r.returncode != 0:
            notify.send(s, f"⚠️ التدريب الشهري وقع في {script} — الموديل القديم لسه شغال.")
            return
    _, rep = model.load("swing")
    notify.send(s, f"🧠 الموديل اتدرّب من جديد على آخر البيانات.\nقوة التمييز (AUC) في الاختبار: {rep['auc']:.3f}\n"
                   "افتح البرنامج تاني عشان يستخدم النسخة الجديدة.")


LAST_RUN = config.DATA_DIR / "worker_last_run.txt"


def check_missed(s: dict, now: pd.Timestamp):
    """لو الجهاز كان نايم/مقفول ساعة الترشيحات في يوم تداول → نقول بصراحة إن اليوم ده فاتنا."""
    try:
        prev = pd.Timestamp(LAST_RUN.read_text(encoding="utf-8").strip()).tz_convert(config.TZ)
    except (OSError, ValueError, TypeError):
        prev = None
    LAST_RUN.write_text(str(now), encoding="utf-8")
    if prev is None or (now - prev) < pd.Timedelta(minutes=40):
        return
    missed = []
    for day in pd.date_range(prev.normalize(), now.normalize(), freq="D"):
        t = day + pd.Timedelta(hours=14)                       # ساعة القرار
        if prev < t < now and engine.is_trading_day(t) and not (now.date() == t.date() and now.hour < 15):
            missed.append(t)
    hours = (now - prev).total_seconds() / 3600
    log(f"العامل ماشتغلش {hours:.1f} ساعة (من {prev:%Y-%m-%d %H:%M})" + (f" — فاتنا {len(missed)} يوم" if missed else ""))
    if missed and notify.configured(s):
        days = "، ".join(f"{d:%d/%m}" for d in missed)
        notify.send_once(s, f"missed:{missed[-1]:%Y-%m-%d}",
                         f"😴 <b>الكمبيوتر كان نايم الساعة 2:00</b> يوم {days}\n"
                         f"فاتنا الترشيحات والتنبيهات، وصفقات اليوم ده مش هتتسجّل في المحفظة الوهمية.\n"
                         f"الجهاز كان واقف من {prev:%d/%m %H:%M} لحد {now:%d/%m %H:%M}.\n"
                         "💡 خلي اللابتوب على الشاحن وغطاه مفتوح أيام التداول.")


def main(force: bool = False):
    s = engine.settings()
    now = pd.Timestamp.now(tz=config.TZ)
    try:
        check_missed(s, now)
    except Exception as e:
        log(f"فحص الأيام الفايتة وقع: {e}")
    try:
        b = backup.daily()
        if b:
            log(f"نسخة احتياطية: {b}")
    except Exception as e:
        log(f"النسخة الاحتياطية وقعت: {e}")
    try:
        n = news.poll_live()
        log(f"أخبار جديدة: {n}")
    except Exception as e:
        log(f"الأخبار وقعت: {e}")

    mins = now.hour * 60 + now.minute
    in_session = engine.is_trading_day(now) and 9 * 60 + 45 <= mins <= 15 * 60 + 15
    if in_session or force:
        ok = engine.refresh_prices()
        log("الأسعار اتحدّثت" if ok else "تحديث تاني شغال — هستخدم اللي اتكتب")
    state = engine.build_state()
    fr = engine.freshness(state, now)
    if not fr["ok"] and s["alert_health"] and in_session:
        notify.send_once(s, f"stale:{now:%Y-%m-%d}", f"⚠️ <b>الأسعار مش بتتحدّث</b>\n{fr['msg']}")

    swing, swing_rep = model.load("swing")
    fc = forecast.load()
    plan = (fc or {}).get("exit_plan") or {"target": config.SWING["target_pct"], "stop": config.SWING["stop_pct"]}
    snap, raw = engine.snapshot(state, swing, fc)
    sdate = pd.Timestamp(snap.attrs["date"])
    complete = engine.decision_complete(sdate, now)
    journal.record(snap, complete)
    try:                                   # التعلّم من المحفظة الوهمية — بيتطبّق من التحديث الجاي
        engine.save_learning(state["clean"])
    except Exception:
        log("التعلّم وقع:\n" + traceback.format_exc())
    engine.save_snapshot(snap, raw, state, fr)
    snapobj = engine.load_snapshot()

    ensure_bot(s)
    if snapobj is not None:
        scheduled(snapobj, s, fc, now, fr["ok"], complete)
    if s["alert_trades"]:
        check_trades(state, raw, s, plan)
    if s["alert_news"]:
        check_news(snap, s)

    # صحة الموديل: مرة في الأسبوع لو الأداء الحقيقي بقى أضعف من الاختبار
    h = engine.live_health(state["clean"], swing_rep)
    if h["level"] in ("warn", "bad") and s["alert_health"]:
        notify.send_once(s, f"health:{now:%G-%V}", f"🩺 <b>متابعة الأداء الحقيقي</b>\n{h['verdict']}\n"
                                                    f"كسبان {h['win']:.0%} (الاختبار {h['exp_win']:.0%}) · "
                                                    f"متوسط الصفقة {h['net']:+.2f}% (الاختبار {h['exp_net']:+.2f}%)")
    maybe_retrain(s)


if __name__ == "__main__":
    try:
        main(force="--force" in sys.argv)
    except Exception:
        log("وقع:\n" + traceback.format_exc())
        raise
