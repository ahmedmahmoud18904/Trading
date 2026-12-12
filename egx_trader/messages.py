"""نصوص رسايل تليجرام — بيستخدمها البوت (لما تسأله) والعامل (التنبيهات في مواعيدها). نفس المعلومة في الحالتين."""
from __future__ import annotations

import re
from html import escape

import numpy as np
import pandas as pd

from . import config, engine, news, portfolio, signals

C = config.SWING


def p2(v) -> str:
    return f"{v:+.1f}%"


def plan_of(fc) -> dict:
    return (fc or {}).get("exit_plan") or {"name": "الخطة الأساسية", "target": C["target_pct"], "stop": C["stop_pct"]}


def _when_note(snapobj) -> str:
    """تنبيه لو الترتيب مش بتاع النهارده أو لسه مبدئي."""
    now = pd.Timestamp.now(tz=config.TZ).tz_localize(None)
    sdate = pd.Timestamp(snapobj["attrs"]["date"])
    if not snapobj["fresh"]["ok"]:
        return "⛔ <b>الأسعار مش محدّثة — متاخدش قرار دلوقتي.</b>\n" + snapobj["fresh"]["msg"]
    if sdate.normalize() < now.normalize():
        return f"🕑 الترتيب ده من جلسة {sdate:%Y-%m-%d} اللي خلصت — الشراء بيبقى في نفس يوم الترشيح بين 2:00 و2:25."
    if now.hour < 14:
        return "⏳ الترتيب <b>مبدئي</b> — النهائي الساعة 2:00."
    if now.hour * 60 + now.minute <= 14 * 60 + 25:
        return "✅ <b>ده وقت الشراء</b> — لحد 2:25."
    return "الجلسة خلصت — الترتيب ده نهائي للنهارده."


def resolve(text: str, snap: pd.DataFrame) -> str | None:
    """رمز السهم من كلام المستخدم: TMGH أو «طلعت مصطفى»."""
    syms = set(snap["السهم"])
    for tok in re.findall(r"[A-Za-z]{2,6}", text or ""):
        if tok.upper() in syms:
            return tok.upper()
    hit = [s for s in news.companies_in(text) if s in syms]
    if hit:
        return hit[0]
    t = (text or "").strip()
    if len(t) >= 3:
        m = snap[snap["الاسم"].astype(str).str.contains(re.escape(t), case=False)]
        if len(m):
            return m.iloc[0]["السهم"]
    return None


def stake_for(s: dict, snapobj, risk_label: str = "") -> tuple[float, str]:
    mult, why = snapobj["regime"]["mult"], []
    if snapobj["regime"]["weak"]:
        why.append("السوق ضعيف")
    if "🔥" in str(risk_label):
        mult *= 0.5
        why.append("مخاطرة السهم عالية")
    return engine.stake_amount(s, mult), (" (مبلغ أقل: " + " + ".join(why) + ")") if why else ""


def money_lines(r: pd.Series, order_value: float, s: dict) -> list[str]:
    """المخاطرة + الربح المتوقع بعد رسوم ثاندر الحقيقية لمبلغ صفقتك + السيولة."""
    out = []
    trader = bool(s.get("thndr_trader"))
    if order_value > 0:
        cost = engine.round_trip_cost_pct(order_value, trader)
        fee_txt = f"الرسوم (شراء+بيع) ≈ {cost:.2f}% = {cost * order_value / 100:,.0f} ج"
        if pd.notna(r.get("الربح المتوقع %")):
            e = engine.exp_for_size(float(r["الربح المتوقع %"]), order_value, trader)
            per = float(r["السعر"]) * e / 100
            out.append(f"{r['المخاطرة']} · الربح المتوقع بعد الرسوم {per:+.2f} ج/سهم ({e:+.2f}%)")
            if e <= 0:
                fee_txt += " — ⚠️ <b>أكبر من المكسب المتوقع</b>"
        out.append("🧾 " + fee_txt)
        liq = engine.liquidity_note(order_value, r.get("_value20"))
        if liq:
            out.append(liq)
    elif pd.notna(r.get("المخاطرة")):
        out.append(f"{r['المخاطرة']} · الربح المتوقع {float(r['ربح السهم ج']):+.2f} ج/سهم")
    return out


# ───────────── فرص النهارده ─────────────
# ───────────── خطوات التنفيذ على ثاندر (support.thndr.app — أنواع الأوامر) ─────────────
# • أمر الوقف (Stop Sell) ميزة في اشتراك Thndr Trader → من غير اشتراك البوت هو اللي بيراقب الوقف
# • أي أمر بيع مفتوح بيحجز الأسهم → مينفعش أمر هدف + أمر وقف مع بعض (غير Bracket على ThndrX بالاشتراك)
# • أوامر السوق مش بتتقبل من 2:15 (جلسة ما قبل الإقفال) → الشراء بأمر محدد السعر قبل 2:15
CHASE_PCT = 0.5          # أقصى زيادة عن سعر الترشيح نقبلها — فوقها «سيبه»


def exit_instructions(sym: str, entry: float, target: float, stop: float, s: dict) -> str:
    if s.get("thndr_trader"):
        return (f"4️⃣ حط <b>أمر وقف (Stop Sell)</b> عند <b>{stop:.2f}</b> — الصلاحية «لحد ما يتلغي» (GTC). ده أهم أمر: بيحميك لوحده.\n"
                f"5️⃣ الهدف <b>{target:.2f}</b>: أنا هبعتلك أول ما يوصل → الغي أمر الوقف وبيع.\n"
                "<i>أو من ThndrX على الكمبيوتر: أمر Bracket بيحط الهدف والوقف مع بعض من أول الشراء.</i>")
    return (f"4️⃣ حط <b>أمر بيع محدد السعر</b> عند الهدف <b>{target:.2f}</b> — الكمية كلها، الصلاحية «لحد ما يتلغي» (GTC).\n"
            f"5️⃣ الوقف <b>{stop:.2f}</b>: ثاندر مش بيسمح بأمر وقف من غير اشتراك Trader، فأنا هراقبه كل ربع ساعة. "
            f"لو السعر نزل له هبعتلك <b>«بيع»</b> → <b>الغي أمر الهدف الأول</b> (لأنه حاجز الأسهم) وبعدين بيع.\n"
            "<i>⚠️ الكمبيوتر لازم يكون شغال وقت السوق عشان التنبيه يوصل.</i>")


def exec_steps(sym: str, step: int, snapobj, s: dict, fc) -> tuple[str, list]:
    snap = snapobj["snap"].set_index("السهم")
    if sym not in snap.index:
        return "السهم ده مش في الترتيب.", []
    r = snap.loc[sym]
    plan = plan_of(fc)
    p = float(r["السعر"])
    stake = engine.stake_amount(s, snapobj["regime"]["mult"])
    lim = round(p * (1 + 0.2 / 100), 2)
    cap = round(p * (1 + CHASE_PCT / 100), 2)
    qty = engine.affordable_qty(stake, lim, bool(s.get("thndr_trader")))
    name = escape(str(r["الاسم"]))
    steps = [
        f"1️⃣ افتح ثاندر ودوّر على <b>{sym}</b> ({name}).\nاتأكد إن السعر دلوقتي حوالي <b>{p:.2f}</b>.",
        f"2️⃣ دوس <b>شراء</b> واختار:\n"
        f"   • نوع الأمر: <b>محدد السعر (Limit)</b> — مش سعر السوق\n"
        f"   • السعر: <b>{lim:.2f}</b>\n"
        f"   • الكمية: <b>{qty:,}</b> سهم (≈ {qty * lim:,.0f} ج)\n"
        f"   • الصلاحية: <b>يوم (Day)</b>\n"
        f"ابعت الأمر <b>قبل 2:15</b>.\n"
        f"⚠️ لو السعر طار فوق <b>{cap:.2f}</b> — <b>متطاردهوش</b>. فرصة تانية هتيجي.",
        "3️⃣ استنى لحد ما الأمر يتنفذ (Executed). لو اتنفذ جزء بس — عادي.\n"
        "لما يتنفذ دوس الزرار وابعتلي <b>السعر والكمية اللي اتنفذوا</b> — وأنا أقولك تعمل إيه بعدها.",
    ]
    step = max(0, min(step, len(steps) - 1))
    head = f"📋 <b>تنفيذ {sym}</b> — خطوة {step + 1} من 5\n\n"
    if step < len(steps) - 1:
        btn = [[("✅ خلصت", f"exec:{sym}:{step + 1}")]]
    else:
        btn = [[("✅ اتنفذ — هسجّله", f"buy:{sym}")], [("✋ ماتنفذش / سيبته", f"skip:{sym}")]]
    if step == 1:
        btn.append([("✋ السعر طار — هسيبه", f"skip:{sym}")])
    return head + steps[step], btn


def rehearsal(snapobj, s: dict, fc) -> list[str]:
    """بروفة يوم تداول كامل بأسعار حقيقية — مفيش أي حاجة بتتسجّل. بترجع الرسايل بالترتيب."""
    snap = snapobj["snap"]
    plan = plan_of(fc)
    tag = "🧪 <b>بروفة</b> — "
    top = snap[snap["الترتيب"].notna()].nsmallest(1, "الترتيب").iloc[0]
    sym, p = top["السهم"], float(top["السعر"])
    stake = engine.stake_amount(s, snapobj["regime"]["mult"])
    qty = max(engine.affordable_qty(stake, round(p * 1.002, 2), bool(s.get("thndr_trader"))), 1)
    tp, sl = p * (1 + plan["target"] / 100), p * (1 - plan["stop"] / 100)
    be = p * (1 + plan.get("be_at", 4) / 100)
    out = [tag + "كده هيمشي يوم التداول. كل رسالة جاية بتيجي في ميعادها الحقيقي (الساعة مكتوبة فوقها). "
                 "<b>مفيش أي حاجة بتتسجّل.</b>",
           tag + "<b>9:35</b>\n\n" + morning(snapobj, fc),
           tag + "<b>1:45</b>\n\n" + picks(snapobj, s, fc, final=False)[0],
           tag + "<b>2:00</b> — لو فيه فرصة هتوصلك كده (في البروفة بنستخدم السهم رقم 1 حتى لو مش ⭐):\n\n"
           + f"🎯 <b>{sym}</b> — {escape(str(top['الاسم']))}\n   اشتري ≈ {p:.2f} · الهدف {tp:.2f} · الوقف {sl:.2f}\n"
             f"   الكمية ≈ <b>{qty:,} سهم</b> ({qty * p:,.0f} ج)\n\n"
           + "وتحتها زرار <b>📋 خطوات الشراء على ثاندر</b>:\n\n"
           + "\n\n".join(exec_steps(sym, i, snapobj, s, fc)[0].split("\n\n", 1)[1] for i in range(3)),
           tag + "<b>بعد ما الشراء يتنفذ</b> — تدوس «اتنفذ» وتبعت السعر والكمية، فيوصلك:\n\n"
           + f"✅ <b>اتسجّلت: {sym}</b> {qty:,} سهم × {p:.2f}\n🎯 الهدف {tp:.2f} · 🛑 الوقف {sl:.2f}\n\n"
           + exit_instructions(sym, p, tp, sl, s),
           tag + "<b>الأيام اللي بعدها</b> — أنا براقب كل ربع ساعة وقت السوق، وده اللي ممكن يوصلك:\n\n"
           + f"🔒 <b>{sym}</b>: الوقف اتحدّث لـ <b>{p:.2f}</b> — لما السعر عدّى {be:.2f} (+{plan.get('be_at', 4):g}%). "
             + ("عدّل أمر الوقف في ثاندر." if s.get("thndr_trader") else "مش محتاج تعمل حاجة — أنا براقبه.")
           + f"\n\n💼 <b>{sym}</b>: 🛑 نزل للوقف — بيع\n"
           + ("👉 أمر الوقف في ثاندر المفروض اشتغل لوحده — اتأكد وسجّل البيع." if s.get("thndr_trader")
              else "👉 <b>الغي أمر الهدف الأول</b> وبعدين بيع بأمر محدد قريب من السعر.")
           + f"\n\n💼 <b>{sym}</b>: 🎯 وصل الهدف {tp:.2f}\n👉 أمر الهدف المفروض اتنفذ لوحده — اتأكد وسجّل البيع."
           + f"\n\n⏱️ <b>{sym}</b>: آخر يوم (6 جلسات) — بيع واقفل الصفقة.",
           tag + "<b>لما تبيع</b> — تبعت «بعت " + sym + " السعر» وبيوصلك الصافي بعد الرسوم ودرس عن الصفقة 📖",
           tag + "<b>3:15</b>\n\n" + evening(snapobj, fc, {sym: p}),
           tag + "خلصت البروفة ✅ — أي سؤال ابعت «مساعدة» أو «اتعلّم»."]
    return out


def picks_small(snapobj, s: dict, fc, final: bool = True) -> tuple[str, list]:
    """وضع المبلغ الصغير: سهم واحد بس، بالمبلغ كله — أو «استنى» لو مفيش فرصة تستاهل الرسوم."""
    snap = snapobj["snap"]
    plan = plan_of(fc)
    sdate = pd.Timestamp(snapobj["attrs"]["date"])
    stake = engine.stake_amount(s, snapobj["regime"]["mult"])
    open_t = [t for t in portfolio.load() if t["status"] == "open"]
    res = engine.small_pick(snap, s, stake, open_t)
    head = (f"🎯 <b>فرصة {sdate:%Y-%m-%d}</b>" if final
            else f"⏳ <b>المبدئي ({pd.Timestamp.now(tz=config.TZ):%H:%M})</b> — النهائي الساعة 2:00")
    lines = [head + f" · <i>{engine.STYLES.get(s.get('style'), '')}</i>", _when_note(snapobj)]
    if res["busy"]:
        t = res["busy"]
        lines += ["", f"💼 معاك صفقة مفتوحة في <b>{t['symbol']}</b> — في وضع المبلغ الصغير بنمسك سهم واحد بس. "
                      "مفيش شراء جديد لحد ما تقفلها."]
        return "\n".join(lines), [[("💼 صفقاتي", "trades")]]
    if snapobj["regime"]["weak"]:
        lines.append("📉 السوق ضعيف — المبلغ النهارده النص.")
    r = res["pick"]
    if r is None:
        lines += ["", "✋ <b>مفيش فرصة النهارده تستاهل</b> — عدم الشراء قرار كمان، والفلوس مستنياك لفرصة أحسن."]
    else:
        p = float(r["السعر"])
        qty = engine.affordable_qty(stake, round(p * 1.002, 2), bool(s.get("thndr_trader")))
        star = "⭐ " if r.get("⭐") else ""
        lines += ["", f"{star}<b>{r['السهم']}</b> — {escape(str(r['الاسم']))} <i>({escape(str(r.get('_sector', '')))})</i>",
                  f"   اشتري ≈ {p:.2f} · الهدف {p * (1 + plan['target'] / 100):.2f} · الوقف {p * (1 - plan['stop'] / 100):.2f}",
                  f"   الكمية ≈ <b>{qty:,} سهم</b> ({qty * p:,.0f} ج) · فرصة الهدف {float(r['الاحتمالية']):.0%}"]
        lines += [f"   {x}" for x in money_lines(r, qty * p, s)]
        if r.get("الأخبار", "—") != "—":
            lines.append(f"   📰 {r['الأخبار']}")
    if res["skipped"]:
        lines.append("\n<i>اتخطّينا:</i> " + " · ".join(f"{sym} ({why})" for sym, why in res["skipped"]))
    lines.append("\n<i>أداة مساعدة — مش نصيحة استثمارية.</i>")
    btn = ([[(f"📋 خطوات الشراء على ثاندر", f"exec:{r['السهم']}:0")],
            [(f"📊 {r['السهم']}", f"stock:{r['السهم']}"), (f"✅ اشتريت {r['السهم']}", f"buy:{r['السهم']}")]]
           if r is not None else [])
    return "\n".join(lines), btn


def picks(snapobj, s: dict, fc, final: bool = True) -> tuple[str, list]:
    if s.get("small_mode"):
        return picks_small(snapobj, s, fc, final)
    snap = snapobj["snap"]
    plan = plan_of(fc)
    sdate = pd.Timestamp(snapobj["attrs"]["date"])
    picks_ = snap[snap["الحكم"].str.contains("صالح")].head(3) if final else snap[snap["الترتيب"].notna()].nsmallest(5, "الترتيب")
    title = f"🎯 <b>فرص {sdate:%Y-%m-%d}</b>" if final else f"⏳ <b>الترتيب المبدئي ({pd.Timestamp.now(tz=config.TZ):%H:%M})</b> — النهائي الساعة 2:00"
    lines = [title, _when_note(snapobj)]
    if picks_.empty:
        return "\n".join(lines + ["", "مفيش فرص قوية — عدم الشراء قرار كمان."]), []
    if snapobj["regime"]["weak"]:
        lines.append("📉 " + re.sub("<[^>]+>", "", snapobj["regime"]["msg"]))
    if final:
        lines.append(f"🧺 قسّم على الأسهم دي بالتساوي.")
    lines.append("")
    buttons = []
    for _, r in picks_.iterrows():
        p = float(r["السعر"])
        stake, why = stake_for(s, snapobj, r.get("المخاطرة", ""))
        qty = int(stake // p) if p else 0
        star = "⭐ " if r.get("⭐") else ""
        ln = (f"{star}<b>{r['السهم']}</b> — {escape(str(r['الاسم']))} <i>({escape(str(r.get('_sector', '')))})</i>\n"
              f"   اشتري ≈ {p:.2f} · الهدف {p * (1 + plan['target'] / 100):.2f} · الوقف {p * (1 - plan['stop'] / 100):.2f}\n"
              f"   فرصة الهدف {float(r['الاحتمالية']):.0%} · الكمية ≈ {qty:,} سهم ({qty * p:,.0f} ج){why}")
        if qty == 0:
            ln += f"\n   ⚠️ المبلغ ({stake:,.0f} ج) مش مكفّي سهم واحد"
        ln += "".join(f"\n   {x}" for x in money_lines(r, qty * p, s))
        if r.get("الأخبار", "—") != "—":
            ln += f"\n   📰 {r['الأخبار']}"
        lines.append(ln)
        buttons.append([(f"📊 {r['السهم']}", f"stock:{r['السهم']}"), (f"✅ اشتريت {r['السهم']}", f"buy:{r['السهم']}")])
    if final:
        conc = engine.concentration(list(picks_["السهم"]), snap)
        if conc:
            lines.append(f"\n🧺 <b>{' و'.join(conc['same'])} نفس القطاع ({conc['sector']})</b> — لو خبر وحش جه للقطاع هيقعوا مع بعض."
                         + (f" لو عايز تنوّع: <b>{conc['alt']}</b> أقرب بديل من قطاع تاني." if conc["alt"] else ""))
    if final and plan.get("be_at"):
        lines.append(f"\n🔒 لو أي سهم طلع +{plan['be_at']:g}% ارفع الوقف لسعر الشراء (هفكّرك).")
    lines.append("\n<i>أداة مساعدة — مش نصيحة استثمارية.</i>")
    return "\n".join(lines), buttons


# ───────────── كارت سهم + قرار مختصر ─────────────
def decision(r: pd.Series, snapobj, news_sum: dict, fee_eats: bool = False) -> str:
    v = str(r["الحكم"])
    if not snapobj["fresh"]["ok"]:
        return "⛔ <b>استنى</b> — الأسعار مش محدّثة."
    bad_news = news_sum["tone"] == "down"
    risk = str(r.get("المخاطرة", ""))
    if "صالح" in v:
        if fee_eats:
            d = "🟡 <b>مرشّح بس بمبلغك الرسوم هتاكل المكسب المتوقع</b> — لو دخلت، بمبلغ أكبر شوية أو استنى فرصة ⭐."
        elif "⚠️" in risk:
            d = "🟡 <b>مرشّح بس المخاطرة مش متكافئة</b> — لو دخلت يبقى بمبلغ صغير."
        elif "🔥" in risk:
            d = "🟠 <b>ينفع تدخل بنص المبلغ</b> — بيتحرك جامد في الاتجاهين."
        else:
            d = "✅ <b>ينفع تدخل</b>" + (" ⭐ فرصة قوية" if r.get("⭐") else "") + "."
    elif "راقب" in v:
        d = "👀 <b>راقبه بس</b> — إيجابي بس مش من الأقوى النهارده."
    else:
        d = "🚫 <b>ابعد النهارده</b> — " + escape(str(r["السبب"]))
    if bad_news:
        d += "\n⚠️ فيه أخبار سلبية آخر 5 أيام — اقراها قبل ما تقرر."
    return d


def stock(sym: str, snapobj, s: dict, fc, swing=None) -> tuple[str, list]:
    snap, raw = snapobj["snap"], snapobj["raw"]
    plan = plan_of(fc)
    r = snap.set_index("السهم").loc[sym]
    r["السهم"] = sym
    p, chg, prob = float(r["السعر"]), float(r["التغير %"]), float(r["الاحتمالية"])
    rank = f"#{int(r['الترتيب'])} من {int(snap['الترتيب'].notna().sum())}" if pd.notna(r["الترتيب"]) else "خارج الترتيب"
    ns = news.summary(sym, days=5)
    fee_eats = False
    if pd.notna(r.get("الربح المتوقع %")):
        st_, _ = stake_for(s, snapobj, r.get("المخاطرة", ""))
        q_ = int(st_ // p) if p else 0
        fee_eats = bool(q_) and engine.exp_for_size(float(r["الربح المتوقع %"]), q_ * p, bool(s.get("thndr_trader"))) <= 0
    lines = [f"📊 <b>{sym}</b> — {escape(str(r['الاسم']))}",
             f"السعر {p:.2f} ({p2(chg)}) · الترتيب {rank}",
             f"الحكم: {r['الحكم'].replace('صالح', 'فرصة').replace('بلاش', 'ابعد')} · فرصة الهدف {prob:.0%}",
             "", "🧭 " + decision(r, snapobj, ns, fee_eats), ""]
    if pd.notna(r.get("المخاطرة")):
        stake, why = stake_for(s, snapobj, r["المخاطرة"])
        qty = int(stake // p) if p else 0
        e = engine.exp_for_size(float(r["الربح المتوقع %"]), qty * p, bool(s.get("thndr_trader"))) if qty else float(r["الربح المتوقع %"])
        per = p * e / 100
        lines += ["🔮 <b>التوقعات (6 جلسات)</b>",
                  f"   متوقع يوصل لحد {p * (1 + r['هيوصل %'] / 100):.2f} ({p2(r['هيوصل %'])})",
                  f"   لو ماشي كويس {p * (1 + r['أحسن سيناريو %'] / 100):.2f} · لو وحش {p * (1 + r['أوحش سيناريو %'] / 100):.2f} ({p2(r['أوحش سيناريو %'])})",
                  f"   لـ {qty:,} سهم ({qty * p:,.0f} ج){why}: الربح المتوقع بعد الرسوم {per:+.2f} ج/سهم ≈ {per * qty:+,.0f} ج",
                  f"   {r['المخاطرة']}"]
        if qty:
            cost = engine.round_trip_cost_pct(qty * p, bool(s.get("thndr_trader")))
            lines.append(f"   🧾 الرسوم ≈ {cost:.2f}% = {cost * qty * p / 100:,.0f} ج" + (" — ⚠️ أكبر من المكسب المتوقع" if e <= 0 else ""))
            liq = engine.liquidity_note(qty * p, r.get("_value20"))
            if liq:
                lines.append("   " + liq)
        lines.append(f"   🏷️ القطاع: {r.get('_sector', '—')}")
        lines.append("")
    tp, sl = p * (1 + plan["target"] / 100), p * (1 - plan["stop"] / 100)
    lines += ["📝 <b>الخطة</b>", f"   اشتري ≈ {p:.2f} · الهدف {tp:.2f} (+{plan['target']:g}%) · الوقف {sl:.2f} (−{plan['stop']:g}%)"]
    if plan.get("be_at"):
        lines.append(f"   لو وصل {p * (1 + plan['be_at'] / 100):.2f} → الوقف يطلع لسعر الشراء")
    lines.append(f"   أقصى مدة {C['horizon']} جلسات")
    if swing is not None:
        try:
            row = raw[raw["symbol"] == sym]
            pos, neg = signals.explain_plain(swing, row, top=3)
            lines += ["", "🤔 <b>ليه؟</b> (أكتر حاجات أثّرت في الفرصة)"]
            lines += [f"   🟢 {escape(t)}" for t in pos] + [f"   🔴 {escape(t)}" for t in neg[:2]]
            lines.append("   <i>🟢 بيرفع الفرصة · 🔴 بيقلّلها — حسب اللي حصل تاريخيًا في حالات شبهها</i>")
        except Exception:
            pass
    lines += ["", f"📰 <b>الأخبار</b>: " + (f"{ns['n']} خبر آخر 5 أيام · {ns['label']}" if ns["n"]
                                           else "مفيش أخبار آخر 5 أيام — آخر اللي اتنشر:")]
    for _, n in news.recent(sym, 3).iterrows():
        mood = "🟢" if n["tone"] >= 0.25 else "🔴" if n["tone"] <= -0.25 else "⚪"
        lines.append(f"   {mood} {escape(str(n['t']))[:110]} <i>({escape(str(n['src']))}، {n['ts']:%m-%d})</i>")
    lines += ["", _when_note(snapobj)]
    return "\n".join(lines), [[("✅ اشتريته", f"buy:{sym}"), ("📰 كل الأخبار", f"news:{sym}"), ("🔄 تحديث", f"stock:{sym}")]]


def news_list(sym: str, n: int = 8) -> str:
    df = news.recent(sym, n)
    if df.empty:
        return f"📰 مفيش أخبار متسجلة عن {sym} من المصادر الموثوقة."
    lines = [f"📰 <b>آخر أخبار {sym}</b>"]
    for _, x in df.iterrows():
        mood = "🟢" if x["tone"] >= 0.25 else "🔴" if x["tone"] <= -0.25 else "⚪"
        tags = " · ".join(news.tags(x))
        link = f' <a href="{escape(str(x["link"]))}">↗</a>' if str(x.get("link", "")).startswith("http") else ""
        lines.append(f"\n{mood} {escape(str(x['t']))}{link}\n<i>{escape(str(x['src']))} · {x['ts']:%Y-%m-%d %H:%M}</i>"
                     + (f" · {tags}" if tags else ""))
    return "\n".join(lines)


# ───────────── صفقاتي ─────────────
def trades(snapobj, fc) -> tuple[str, list]:
    plan = plan_of(fc)
    open_t = [t for t in portfolio.load() if t["status"] == "open"]
    if not open_t:
        return "💼 مفيش صفقات مفتوحة.\nلما تشتري ابعت: <code>اشتريت TMGH 52.3 200</code>", []
    atr = snapobj["raw"].set_index("symbol")["atr_pct"]
    lines, buttons, total = ["💼 <b>صفقاتك المفتوحة</b>"], [], 0.0
    for t in open_t:
        st_ = portfolio.status(t, snapobj["clean"], plan, atr.get(t["symbol"]))
        if st_["price"] is None:
            continue
        pnl_ج = (st_["price"] - t["entry_price"]) * t["qty"]
        total += pnl_ج
        lines.append(f"\n<b>{t['symbol']}</b> {p2(st_['pnl_pct'])} ({pnl_ج:+,.0f} ج)\n"
                     f"   اشتريت {t['entry_price']:.2f} · دلوقتي {st_['price']:.2f} · {st_['days']} من {C['horizon']} جلسات\n"
                     f"   الهدف {t['target']:.2f} · الوقف {st_['stop']:.2f}{' 🔒 (اتحدّث)' if st_['stop'] > t['stop'] + 1e-9 else ''}\n"
                     f"   👉 {st_['advice']}")
        buttons.append([(f"💰 بعت {t['symbol']} بـ {st_['price']:.2f}", f"sell:{t['id']}"), (f"📊 {t['symbol']}", f"stock:{t['symbol']}")])
    lines.append(f"\nالإجمالي: <b>{total:+,.0f} ج</b> (قبل العمولة)")
    return "\n".join(lines), buttons


# ───────────── السوق ─────────────
def breadth(snapobj) -> str:
    snap, raw = snapobj["snap"], snapobj["raw"]
    up, dn = int((snap["التغير %"] > 0).sum()), int((snap["التغير %"] < 0).sum())
    idx = float(raw["idx_ret1"].iloc[0]) if "idx_ret1" in raw and len(raw) else 0.0
    return f"EGX30 {p2(idx)} · طالعة {up} / نازلة {dn}"


def market(snapobj) -> str:
    snap = snapobj["snap"]
    reg = snapobj["regime"]
    lines = [f"🌡️ <b>السوق</b> (آخر تحديث {snapobj['saved']:%H:%M})",
             breadth(snapobj),
             ("📉 " + re.sub("<[^>]+>", "", reg["msg"])) if reg["weak"] else "📈 المؤشر فوق متوسط 50 يوم — حجم الصفقة العادي.",
             _when_note(snapobj)]
    strong = snap[snap["⭐"]]
    if len(strong):
        lines.append("⭐ فرص قوية: " + "، ".join(strong["السهم"].head(5)))
    return "\n".join(lines)


def paper_text(clean: dict, s: dict) -> str:
    """ملخص المحفظة الوهمية: لو كنت سمعت كلام البرنامج."""
    from . import journal
    j = journal.evaluate(clean)
    if j.empty:
        return "💼 المحفظة الوهمية لسه فاضية."
    amount = max(500, s["cap"] // 5 // 100 * 100)
    j = journal.paper_money(j, amount, s.get("thndr_trader", False))
    sc = journal.scenarios(j)
    m = sc[0]
    lines = [f"💼 <b>لو كنت سمعت كلام البرنامج</b> ({amount:,.0f} ج في كل سهم من الخمسة):",
             f"• الصفقات اللي خلصت ({m['done']}): <b>{m['egp']:+,.0f} ج</b>"
             + (f" · كسبانة {m['win']:.0%}" if m["win"] is not None else ""),
             f"• المفتوحة ({m['open']}) لو بعتها النهارده: {m['open_egp']:+,.0f} ج"]
    for x in sc[1:]:
        if x["done"]:
            lines.append(f"• لو {x['name']}: {x['egp']:+,.0f} ج ({x['done']} خلصت)")
    L = engine.live_learning(j)
    lines.append(f"🧠 التعلّم: شغال — الاحتمالية × {L['prob_factor']:.2f}" if L["active"]
                 else f"🧠 التعلّم: محتاج {L['min']} صفقة خلصانة، عندنا {L['n']}")
    return "\n".join(lines)


def results(health: dict | None, paper: str = "") -> str:
    if not health:
        return "📒 لسه مفيش بيانات."
    lines = ([paper, ""] if paper else []) + ["📒 <b>فترة التجربة</b>", f"بدأت {health.get('first') or '—'} · خلص {health.get('n3', 0)} صفقة من أعلى 3 (المطلوب 30)",
             health["verdict"]]
    if health.get("win") is not None:
        lines.append(f"الحقيقي: كسبان {health['win']:.0%} · متوسط {health['net']:+.2f}%\n"
                     f"الاختبار: كسبان {health['exp_win']:.0%} · متوسط {health['exp_net']:+.2f}%")
    lines.append(slippage_text())
    return "\n".join(lines)


def slippage_text() -> str:
    sl = engine.slippage()
    if not sl["n"]:
        return "🎯 سعر التنفيذ: لسه مفيش صفقات اشتريتها في يوم ترشيحها."
    v = sl["avg"]
    t = f"🎯 سعر التنفيذ ({sl['n']} صفقة): في المتوسط اشتريت {'أغلى' if v > 0 else 'أرخص'} من سعر الترشيح بـ {abs(v):.2f}%"
    if v >= 0.5:
        t += "\n   ⚠️ ده بياكل من المكسب — استخدم أمر محدد السعر وماتطاردش السهم لو طلع."
    return t


def _closed_between(start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    out = []
    for t in portfolio.load():
        if t["status"] == "closed" and t.get("exit_date") and start <= pd.Timestamp(t["exit_date"]) <= end:
            out.append(t)
    return out


def weekly(snapobj, fc, health: dict | None, s: dict) -> str:
    """تقرير آخر الأسبوع (الخميس بعد الإقفال)."""
    now = pd.Timestamp.now(tz=config.TZ).tz_localize(None).normalize()
    start = now - pd.Timedelta(days=6)
    closed = _closed_between(start, now)
    trader = bool(s.get("thndr_trader"))
    lines = [f"📅 <b>تقرير الأسبوع</b> ({start:%m-%d} → {now:%m-%d})"]
    if closed:
        tot, wins = 0.0, 0
        for t in closed:
            val = t["entry_price"] * t["qty"]
            fees = engine.side_fee(val, trader) + engine.side_fee(t["exit_price"] * t["qty"], trader)
            pnl = (t["exit_price"] - t["entry_price"]) * t["qty"] - fees
            tot += pnl
            wins += pnl > 0
            lines.append(f"   {'🟢' if pnl > 0 else '🔴'} {t['symbol']}: {t['entry_price']:g} → {t['exit_price']:g} = {pnl:+,.0f} ج صافي")
        lines.append(f"<b>الصافي بعد الرسوم: {tot:+,.0f} ج</b> · كسبان {wins} من {len(closed)}")
    else:
        lines.append("مقفلتش صفقات الأسبوع ده.")
    txt, _ = trades(snapobj, fc)
    if "مفيش صفقات" not in txt:
        lines += ["", txt]
    lines += ["", results(health)]
    return "\n".join(lines)


# ───────────── رسايل المواعيد ─────────────
def morning(snapobj, fc) -> str:
    lines = ["☀️ <b>صباح الخير — ملخص قبل الجلسة</b>", market(snapobj)]
    txt, _ = trades(snapobj, fc)
    if "مفيش صفقات" not in txt:
        lines += ["", txt]
    held = [t["symbol"] for t in portfolio.load() if t["status"] == "open"]
    cut = pd.Timestamp.now(tz=config.TZ).tz_localize(None) - pd.Timedelta(hours=18)
    nl = []
    for sym in held + list(snapobj["snap"].nsmallest(3, "الترتيب")["السهم"]):
        df = news.frame(sym)
        for _, n in df[df["ts"] >= cut].tail(2).iterrows() if len(df) else []:
            nl.append(f"   {'🟢' if n['tone'] >= 0.25 else '🔴' if n['tone'] <= -0.25 else '⚪'} <b>{sym}</b>: {escape(str(n['t']))[:100]}")
    if nl:
        lines += ["", "📰 <b>أخبار من امبارح</b>"] + nl[:6]
    lines.append("\n⏰ الترتيب النهائي الساعة 2:00 — هبعتهولك.")
    return "\n".join(lines)


def evening(snapobj, fc, today_picks: dict[str, float]) -> str:
    """today_picks = {الرمز: السعر وقت الترشيح 2:00}."""
    snap = snapobj["snap"].set_index("السهم")
    lines = ["🌙 <b>ملخص آخر اليوم</b>", breadth(snapobj), ""]
    txt, _ = trades(snapobj, fc)
    lines.append(txt)
    if today_picks:
        lines.append("\n🎯 <b>فرص النهارده: من سعر الترشيح للإقفال</b>")
        for sym, p0 in today_picks.items():
            if sym in snap.index and p0:
                last = float(snap.loc[sym, "السعر"])
                lines.append(f"   {sym}: {p0:.2f} → {last:.2f} ({p2((last / p0 - 1) * 100)})")
        lines.append("<i>الحكم الحقيقي بعد 6 جلسات — ده مجرد أول يوم.</i>")
    return "\n".join(lines)


HELP = """🤖 <b>أوامر البوت</b>
• <b>فرص</b> — فرص النهارده + الكمية
• اكتب <b>اسم السهم أو رمزه</b> (مثلًا «طلعت مصطفى» أو TMGH) — تحليل كامل وقرار مختصر
• <b>صفقاتي</b> — صفقاتك والوقف المتحدّث
• <code>اشتريت TMGH 52.3 200</code> — سجّل صفقة (السعر والكمية)
• <code>بعت TMGH 55.1</code> — اقفل صفقة
• <b>السوق</b> — حالة السوق وحجم الصفقة النهارده
• <b>أخبار TMGH</b> — آخر الأخبار من المصادر الموثوقة
• <b>النتايج</b> — فترة التجربة: الحقيقي مقابل الاختبار
• <b>اتعلّم</b> — دروس قصيرة للمبتدئين (الوقف، الهدف، الرسوم، أشهر الغلطات)
• <b>بروفة</b> — يوم تداول كامل بالترتيب عشان تعرف هيوصلك إيه (مفيش حاجة بتتسجّل)

وهبعتلك لوحدي: 9:35 ملخص الصبح · 1:45 الترتيب المبدئي · 2:00 الفرص · 3:15 ملخص اليوم · وأي هدف/وقف/خبر مهم."""
