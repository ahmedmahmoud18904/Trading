"""رادار الأسهم — ترشيحات يومية لأسهم ثاندر.   شغّله:  streamlit run app.py"""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import os
import threading
import time

from egx_trader import config, data, engine, features as F, forecast, journal, model, news, notify, portfolio, signals

st.set_page_config(page_title="رادار الأسهم", page_icon="📈", layout="wide", initial_sidebar_state="collapsed")


def html(s: str):
    """HTML من غير مسافات في أول السطر ولا سطور فاضية (Markdown بيبوّظهم)."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


# ═══════════════════════ الشكل ═══════════════════════
html("""
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root{
--bg:#f4f5f7; --card:#ffffff; --soft:#f7f8fa; --line:#e6e8ec; --text:#1d2433; --muted:#6b7280; --faint:#9aa1ad;
--g:#0f8f63; --gbg:#e8f5ef; --r:#c63d3d; --rbg:#fcedec; --a:#9a6208; --abg:#fdf3e1; --b:#2457c5; --bbg:#ebf1fd;
}
html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, h1, h2, h3, h4, h5,
[data-testid="stWidgetLabel"], [data-baseweb] { font-family:'IBM Plex Sans Arabic', sans-serif !important; }
.stApp { background:var(--bg); }
[data-testid="stMainBlockContainer"] { direction:rtl; text-align:right; max-width:1240px; padding-top:1.2rem; padding-bottom:4rem; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], .stAppDeployButton, footer { display:none !important; }
header[data-testid="stHeader"] { background:transparent; height:2.2rem; }
h1, h2, h3, h4 { color:var(--text); }
.topbar { display:flex; justify-content:space-between; align-items:center; gap:16px; margin:0 0 14px; flex-wrap:wrap; }
.brand { display:flex; align-items:center; gap:12px; }
.logo { width:44px; height:44px; border-radius:13px; background:var(--g); color:#fff; display:grid; place-items:center; font-size:1.35rem; }
.brand .t { font-size:1.35rem; font-weight:700; color:var(--text); line-height:1.3; }
.brand .s { font-size:.85rem; color:var(--muted); }
.today { font-size:.88rem; color:var(--muted); background:var(--card); border:1px solid var(--line); padding:6px 14px; border-radius:999px; }
div[data-testid="stSegmentedControl"], .stSegmentedControl { direction:rtl; }
[data-testid="stButtonGroup"] { direction:rtl; }
[data-testid="stButtonGroup"] button { border-radius:12px !important; font-weight:600; padding:6px 16px; }
.hello { font-size:1.5rem; font-weight:700; color:var(--text); margin:18px 0 2px; }
.lead { color:var(--muted); font-size:.98rem; margin:0 0 14px; line-height:1.9; }
.sec { display:flex; align-items:baseline; justify-content:space-between; margin:26px 0 10px; }
.sec .h { font-size:1.12rem; font-weight:700; color:var(--text); }
.sec .n { font-size:.85rem; color:var(--muted); }
.note { display:flex; gap:10px; align-items:flex-start; padding:12px 16px; border-radius:14px; font-size:.95rem; line-height:1.9; margin:0 0 6px; color:var(--text); }
.note.g { background:var(--gbg); } .note.b { background:var(--bbg); } .note.a { background:var(--abg); }
.note.r { background:var(--rbg); color:var(--r); }
.pk.strong { border:2px solid #f2b705; }
.star { margin-left:4px; }

.box { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:18px 20px; box-shadow:0 1px 2px rgba(16,24,40,.04); margin-bottom:12px; }
.box h4 { margin:0 0 10px; font-size:1rem; font-weight:700; padding:0; }
.pk { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:18px; box-shadow:0 1px 2px rgba(16,24,40,.04); }
.pk-h { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }
.sym { font-size:1.3rem; font-weight:700; color:var(--text); letter-spacing:.5px; }
.nm { font-size:.85rem; color:var(--muted); min-height:2.6em; line-height:1.3; margin-top:2px; }
.badge { font-size:.8rem; font-weight:700; padding:3px 10px; border-radius:999px; white-space:nowrap; }
.badge.g { background:var(--gbg); color:var(--g); } .badge.a { background:var(--abg); color:var(--a); } .badge.r { background:var(--rbg); color:var(--r); }
.pr { display:flex; align-items:baseline; gap:8px; margin:10px 0 12px; }
.pr .v { font-size:1.6rem; font-weight:700; color:var(--text); font-variant-numeric:tabular-nums; }
.up { color:var(--g); } .dn { color:var(--r); }
.tbl { width:100%; border-collapse:collapse; font-size:13px; margin:4px 0 6px; }
.tbl th, .tbl td { padding:5px 8px; border-bottom:1px solid rgba(128,128,128,.2); text-align:right; }
.tbl th { font-weight:600; opacity:.75; }
.chg { font-size:.9rem; font-weight:600; }
.mt { display:flex; justify-content:space-between; font-size:.86rem; color:var(--muted); }
.mt b { color:var(--text); font-size:.95rem; }
.bar { height:8px; background:#eceef2; border-radius:99px; overflow:hidden; margin:6px 0 2px; }
.bar i { display:block; height:100%; background:var(--g); border-radius:99px; }
.lv3 { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-top:14px; }
.lv { background:var(--soft); border-radius:12px; padding:8px 6px; text-align:center; }
.lv .k { font-size:.75rem; color:var(--muted); } .lv .x { font-weight:700; color:var(--text); font-variant-numeric:tabular-nums; }
.lv.g .x { color:var(--g); } .lv.r .x { color:var(--r); }
.fc { display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap; font-size:.82rem; color:var(--muted); margin-top:8px; }
.fc b { font-variant-numeric:tabular-nums; }
.fc .risk { font-weight:700; color:var(--text); }
.nw { padding:9px 0; border-bottom:1px solid var(--line); }
.nw:last-child { border-bottom:0; }
.nw a { color:var(--text); text-decoration:none; } .nw a:hover { text-decoration:underline; }
.nw .meta { font-size:.78rem; color:var(--muted); display:flex; gap:6px; align-items:center; flex-wrap:wrap; margin-top:3px; }
.tag { font-size:.72rem; padding:1px 8px; border-radius:999px; background:var(--soft); color:var(--text); }
.tag.t1 { background:var(--gbg); color:var(--g); }
.ft { margin-top:12px; font-size:.84rem; color:var(--muted); }
.ft b { color:var(--text); }
.empty { background:var(--card); border:1px dashed #d5d9e0; border-radius:18px; padding:28px; text-align:center; color:var(--muted); line-height:1.9; }
.stat { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; margin:6px 0 8px; }
.st { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:14px 16px; }
.st .l { font-size:.84rem; color:var(--muted); } .st .v { font-size:1.45rem; font-weight:700; color:var(--text); font-variant-numeric:tabular-nums; }
.st .s { font-size:.8rem; color:var(--faint); }
.head { display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap; }
.head .big { font-size:2rem; font-weight:700; color:var(--text); font-variant-numeric:tabular-nums; }
.row { display:flex; justify-content:space-between; align-items:center; padding:9px 0; border-bottom:1px solid #f0f1f4; font-size:.93rem; }
.row:last-child { border-bottom:none; }
.row .k { color:var(--muted); } .row .x { font-weight:600; color:var(--text); font-variant-numeric:tabular-nums; }
.row .x.up { color:var(--g); } .row .x.dn { color:var(--r); }
.why { display:flex; gap:8px; align-items:center; padding:7px 0; border-bottom:1px solid #f0f1f4; font-size:.92rem; }
.why:last-child { border-bottom:none; }
.cmp { width:100%; border-collapse:separate; border-spacing:0; background:var(--card); border:1px solid var(--line); border-radius:18px; overflow:hidden; direction:rtl; }
.cmp th, .cmp td { padding:11px 14px; text-align:center; border-bottom:1px solid #f0f1f4; font-size:.93rem; font-variant-numeric:tabular-nums; }
.cmp tr:last-child td { border-bottom:none; }
.cmp th { background:var(--soft); font-weight:700; color:var(--text); }
.cmp td.k { text-align:right; color:var(--muted); font-weight:500; white-space:nowrap; }
.cmp td.best { background:var(--gbg); color:var(--g); font-weight:700; }
.dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-inline-end:6px; vertical-align:middle; }
.small { font-size:.82rem; color:var(--faint); }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:16px; overflow:hidden; background:var(--card); }
[data-testid="stPlotlyChart"] { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:10px 6px 4px; }
[data-testid="stExpander"] details { border-radius:16px; border-color:var(--line); background:var(--card); }
[data-testid="stForm"] { background:var(--card); border-color:var(--line); border-radius:18px; }
.stButton > button, .stFormSubmitButton > button { border-radius:12px; font-weight:600; }
div[role="radiogroup"] { direction:rtl; gap:14px; }
label[data-baseweb="checkbox"] { gap:12px; }
[data-baseweb="tag"] { background:var(--gbg) !important; color:var(--g) !important; border-radius:10px !important; }
[data-baseweb="tag"] span, [data-baseweb="tag"] svg { color:var(--g) !important; fill:var(--g) !important; }
@media (max-width: 640px) {
  .block-container { padding:0.6rem 0.7rem 3rem !important; }
  .topbar { flex-wrap:wrap; gap:6px; }
  .topbar .s, .today { display:none; }
  .hello { font-size:1.25rem !important; }
  .pk, .box { padding:14px; border-radius:14px; }
  .pr .v { font-size:1.35rem; }
  .big { font-size:1.4rem !important; }
  .lv3 { gap:4px; } .lv { padding:6px 3px; } .lv .x { font-size:.9rem; }
  .stat { grid-template-columns:repeat(2,1fr); gap:6px; }
  .fc { font-size:.78rem; }
  .row { font-size:.88rem; }
  div[data-testid="stSegmentedControl"] button { padding:2px 8px !important; font-size:.8rem !important; }
}
</style>
""")

GREEN, RED, BLUE, AMBER, GRAY = "#0f8f63", "#c63d3d", "#2457c5", "#c27c0e", "#9aa1ad"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # ألوان المقارنة بترتيب ثابت (مختبرة لعمى الألوان)
C = config.SWING
TP_S, SL_S = f"+{C['target_pct']:g}%", f"−{C['stop_pct']:g}%"
DAYS_AR = {6: "الأحد", 0: "الاتنين", 1: "التلات", 2: "الأربع", 3: "الخميس", 4: "الجمعة", 5: "السبت"}


def ltr(txt) -> str:
    """الأرقام بعلامات (+5%) بتتقلب جوه النص العربي — نعزلها."""
    return f"<bdi dir='ltr'>{txt}</bdi>"


def pct(v, d=2) -> str:
    return ltr(f"{v:+.{d}f}%")


def tone(v) -> str:
    return "up" if v > 0 else ("dn" if v < 0 else "")


def note(kind: str, icon: str, text: str):
    html(f'<div class="note {kind}"><span>{icon}</span><div>{text}</div></div>')


def sec(title: str, sub: str = ""):
    html(f'<div class="sec"><span class="h">{title}</span><span class="n">{sub}</span></div>')


def stats(items):
    """items: [(label, value, sub)]"""
    cells = "".join(f'<div class="st"><div class="l">{l}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
                    for l, v, s in items)
    html(f'<div class="stat">{cells}</div>')


def badge(verdict: str) -> str:
    cls = "g" if "صالح" in verdict else ("a" if "راقب" in verdict else "r")
    word = "فرصة" if cls == "g" else ("راقب" if cls == "a" else "ابعد")
    return f'<span class="badge {cls}">{word}</span>'


def style_fig(fig, height=460):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="IBM Plex Sans Arabic, sans-serif", color="#4b5563", size=12), height=height,
                      margin=dict(l=6, r=52, t=34, b=6), hoverlabel=dict(font_family="IBM Plex Sans Arabic", bgcolor="#fff"),
                      legend=dict(orientation="h", y=1.08, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor="#f0f1f4", zeroline=False, showline=False)
    fig.update_yaxes(gridcolor="#f0f1f4", zeroline=False, side="right")
    return fig


# ═══════════════════════ البيانات ═══════════════════════
def load_state(refresh: bool = False):
    ss = st.session_state
    if refresh or "clean" not in ss:
        syms = data.universe()
        if data.load_cached(config.INDEX_SYMBOL, "1d") is None:
            # أول تشغيل (فولدر data فاضي): ننزّل التاريخ كله — يومي + ساعة + ربع ساعة
            for iv in ("1d", "1h", "15m"):
                bar = st.progress(0.0, text=f"أول تشغيل: بينزّل بيانات {iv}...")
                data.update_many(syms + [config.INDEX_SYMBOL], iv, workers=5,
                                 progress=lambda p, s, iv=iv: bar.progress(p, text=f"أول تشغيل ({iv}): {s} ..."))
                bar.empty()
            if data.load_cached(config.INDEX_SYMBOL, "1d") is None:
                st.error("مقدرش ينزّل الأسعار — اتأكد من النت وجرّب تاني.")
                st.stop()
            ss.fetched = pd.Timestamp.now(tz=config.TZ)
        if refresh:
            bar = st.progress(0.0, text="بيحدّث الأسعار...")
            engine.refresh_prices(progress=lambda p, s: bar.progress(p, text=f"بيحدّث {s} ..."))
            bar.empty()
            ss.fetched = pd.Timestamp.now(tz=config.TZ)
        elif "fetched" not in ss:
            # أول فتحة: آخر مرة اتجابت فيها أسعار = وقت آخر تعديل لملف المؤشر
            p = config.DATA_DIR / f"{config.INDEX_SYMBOL}_15m.pkl"
            ss.fetched = (pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC").tz_convert(config.TZ)
                          if p.exists() else pd.Timestamp("2000-01-01", tz=config.TZ))
        state = engine.build_state()
        ss.state = state
        ss.clean, ss.panel, ss.m15 = state["clean"], state["panel"], state["m15"]
        ss.idx_d, ss.idx_15 = state["idx_d"], state["idx_15"]
        ss.pop("panel_final", None)
        ss.updated = pd.Timestamp.now(tz=config.TZ)
        ss.pop("snap", None)


REFRESH_MIN = 15   # التحديث التلقائي كل ربع ساعة، على مواعيد الساعة (… 1:45، 2:00، 2:15 …)


def is_trading_day(t: pd.Timestamp) -> bool:
    return t.dayofweek not in (4, 5)


def last_session_close(now: pd.Timestamp) -> pd.Timestamp:
    """آخر وقت البيانات فيه بقت نهائية: 3:00 العصر في آخر يوم تداول (الأحد–الخميس) عدّى."""
    t = now.normalize() + pd.Timedelta(hours=15)
    while t > now or not is_trading_day(t):
        t -= pd.Timedelta(days=1)
    return t


def refresh_due() -> bool:
    ss = st.session_state
    if not ss.get("auto", True) or "fetched" not in ss:
        return False
    now = pd.Timestamp.now(tz=config.TZ)
    if ss.fetched >= now.floor(f"{REFRESH_MIN}min"):
        return False                      # اتحدّث في ربع الساعة دي خلاص
    in_session = is_trading_day(now) and 9 * 60 + 45 <= now.hour * 60 + now.minute <= 15 * 60
    # وقت الجلسة: كل ربع ساعة. براها: مرة واحدة بس لو الأسعار أقدم من قفل آخر جلسة
    return in_session or ss.fetched < last_session_close(now)


def next_refresh(now: pd.Timestamp) -> pd.Timestamp:
    """ميعاد التحديث التلقائي الجاي: كل ربع ساعة من 9:45 لـ 3:00 في أيام التداول."""
    for k in range(8):
        d = now.normalize() + pd.Timedelta(days=k)
        if not is_trading_day(d):
            continue
        start, end = d + pd.Timedelta(hours=9, minutes=45), d + pd.Timedelta(hours=15)
        c = start if k else max(start, now.ceil(f"{REFRESH_MIN}min"))
        if c <= end:
            return c
    return now


def next_decision(now: pd.Timestamp) -> pd.Timestamp:
    """ميعاد الترتيب النهائي الجاي: 2:00 الضهر في يوم تداول."""
    for k in range(8):
        t = now.normalize() + pd.Timedelta(days=k, hours=F.DECISION_HOUR)
        if is_trading_day(t) and t > now:
            return t
    return now


def when(t: pd.Timestamp, now: pd.Timestamp) -> str:
    day = "النهارده" if t.normalize() == now.normalize() else (
        "بكرة" if t.normalize() == now.normalize() + pd.Timedelta(days=1) else DAYS_AR[t.dayofweek])
    h = t.hour % 12 or 12
    return f"{day} الساعة {h}:{t.minute:02d} {'ص' if t.hour < 12 else 'م'}"


load_state()
if refresh_due():
    load_state(refresh=True)
ss = st.session_state
if "cap" not in ss:   # الإعدادات متخزنة في data/settings.json (مشتركة مع العامل اللي بيبعت تنبيهات)
    _s = engine.settings()
    ss.cap, ss.maxpos, ss.auto, ss.risk = _s["cap"], _s["maxpos"], _s["auto"], _s["risk"]


def stake_amount() -> float:
    """حجم الصفقة = الأقل بين (رأس المال ÷ عدد الأسهم) و(أقصى خسارة مقبولة ÷ مسافة الوقف) × حالة السوق."""
    reg = engine.market_regime(ss.get("snap_raw"))
    return engine.stake_amount({**engine.settings(), "cap": ss.cap, "maxpos": ss.maxpos, "risk": ss.risk}, reg["mult"])


swing, swing_rep = model.load("swing")
intra, intra_rep = model.load("intraday")
fc = forecast.load()   # توقعات الصعود/النزول/الربح + خطة الخروج (python train_forecast.py)
EXIT_PLAN = (fc or {}).get("exit_plan", {"name": "الخطة الأساسية", "target": C["target_pct"], "stop": C["stop_pct"]})


@st.cache_resource
def news_poller():
    """خيط في الخلفية بيجيب الأخبار الجديدة من المصادر الموثوقة: كل 3 دقايق وقت السوق، وكل 20 دقيقة غير كده."""
    def loop():
        while True:
            try:
                news.poll_live()
            except Exception:
                pass
            t = pd.Timestamp.now(tz=config.TZ)
            market = t.dayofweek not in (4, 5) and 9 * 60 + 30 <= t.hour * 60 + t.minute <= 15 * 60
            time.sleep(180 if market else 1200)
    th = threading.Thread(target=loop, daemon=True, name="news-poller")
    th.start()
    return th


news_poller()


@st.cache_resource
def _train_proc() -> dict:
    return {}


TRAIN_PROC = _train_proc()      # عملية التدريب اللي في الخلفية (لو شغالة)


@st.fragment(run_every=30)
def auto_refresh_watch():
    # بيصحى كل 30 ثانية؛ لو جه ميعاد التحديث يعيد تشغيل الصفحة كلها (والتحميل نفسه بيحصل فوق)
    if refresh_due():
        st.rerun()


auto_refresh_watch()


decision_complete = engine.decision_complete


def snapshot():
    """ترتيب أسهم ثاندر بس (بالجنيه، ومن غير الأسهم اللي المستخدم شالها) + التوقعات + الأخبار."""
    if "snap" not in ss:
        snap, raw = engine.snapshot(ss.state, swing, fc)
        journal.record(snap, decision_complete(snap.attrs["date"]))
        ss.snap, ss.snap_raw = snap, raw
        ss.pop("health", None)
    return ss.snap


def paper_health() -> dict:
    """فترة التجربة: الترشيحات الحقيقية المسجلة مقارنة بالاختبار التاريخي."""
    if "health" not in ss:
        ss.health = engine.live_health(ss.clean, swing_rep)
    return ss.health


# ═══════════════════════ الشريط العلوي + التنقل ═══════════════════════
now = pd.Timestamp.now(tz=config.TZ)
html(f"""<div class="topbar"><div class="brand"><div class="logo">📈</div><div>
<div class="t">رادار الأسهم</div><div class="s">ترشيحات يومية للأسهم المتاحة على ثاندر</div></div></div>
<div class="today">{DAYS_AR[now.dayofweek]} {ltr(f"{now:%Y-%m-%d}")}</div></div>""")

PAGES = ["🏠 الرئيسية", "🔍 تحليل سهم", "⚖️ مقارنة", "💼 صفقاتي", "📊 النتايج", "⚙️ الإعدادات"]
if ss.get("nav") is None:
    ss.nav = ss.get("last_nav", PAGES[0])
page = st.segmented_control("التنقل", PAGES, key="nav", label_visibility="collapsed")
ss.last_nav = page


def go_to(target: str, **state):
    """تتنادي من on_click — بتغيّر الصفحة قبل ما الصفحة تترسم."""
    def _cb():
        ss.nav = target
        for k, v in state.items():
            ss[k] = v
    return _cb


if swing is None:
    note("a", "⚠️", "الموديل لسه متدربش — افتح <b>الإعدادات</b> واضغط «تحديث كامل + إعادة تدريب».")
    if page != PAGES[5]:
        st.stop()


# ═══════════════════════ عدّاد التحديث ═══════════════════════
def countdown_strip():
    mstate, mtxt = signals.market_status(now)
    nxt, dec = next_refresh(now), next_decision(now)
    upd = ss.fetched
    live = mstate in ("open", "closing")
    mdot = "#0f8f63" if live else ("#c27c0e" if mstate == "pre" else "#9aa1ad")
    mtxt = mtxt.replace("🟢", "").replace("⏰", "").split("—")[0].strip()
    if not ss.get("auto", True):
        r_html = '<div class="v" style="font-size:1rem">التحديث التلقائي مقفول</div><div class="s">تقدر تشغّله من الإعدادات</div>'
        r_ms = 0
    else:
        r_html = f'<div class="v" id="r">--:--</div><div class="s">{when(nxt, now)}</div><div class="bar"><i id="rb"></i></div>'
        r_ms = int(nxt.value // 1_000_000)
    if mstate == "closing":
        d_html = '<div class="v" style="color:#0f8f63">⏰ دلوقتي</div><div class="s">وقت الشراء لحد 2:25</div>'
        d_ms = 0
    else:
        d_html = f'<div class="v" id="d">--:--</div><div class="s">{when(dec, now)}</div>'
        d_ms = int(dec.value // 1_000_000)
    st.iframe(f"""
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;600;700&display=swap" rel="stylesheet">
<style>
*{{box-sizing:border-box}} body{{margin:0;font-family:'IBM Plex Sans Arabic',sans-serif;direction:rtl;background:transparent}}
.g{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}}
.c{{background:#fff;border:1px solid #e6e8ec;border-radius:16px;padding:12px 16px;min-height:104px}}
.l{{font-size:13px;color:#6b7280;display:flex;align-items:center;gap:6px}}
.v{{font-size:26px;font-weight:700;color:#1d2433;font-variant-numeric:tabular-nums;line-height:1.5}} .v small{{font-size:16px;font-weight:600;color:#6b7280}}
.s{{font-size:12.5px;color:#9aa1ad}}
.bar{{height:5px;background:#eceef2;border-radius:9px;overflow:hidden;margin-top:6px}}
.bar i{{display:block;height:100%;width:0;background:#2457c5;border-radius:9px;transition:width .9s linear}}
.dot{{width:9px;height:9px;border-radius:50%;background:{mdot};display:inline-block}}
@media(max-width:560px){{.g{{gap:5px}} .c{{padding:8px 8px;min-height:100px;border-radius:12px}} .v{{font-size:16px}}
.v small{{font-size:11px}} .l{{font-size:10.5px}} .s{{font-size:10px}}}}
.live{{animation:p 1.6s infinite}} @keyframes p{{0%{{box-shadow:0 0 0 0 rgba(15,143,99,.5)}}70%{{box-shadow:0 0 0 8px rgba(15,143,99,0)}}100%{{box-shadow:none}}}}
.m{{font-size:18px;font-weight:700;color:#1d2433;margin-top:4px;line-height:1.5}}
@media (max-width:700px){{.g{{grid-template-columns:1fr}}}}
</style>
<div class="g">
<div class="c"><div class="l"><span class="dot {'live' if live else ''}"></span>حالة السوق</div>
<div class="m">{mtxt}</div><div class="s">آخر تحديث للأسعار: {when(upd, now)}</div></div>
<div class="c"><div class="l">🔄 تحديث الأسعار الجاي بعد</div>{r_html}</div>
<div class="c"><div class="l">🎯 الترتيب النهائي (2:00) بعد</div>{d_html}</div>
</div>
<script>
const R={r_ms}, D={d_ms}, WIN={REFRESH_MIN * 60 * 1000};
const pad=n=>String(n).padStart(2,'0');
function fmt(ms){{ if(ms<=0) return null; let s=Math.floor(ms/1000), d=Math.floor(s/86400); s%=86400;
  const t=pad(Math.floor(s/3600))+':'+pad(Math.floor(s%3600/60))+':'+pad(s%60);
  const tt='<bdi dir=ltr>'+t+'</bdi>'; if(!d) return tt;
  const dw = d==1?'يوم':(d==2?'يومين':d+' أيام'); return '<small>'+dw+' و </small>'+tt; }}
function tick(){{ const n=Date.now();
  const r=document.getElementById('r'); if(r){{ const f=fmt(R-n); r.innerHTML=f||'بيحدّث دلوقتي…';
    const b=document.getElementById('rb'); if(b){{ const left=Math.max(0,R-n); b.style.width=(left>WIN?0:100*(1-left/WIN))+'%'; }} }}
  const d=document.getElementById('d'); if(d){{ d.innerHTML=fmt(D-n)||'دلوقتي'; }} }}
tick(); setInterval(tick,1000);
</script>""", height=118)


# ═══════════════════════ رسومات ═══════════════════════
def daily_chart(d: pd.DataFrame, sym: str, levels: dict):
    d = d.tail(160)
    ma = {n: ss.clean[sym]["close"].rolling(n).mean().reindex(d.index) for n in (20, 50)}
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.78, .22], vertical_spacing=.03)
    x = d.index.strftime("%y-%m-%d")
    o = d["open"].fillna(d["close"].shift())
    fig.add_trace(go.Candlestick(x=x, open=o, high=d["high"].fillna(d["close"]), low=d["low"].fillna(d["close"]),
                                 close=d["close"], name=sym, increasing_line_color=GREEN, decreasing_line_color=RED,
                                 increasing_fillcolor=GREEN, decreasing_fillcolor=RED), 1, 1)
    for n, col in ((20, BLUE), (50, AMBER)):
        fig.add_trace(go.Scatter(x=x, y=ma[n], name=f"متوسط {n} يوم", line=dict(color=col, width=2)), 1, 1)
    for name, (lvl, col) in levels.items():
        fig.add_hline(y=lvl, line=dict(color=col, width=1.4, dash="dot"), annotation_text=f"{name} {lvl:.2f}",
                      annotation_position="top left", annotation_font_color="#4b5563", row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=d["volume"], marker_color=np.where(d["close"] >= o, "#9fd8c3", "#efb4b4"),
                         name="الحجم", showlegend=False), 2, 1)
    style_fig(fig, 520)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified", bargap=.3)
    fig.update_xaxes(type="category", nticks=8)
    return fig


def intraday_chart(f: pd.DataFrame, sym: str, thr: float):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[.6, .18, .22], vertical_spacing=.03)
    x = f.index.strftime("%m-%d %H:%M")
    fig.add_trace(go.Candlestick(x=x, open=f["open"], high=f["high"], low=f["low"], close=f["close"], name=sym,
                                 increasing_line_color=GREEN, decreasing_line_color=RED,
                                 increasing_fillcolor=GREEN, decreasing_fillcolor=RED), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=f["vwap"], name="VWAP", line=dict(color=AMBER, width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=f["ema9"], name="EMA9", line=dict(color=BLUE, width=2)), 1, 1)
    fig.add_trace(go.Bar(x=x, y=f["volume"], marker_color=np.where(f["close"] >= f["open"], "#9fd8c3", "#efb4b4"),
                         name="الحجم", showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=x, y=f["prob"], name="احتمالية لحظية", fill="tozeroy", line=dict(color=BLUE, width=2),
                             fillcolor="rgba(36,87,197,.10)"), 3, 1)
    fig.add_hline(y=thr, line=dict(color=GREEN, dash="dash", width=1), row=3, col=1)
    style_fig(fig, 520)
    fig.update_yaxes(tickformat=".0%", range=[0, .6], row=3, col=1)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified", bargap=.3)
    fig.update_xaxes(type="category", nticks=8)
    return fig


def pick_card(r, stake: float) -> str:
    price, chg, prob = float(r["السعر"]), float(r["التغير %"]), float(r["الاحتمالية"])
    qty = int(stake // price) if price else 0
    star = '<span class="star" title="فرصة قوية: 40% أو أكتر">⭐</span>' if r.get("⭐") else ""
    return f"""<div class="pk{' strong' if r.get('⭐') else ''}"><div class="pk-h"><div><div class="sym">{star}{r['السهم']}</div>
<div class="nm"><bdi>{r['الاسم']}</bdi></div></div>{badge(r['الحكم'])}</div>
<div class="pr"><span class="v">{price:.2f}</span><span class="chg {tone(chg)}">{pct(chg)}</span><span class="small">النهارده</span></div>
<div class="mt"><span>فرصة يوصل {ltr(TP_S)} قبل {ltr(SL_S)}</span><b>{prob:.0%}</b></div>
<div class="bar"><i style="width:{min(prob / .6, 1) * 100:.0f}%"></i></div>
<div class="lv3"><div class="lv"><div class="k">اشتري عند</div><div class="x">{price:.2f}</div></div>
<div class="lv g"><div class="k">الهدف</div><div class="x">{price * (1 + EXIT_PLAN['target'] / 100):.2f}</div></div>
<div class="lv r"><div class="k">الوقف</div><div class="x">{price * (1 - C['stop_pct'] / 100):.2f}</div></div></div>
{forecast_lines(r, qty)}
<div class="ft">الكمية المقترحة ≈ <b>{qty:,}</b> سهم ({stake:,.0f} ج) · أقصى مدة {C['horizon']} جلسات</div></div>"""


def forecast_lines(r, qty: int) -> str:
    """سطرين في الكارت: التوقع + المخاطرة + الأخبار."""
    if "الربح المتوقع %" not in r or pd.isna(r.get("الربح المتوقع %")):
        return ""
    price = float(r["السعر"])
    value = qty * price
    trader = bool(engine.settings().get("thndr_trader"))
    e = engine.exp_for_size(float(r["الربح المتوقع %"]), value, trader) if value else float(r["الربح المتوقع %"])
    per = price * e / 100
    news_s = r.get("الأخبار", "—")
    out = (f'<div class="fc"><span>🔮 متوقع يوصل لحد <b class="up">{price * (1 + r["هيوصل %"] / 100):.2f}</b></span>'
           f'<span>الربح المتوقع/سهم بعد الرسوم <b class="{tone(per)}">{per:+.2f} ج</b>'
           f'{f" (≈ {per * qty:+,.0f} ج)" if qty else ""}</span></div>'
           f'<div class="fc"><span class="risk">{r["المخاطرة"]}</span>'
           f'<span>📰 {news_s}</span></div>')
    if value:
        cost = engine.round_trip_cost_pct(value, trader)
        warn = ' — <b class="dn">أكبر من المكسب المتوقع</b>' if e <= 0 else ""
        out += f'<div class="fc"><span>🧾 رسوم ثاندر ≈ {cost:.2f}% ({cost * value / 100:,.0f} ج){warn}</span>' \
               f'<span>🏷️ {escape(str(r.get("_sector", "")))}</span></div>'
        liq = engine.liquidity_note(value, r.get("_value20"))
        if liq:
            out += f'<div class="fc"><span>{liq}</span></div>'
    return out


def breadth_strip(snap):
    """نَفَس السوق: الطالعة مقابل النازلة + اللي عملت أعلى/أدنى سعر في 52 أسبوع (مؤشرات العمق)."""
    up, down = int((snap["التغير %"] > 0).sum()), int((snap["التغير %"] < 0).sum())
    hi = lo = 0
    for s in snap["السهم"]:
        c = ss.clean.get(s, pd.DataFrame()).get("close")
        if c is None or len(c) < 120:
            continue
        c = c.dropna()
        prev = c.iloc[-251:-1]
        hi += bool(c.iloc[-1] >= prev.max())
        lo += bool(c.iloc[-1] <= prev.min())
    idx = float(ss.snap_raw["idx_ret1"].iloc[0]) if "idx_ret1" in ss.snap_raw and len(ss.snap_raw) else 0.0
    if idx > 0 and down > up:
        read = "المؤشر طالع بس الأسهم النازلة أكتر — الصعود <b>ضعيف</b> وماشي على أسهم قليلة."
    elif idx < 0 and up > down:
        read = "المؤشر نازل بس أغلب الأسهم طالعة — ممكن يكون في <b>تحسّن</b> جاي."
    elif up >= down:
        read = "أغلب الأسهم طالعة — نَفَس السوق <b>كويس</b>."
    else:
        read = "أغلب الأسهم نازلة — نَفَس السوق <b>ضعيف</b>، خلّي بالك."
    read += (" وأسهم بتعمل قمم سنوية جديدة أكتر من القيعان." if hi > lo else
             " وأسهم بتكسر قيعانها السنوية أكتر من اللي بتعمل قمم." if lo > hi else "")
    sec("🌡️ نَفَس السوق", "آخر جلسة")
    stats([("المؤشر EGX30", f'<span class="{tone(idx)}">{pct(idx)}</span>', ""),
           ("طالعة / نازلة", f'<span class="up">{up}</span> / <span class="dn">{down}</span>', f"من {len(snap)} سهم"),
           ("أعلى سعر في سنة", f"{hi}", "سهم عمل قمة جديدة"),
           ("أدنى سعر في سنة", f"{lo}", "سهم كسر قاعه")])
    html(f'<div class="small" style="margin-bottom:4px">{read}</div>')


def execution_box(price: float, target: float, stop: float, qty: int):
    """خطوات التنفيذ على ثاندر — أمر بسعر محدد بدل سعر السوق، وأمر بيع عند الهدف، والوقف بالمراقبة."""
    html(f"""<div class="box"><h4>📱 إزاي تنفّذها على ثاندر</h4>
<div class="why">1️⃣ <span>بين 2:00 و2:25: أمر <b>شراء بسعر محدد</b> عند ≈ <b>{price:.2f}</b> ({qty:,} سهم)، صالح لـ<b>يوم واحد</b>.</span></div>
<div class="why">2️⃣ <span>أول ما يتنفّذ: أمر <b>بيع بسعر محدد</b> عند الهدف <b class="up">{target:.2f}</b>، صالح <b>لحد الإلغاء</b>.</span></div>
<div class="why">3️⃣ <span>سجّل الصفقة في «صفقاتي». لو السهم قفل تحت <b class="dn">{stop:.2f}</b> → بيع.
{f"ولو طلع لـ <b>{price * (1 + EXIT_PLAN['be_at'] / 100):.2f}</b> → الوقف يطلع لسعر الشراء (البرنامج هيفكّرك)." if EXIT_PLAN.get('be_at') else ''}</span></div>
<div class="why">4️⃣ <span>بعد {C['horizon']} جلسات من غير هدف ولا وقف → بيع حتى لو خسران.
<b>متتحولش لمستثمر طويل الأجل</b> عشان السهم نزل.</span></div>
<div class="small" style="margin-top:6px">ليه سعر محدد؟ أمر «سعر السوق» بياخد من كذا عرض لحد ما يكمّل كميتك، وفي الأسهم قليلة السيولة متوسطك بيطلع أغلى.</div>
</div>""")


# ═══════════════════════ 1) الرئيسية ═══════════════════════
def page_home():
    snap = snapshot()
    sdate = snap.attrs["date"]
    mstate, _ = signals.market_status(now)
    today = now.tz_localize(None).normalize()
    countdown_strip()

    picks = snap[snap["الحكم"].str.contains("صالح")]
    fr = engine.freshness(ss.state)
    if not fr["ok"]:
        note("r", "⛔", f"<b>الأسعار مش محدّثة — متاخدش قرار دلوقتي.</b> {fr['msg']}")
    health = paper_health()
    if health["level"] in ("wait", "warn", "bad"):
        icon, cls = {"wait": ("🧪", "b"), "warn": ("🩺", "a"), "bad": ("🛑", "r")}[health["level"]]
        note(cls, icon, f"<b>فترة التجربة:</b> {health['verdict']}. "
                        + ("اشتغل بمبالغ صغيرة أو على الورق لحد ما الأداء الحقيقي يثبت." if health["level"] == "wait" else ""))
    if sdate == today and mstate == "closing":
        note("g", "✅", "<b>ده وقت الشراء.</b> الترتيب نهائي — اشتري الفرص اللي تحت على ثاندر دلوقتي لحد 2:25.")
    elif sdate == today and mstate == "open":
        note("b", "ℹ️", "الجلسة شغالة والترتيب <b>مبدئي</b>. الترتيب النهائي الساعة 2:00 — سيب الصفحة مفتوحة وهتتحدّث لوحدها.")
    else:
        note("a", "🕑", f"الترتيب ده من جلسة <b>{DAYS_AR[sdate.dayofweek]} {ltr(f'{sdate:%Y-%m-%d}')}</b> اللي خلصت. "
                        "الشراء بيبقى <b>في نفس يوم الترشيح</b> بين 2:00 و2:25 — استنى ترتيب الجلسة الجاية.")

    breadth_strip(snap)

    sec("🎯 فرص النهارده", f"{len(picks)} من {len(snap)} سهم على ثاندر")
    if picks.empty:
        html('<div class="empty">مفيش فرص قوية النهارده.<br><b>عدم الشراء قرار كمان</b> — شوف قايمة كل الأسهم تحت.</div>')
    else:
        conc = engine.concentration(list(picks["السهم"].head(3)), snap)
        if conc:
            note("a", "🧺", f"<b>{' و'.join(conc['same'])}</b> من نفس القطاع (<b>{conc['sector']}</b>) — لو خبر وحش جه للقطاع "
                            "هيقعوا مع بعض. متحطش فلوسك كلها في قطاع واحد."
                            + (f" أقرب بديل من قطاع تاني: <b>{conc['alt']}</b>." if conc["alt"] else ""))
        stake = stake_amount()
        reg = engine.market_regime(ss.snap_raw)
        if reg["weak"]:
            note("a", "📉", reg["msg"])
        cur_s = engine.settings()
        if cur_s.get("small_mode"):
            res = engine.small_pick(snap, cur_s, stake, [t for t in portfolio.load() if t["status"] == "open"])
            skipped = ("<br><span class='small'>اتخطّينا: " + " · ".join(f"{a} ({b})" for a, b in res["skipped"]) + "</span>"
                       if res["skipped"] else "")
            if res["busy"]:
                note("a", "💼", f"<b>وضع المبلغ الصغير:</b> معاك صفقة مفتوحة في <b>{res['busy']['symbol']}</b> — "
                                "مفيش شراء جديد لحد ما تقفلها.")
            elif res["pick"] is not None:
                pr = res["pick"]
                q = engine.affordable_qty(stake, round(float(pr["السعر"]) * 1.002, 2), bool(cur_s.get("thndr_trader")))
                note("g", "🎯", f"<b>وضع المبلغ الصغير ({engine.STYLES[cur_s.get('style', 'active')]}):</b> "
                                f"اشتري <b>{pr['السهم']}</b> بس — حوالي <b>{q:,} سهم</b> ({q * float(pr['السعر']):,.0f} ج). "
                                f"الباقي للعرض بس.{skipped}")
            else:
                note("a", "✋", f"<b>وضع المبلغ الصغير:</b> مفيش فرصة النهارده تستاهل الرسوم — عدم الشراء قرار كمان.{skipped}")
        else:
            note("g", "🧺", f"<b>قسّم فلوس النهارده على أول {min(3, len(picks))} فرص بالتساوي</b> (≈ {stake:,.0f} ج لكل سهم) "
                            "بدل ما تحطها كلها في سهم واحد — في الاختبار ده رفع العائد السنوي من 54% لـ 93% بنفس المخاطرة تقريبًا."
                            + (" الأسهم اللي عليها ⭐ فرصتها 40% أو أكتر (تاريخيًا كسبت 70% من المرات)." if picks["⭐"].any() else ""))
        cols = st.columns(3, gap="small")
        for i, (_, r) in enumerate(picks.head(6).iterrows()):
            with cols[i % 3]:
                html(pick_card(r, stake))
                st.button("تفاصيل السهم ←", key=f"open_{r['السهم']}", width="stretch",
                          on_click=go_to(PAGES[1], sel_sym=r["السهم"]))
        if len(picks) >= 2:
            st.button("⚖️ قارن الفرص دي ببعض", on_click=go_to(PAGES[2], cmp=list(picks["السهم"].head(4))))

    live_news_section(list(snap["السهم"]), dict(zip(snap["السهم"], snap["الاسم"])))

    sec("📋 كل الأسهم", "مرتبة من الأقوى للأضعف")
    f1, f2 = st.columns([1, 2])
    with f1:
        q = st.text_input("ابحث", placeholder="🔎 ابحث باسم السهم أو الرمز", label_visibility="collapsed")
    with f2:
        flt = st.segmented_control("الفلتر", ["الكل", "⭐ قوية", "فرصة", "راقب", "ابعد"], default="الكل", key="flt",
                                   label_visibility="collapsed")
    view = snap.copy()
    key = {"فرصة": "صالح", "راقب": "راقب", "ابعد": "بلاش"}.get(flt or "الكل")
    if key:
        view = view[view["الحكم"].str.contains(key)]
    if flt == "⭐ قوية":
        view = view[view["⭐"]]
    view = view.assign(الحكم=np.where(view["⭐"], "⭐ " + view["الحكم"], view["الحكم"]))
    if q:
        view = view[view["السهم"].str.contains(q.upper()) | view["الاسم"].str.contains(q, case=False)]
    view = view.assign(الحكم=view["الحكم"].str.replace("صالح", "فرصة").str.replace("بلاش", "ابعد"))
    cols = ["الترتيب", "السهم", "الاسم", "الحكم", "السعر", "التغير %", "الاحتمالية"]
    if "المخاطرة" in view:
        cols += ["هيوصل %", "أوحش سيناريو %", "ربح السهم ج", "المخاطرة"]
    cols += ["الأخبار"]
    st.dataframe(view[cols],
                 hide_index=True, width="stretch", height=min(42 + 35 * len(view), 560), column_config={
                     "الترتيب": st.column_config.NumberColumn("#", format="%d", width="small"),
                     "السهم": st.column_config.TextColumn(width="small"),
                     "السعر": st.column_config.NumberColumn(format="%.2f"),
                     "التغير %": st.column_config.NumberColumn("النهارده %", format="%+.2f"),
                     "الاحتمالية": st.column_config.ProgressColumn("فرصة الهدف", format="percent", min_value=0, max_value=0.6),
                     "هيوصل %": st.column_config.NumberColumn("متوقع يطلع %", format="%+.1f",
                                                              help="أعلى سعر متوقع خلال 6 جلسات (التوقع الوسط)"),
                     "أوحش سيناريو %": st.column_config.NumberColumn("ممكن ينزل %", format="%+.1f",
                                                                     help="السيناريو الوحش: 2 من كل 10 مرات بينزل أكتر من كده"),
                     "ربح السهم ج": st.column_config.NumberColumn("الربح المتوقع/سهم", format="%+.2f ج",
                                                                  help="متوسط صافي الربح للسهم الواحد بخطة البرنامج بعد العمولة"),
                     "الأخبار": st.column_config.TextColumn("أخبار 5 أيام", width="small"),
                 })
    html('<div class="small">أداة مساعدة مبنية على اختبار تاريخي — مش نصيحة استثمارية.</div>')


# ═══════════════════════ 2) تحليل سهم ═══════════════════════
def page_stock():
    snap = snapshot()
    names = snap.set_index("السهم")["الاسم"]
    options = list(snap["السهم"])
    if ss.get("sel_sym") not in options:
        ss.sel_sym = options[0]
    sym = st.selectbox("السهم", options, key="sel_sym", format_func=lambda s: f"{s} — {names[s]}",
                       label_visibility="collapsed")
    r = snap.set_index("السهم").loc[sym]
    prow = ss.snap_raw.set_index("symbol").loc[[sym]]
    p = prow.iloc[0]
    rank = int(r["الترتيب"]) if pd.notna(r["الترتيب"]) else None
    rec = model.rank_record(swing, rank) if rank else None
    price, chg, prob = float(r["السعر"]), float(r["التغير %"]), float(r["الاحتمالية"])
    target, stop = price * (1 + EXIT_PLAN["target"] / 100), price * (1 - C["stop_pct"] / 100)
    sector = data.sectors().get(sym, "")

    html(f"""<div class="box"><div class="head"><div>
<div style="display:flex;gap:10px;align-items:center"><span class="sym" style="font-size:1.6rem">{sym}</span>{badge(r['الحكم'])}</div>
<div class="nm" style="min-height:0"><bdi>{r['الاسم']}</bdi>{' · ' + sector if sector else ''}</div></div>
<div style="text-align:left"><div class="big">{price:.2f} <span class="chg {tone(chg)}" style="font-size:1rem">{pct(chg)}</span></div>
<div class="small">{r['السبب']}</div></div></div>
<div class="mt" style="margin-top:14px"><span>فرصة يوصل {ltr(TP_S)} قبل ما ينزل {ltr(SL_S)} خلال {C['horizon']} جلسات</span>
<b>{prob:.0%} <span class="small">(المتوسط {swing_rep['base_rate']:.0%})</span></b></div>
<div class="bar"><i style="width:{min(prob / .6, 1) * 100:.0f}%"></i></div></div>""")

    side, main = st.columns([1, 2], gap="medium")
    with side:
        stake = stake_amount()
        qty = int(stake // price) if price else 0
        hist =(f'<div class="row"><span class="k">نفس الترتيب تاريخيًا</span><span class="x">كسب {rec["win_rate"]:.0%} '
                f'· {pct(rec["avg_net_ret"])}</span></div>') if rec else ""
        html(f"""<div class="box"><h4>📝 خطة الصفقة</h4>
<div class="row"><span class="k">اشتري عند</span><span class="x">≈ {price:.2f}</span></div>
<div class="row"><span class="k">الهدف (بيع بمكسب)</span><span class="x up">{target:.2f}</span></div>
<div class="row"><span class="k">الوقف (بيع بخسارة)</span><span class="x dn">{stop:.2f}</span></div>
<div class="row"><span class="k">أقصى مدة</span><span class="x">{C['horizon']} جلسات</span></div>
<div class="row"><span class="k">الكمية</span><span class="x">{qty:,} سهم ≈ {qty * price:,.0f} ج</span></div>
<div class="row"><span class="k">أقصى خسارة متوقعة</span><span class="x dn">≈ {qty * (price - stop):,.0f} ج</span></div>{hist}</div>""")
        forecast_box(r, price, qty, float(p["atr_pct"]))
        if "صالح" in r["الحكم"]:
            execution_box(price, target, stop, qty)
        exit_box(price, float(p["atr_pct"]))
        pos, neg = signals.explain(swing, prow)[0]
        rows = "".join(f"<div class='why'><span class='up'>▲</span>{n}</div>" for n, _, _ in pos)
        rows += "".join(f"<div class='why'><span class='dn'>▼</span>{n}</div>" for n, _, _ in neg)
        html(f'<div class="box"><h4>🤔 ليه الحكم ده؟</h4>{rows}</div>')
        checks = [
            ("فوق متوسط 50 يوم", p["dist_ma50"] > 0), ("فوق متوسط 200 يوم", p["dist_ma200"] > 0),
            ("مش متشبع شراء (RSI أقل من 70)", p["rsi14"] < 70), ("سيولة كويسة (20 مليون/يوم أو أكتر)", p["log_value20"] >= np.log1p(20e6)),
            ("أقوى من السوق الشهر ده", p["rs20"] > 0), ("السوق نفسه في اتجاه صاعد", p["idx_dist_ma50"] > 0),
        ]
        rows = "".join(f"<div class='why'>{'✅' if ok else '➖'} {label}</div>" for label, ok in checks)
        html(f'<div class="box"><h4>📐 الصورة الفنية</h4>{rows}<div class="small" style="margin-top:6px">للمعلومية — الحكم جاي من الموديل.</div></div>')
    with main:
        view = st.segmented_control("الشارت", ["يومي (6 شهور)", "لحظي 15 دقيقة (تجريبي)"], default="يومي (6 شهور)",
                                    key="chart_view", label_visibility="collapsed")
        if (view or "يومي").startswith("يومي"):
            st.plotly_chart(daily_chart(ss.clean[sym], sym, {"الهدف": (target, GREEN), "الوقف": (stop, RED)}),
                            width="stretch", config={"displayModeBar": False})
        else:
            if "panel_final" not in ss:
                ss.panel_final = F.daily_panel(ss.clean, ss.idx_d)
            f = signals.intraday_view(sym, ss.m15, ss.panel_final, ss.idx_15, intra)
            if f is None:
                note("b", "ℹ️", "مفيش بيانات 15 دقيقة للسهم ده.")
            else:
                st.plotly_chart(intraday_chart(f, sym, 0.45), width="stretch", config={"displayModeBar": False})
                note("a", "⚠️", "الموديل اللحظي <b>تجريبي</b> — استخدمه للتوقيت بس. على ثاندر من غير «ثاندر تريدر» "
                                "مش هتقدر تبيع في نفس اليوم، فمتعتمدش على المضاربة اللحظية.")
        st.button("⚖️ قارن السهم ده بغيره", on_click=go_to(PAGES[2], cmp=[sym] + [s for s in snap["السهم"].head(3) if s != sym][:2]))
        news_box(sym)


def forecast_box(r, price: float, qty: int, atr_pct: float):
    """التوقعات: هيوصل لفين / ممكن ينزل لفين / الربح المتوقع للسهم الواحد + المخاطرة."""
    if fc is None or pd.isna(r.get("الربح المتوقع %")):
        return
    up50, up80, dn20, exp = (float(r[k]) for k in ("هيوصل %", "أحسن سيناريو %", "أوحش سيناريو %", "الربح المتوقع %"))
    per = price * exp / 100
    cs = fc.get("class_stats", {}).get(r["المخاطرة"])
    hist = (f'<div class="small" style="margin-top:6px">تاريخيًا الأسهم في الفئة دي: كسبت {cs["win"]:.0%} من المرات · '
            f'متوسط الصفقة {pct(cs["avg_net"])} بعد العمولة.</div>') if cs else ""
    warn = ""
    if dn20 < -C["stop_pct"]:
        warn = (f'<div class="small" style="margin-top:4px">⚠️ النزول المتوقع في السيناريو الوحش ({pct(dn20)}) أعمق من الوقف '
                f'({pct(-C["stop_pct"])}) — احتمال يضرب الوقف من هزة عادية.</div>')
    html(f"""<div class="box"><h4>🔮 التوقعات (6 جلسات)</h4>
<div class="row"><span class="k">متوقع يوصل لحد</span><span class="x up">{price * (1 + up50 / 100):.2f} ({pct(up50)})</span></div>
<div class="row"><span class="k">لو ماشي كويس ممكن يوصل</span><span class="x up">{price * (1 + up80 / 100):.2f} ({pct(up80)})</span></div>
<div class="row"><span class="k">لو ماشي وحش ممكن ينزل لحد</span><span class="x dn">{price * (1 + dn20 / 100):.2f} ({pct(dn20)})</span></div>
<div class="row"><span class="k">الربح المتوقع للسهم الواحد</span><span class="x {tone(per)}">{per:+.2f} ج ({pct(exp)})</span></div>
<div class="row"><span class="k">لكميتك ({qty:,} سهم)</span><span class="x {tone(per)}">≈ {per * qty:+,.0f} ج</span></div>
<div style="margin-top:10px"><span class="badge {'r' if '⚠️' in r['المخاطرة'] else 'a' if '🔥' in r['المخاطرة'] else 'g'}">{r['المخاطرة']}</span></div>
<div class="small" style="margin-top:6px">{r['_risk_why']}</div>{hist}{warn}
<div class="small" style="margin-top:6px;opacity:.8">«متوقع يوصل» = نص المرات بيعدّيه · «لو ماشي كويس/وحش» = 2 من كل 10 مرات بيعدّيه.
الربح المتوقع = متوسط اللي حصل فعلًا تاريخيًا للأسهم اللي في نفس مستوى التوقع (بعد العمولة) — الصفقة الواحدة ممكن تكسب أو تخسر.</div></div>""")


def ago_text(t: pd.Timestamp) -> str:
    m = int((pd.Timestamp.now(tz=config.TZ) - t).total_seconds() // 60)
    return "دلوقتي" if m < 1 else f"من {m} دقيقة" if m < 60 else f"من {m // 60} ساعة" if m < 1440 else f"من {m // 1440} يوم"


def exit_box(price: float, atr_pct: float):
    """إمتى تخرج — حسب خطة الخروج اللي كسبت في الاختبار التاريخي."""
    plan = EXIT_PLAN
    tp, sl = price * (1 + plan["target"] / 100), price * (1 - plan["stop"] / 100)
    steps = [f"🎯 لو وصل <b class='up'>{tp:.2f}</b> (+{plan['target']:g}%) → بيع بالمكسب.",
             f"🛑 لو قفل تحت <b class='dn'>{sl:.2f}</b> (−{plan['stop']:g}%) → بيع فورًا، متستناش يرجع."]
    if plan.get("be_at"):
        steps.append(f"🔒 لو طلع لـ <b>{price * (1 + plan['be_at'] / 100):.2f}</b> (+{plan['be_at']:g}%) → "
                     f"ارفع الوقف لسعر الشراء <b>{price * (1 + config.COST_PCT / 100):.2f}</b> — كده مبقتش هتخسر.")
    if plan.get("trail_at"):
        steps.append(f"📈 لو طلع فوق <b>{price * (1 + plan['trail_at'] / 100):.2f}</b> (+{plan['trail_at']:g}%) → "
                     f"خلّي الوقف دايمًا أقل من أعلى سعر وصله بـ <b>{plan['trail_atr'] * atr_pct:.1f}%</b> (وقف متحرك بيحمي المكسب).")
    if plan.get("cut_day"):
        steps.append(f"⏱️ لو عدّى {plan['cut_day']} جلسات ولسه خسران → اخرج بدري.")
    steps.append(f"⏳ بعد {C['horizon']} جلسات من غير هدف ولا وقف → بيع.")
    rows = "".join(f"<div class='why'><span>{s}</span></div>" for s in steps)
    html(f'<div class="box"><h4>🚪 إمتى تخرج؟</h4>{rows}<div class="small" style="margin-top:6px">'
         f'الخطة دي «{escape(plan["name"])}» — اتختارت لأنها كسبت أكتر في الاختبار على الترشيحات القديمة. '
         f'«صفقاتي» بتحسب الوقف المتحدّث لوحدها كل يوم.</div></div>')


def news_box(sym: str):
    df = news.recent(sym, 10)
    s = news.summary(sym, days=5)
    polled = news.last_polled()
    head = (f'<div class="small" style="margin-bottom:6px">آخر 5 أيام: <b>{s["n"]}</b> خبر · {s["label"]}'
            f'{" · اتحدّثت " + ago_text(polled) if polled is not None else ""}</div>')
    if df.empty:
        html(f'<div class="box"><h4>📰 آخر الأخبار</h4>{head}<div class="small">مفيش أخبار متسجلة للسهم ده من المصادر الموثوقة.</div></div>')
        return
    rows = ""
    for _, n in df.iterrows():
        tg = "".join(f'<span class="tag">{t}</span>' for t in news.tags(n))
        extra = ""
        if pd.notna(n.get("pct")) and n.get("pct"):
            extra += f'<span class="tag">{n["pct"]:g}%</span>'
        if pd.notna(n.get("div_amt")) and n.get("div_amt"):
            extra += f'<span class="tag t1">{n["div_amt"]:g} ج/سهم</span>'
        mood = "🟢" if n["tone"] >= 0.25 else "🔴" if n["tone"] <= -0.25 else "⚪"
        age = (now.tz_localize(None) - n["ts"])
        ago = (f"من {max(int(age.total_seconds() // 60), 1)} دقيقة" if age < pd.Timedelta(hours=1)
               else f"من {int(age.total_seconds() // 3600)} ساعة" if age < pd.Timedelta(days=1)
               else f"من {age.days} يوم" if age < pd.Timedelta(days=30) else f"{n['ts']:%Y-%m-%d}")
        trust = f'<span class="tag t1">رسمي</span>' if n.get("trust", 0) >= 1 else ""
        title = escape(str(n["t"]))
        link = str(n.get("link") or "")
        title = f'<a href="{escape(link)}" target="_blank" rel="noopener">{title}</a>' if link.startswith("http") else title
        rows += (f'<div class="nw"><div>{mood} {title}</div><div class="meta">{escape(str(n.get("src", "")))} {trust} · {ago} '
                 f'{tg}{extra}</div></div>')
    html(f'<div class="box"><h4>📰 آخر الأخبار</h4>{head}{rows}'
         f'<div class="small" style="margin-top:8px">من مصادر موثوقة بس (صحافة مالية + جهات رسمية) · دوس على الخبر يفتح من المصدر.</div></div>')


def live_news_section(symbols: list[str], names: dict):
    df = news.latest_all(symbols, hours=48, n=8)
    polled = news.last_polled()
    sec("📰 أخبار الشركات (آخر 48 ساعة)", f"بتتحدّث كل 3 دقايق وقت السوق{' · آخر تحديث ' + ago_text(polled) if polled is not None else ''}")
    if df.empty:
        html('<div class="empty">مفيش أخبار جديدة عن أسهم ثاندر في آخر يومين.</div>')
        return
    rows = ""
    for _, n in df.iterrows():
        mood = "🟢" if n["tone"] >= 0.25 else "🔴" if n["tone"] <= -0.25 else "⚪"
        tg = "".join(f'<span class="tag">{t}</span>' for t in news.tags(n))
        link = str(n.get("link") or "")
        title = escape(str(n["t"]))
        title = f'<a href="{escape(link)}" target="_blank" rel="noopener">{title}</a>' if link.startswith("http") else title
        rows += (f'<div class="nw"><div>{mood} <b>{n["symbol"]}</b> · {title}</div>'
                 f'<div class="meta">{escape(names.get(n["symbol"], ""))} · {escape(str(n.get("src", "")))} · '
                 f'{ltr(f"{n.ts:%H:%M}")} {DAYS_AR[n.ts.dayofweek]} {tg}</div></div>')
    html(f'<div class="box">{rows}</div>')


# ═══════════════════════ 3) مقارنة ═══════════════════════
PERIODS = {"شهر": 21, "3 شهور": 63, "6 شهور": 126, "سنة": 250}


def compare_metrics(syms, snap, raw):
    s_snap, s_raw, sectors = snap.set_index("السهم"), raw.set_index("symbol"), data.sectors()
    # (الاسم، دالة القيمة، دالة العرض، الأفضل: high/low/None)
    rows = [
        ("الحكم", lambda s: s_snap.at[s, "الحكم"], lambda v: badge(v), None),
        ("فرصة يوصل الهدف", lambda s: s_snap.at[s, "الاحتمالية"], lambda v: f"{v:.0%}", "high"),
        ("الترتيب النهارده", lambda s: s_snap.at[s, "الترتيب"], lambda v: "—" if pd.isna(v) else f"#{int(v)}", "low"),
        ("السعر", lambda s: s_snap.at[s, "السعر"], lambda v: f"{v:.2f}", None),
        ("النهارده", lambda s: s_raw.at[s, "ret1"], lambda v: f'<span class="{tone(v)}">{pct(v)}</span>', "high"),
        ("أداء أسبوع", lambda s: s_raw.at[s, "ret5"], lambda v: f'<span class="{tone(v)}">{pct(v, 1)}</span>', "high"),
        ("أداء شهر", lambda s: s_raw.at[s, "ret20"], lambda v: f'<span class="{tone(v)}">{pct(v, 1)}</span>', "high"),
        ("أداء 3 شهور", lambda s: s_raw.at[s, "ret60"], lambda v: f'<span class="{tone(v)}">{pct(v, 1)}</span>', "high"),
        ("التذبذب اليومي (كل ما يقل أهدى)", lambda s: s_raw.at[s, "atr_pct"], lambda v: ltr(f"{v:.1f}%"), "low"),
        ("السيولة (متوسط تداول يومي)", lambda s: np.expm1(s_raw.at[s, "log_value20"]) / 1e6, lambda v: f"{v:,.0f} مليون ج", "high"),
        ("قوته مقابل السوق (شهر)", lambda s: s_raw.at[s, "rs20"], lambda v: f'<span class="{tone(v)}">{pct(v, 1)}</span>', "high"),
        ("RSI", lambda s: s_raw.at[s, "rsi14"], lambda v: f"{v:.0f}", None),
        ("فوق متوسط 50 يوم", lambda s: s_raw.at[s, "dist_ma50"] > 0, lambda v: "✅" if v else "➖", None),
        ("القطاع", lambda s: sectors.get(s, "—"), lambda v: f"<span class='small' style='color:#4b5563'>{v}</span>", None),
    ]
    head = "".join(f'<th><span class="dot" style="background:{SERIES[i]}"></span>{s}</th>' for i, s in enumerate(syms))
    body = ""
    for label, get, show, better in rows:
        vals = []
        for s in syms:
            try:
                vals.append(get(s))
            except Exception:
                vals.append(np.nan)
        best = None
        if better and len(syms) > 1:
            num = pd.Series([v if isinstance(v, (int, float, np.floating)) else np.nan for v in vals], dtype=float)
            if num.notna().sum() > 1:
                best = num.idxmax() if better == "high" else num.idxmin()
        cells = ""
        for i, v in enumerate(vals):
            txt = "—" if (isinstance(v, float) and np.isnan(v)) else show(v)
            cells += f'<td class="{"best" if i == best else ""}">{txt}</td>'
        body += f'<tr><td class="k">{label}</td>{cells}</tr>'
    return f'<table class="cmp"><tr><th style="text-align:right">المقارنة</th>{head}</tr>{body}</table>'


def page_compare():
    snap = snapshot()
    names = snap.set_index("السهم")["الاسم"]
    options = list(snap["السهم"])
    if not ss.get("cmp"):
        ss.cmp = options[:3]
    ss.cmp = [s for s in ss.cmp if s in options][:4]
    html('<div class="hello">⚖️ قارن بين الأسهم</div><p class="lead">اختار من 2 لـ 4 أسهم وشوف مين أقوى في كل حاجة — '
         'الخانة الخضرا هي الأفضل في الصف بتاعها.</p>')
    a, b = st.columns([3, 1.3])
    with a:
        syms = st.multiselect("الأسهم", options, key="cmp", max_selections=4,
                              format_func=lambda s: f"{s} · {' '.join(str(names[s]).split()[:2])}",
                              placeholder="اختار الأسهم...", label_visibility="collapsed")
    with b:
        per = st.segmented_control("المدة", list(PERIODS), default="3 شهور", key="cmp_per", label_visibility="collapsed")
    if len(syms) < 2:
        html('<div class="empty">اختار سهمين على الأقل عشان تقارن.</div>')
        return
    n = PERIODS.get(per or "3 شهور", 63)

    # منحنى «لو حطيت 100 جنيه» — محور واحد، كل الأسهم بتبدأ من نفس النقطة
    fig = go.Figure()
    finals = []
    for i, s in enumerate(syms):
        c = ss.clean[s]["close"].dropna().tail(n + 1)
        if c.empty:
            continue
        y = c / c.iloc[0] * 100
        finals.append((s, float(y.iloc[-1]), i))
        fig.add_trace(go.Scatter(x=c.index, y=y, name=s, mode="lines", line=dict(color=SERIES[i], width=2.2),
                                 hovertemplate=f"<b>{s}</b> %{{y:.1f}} ج<extra></extra>"))
        fig.add_trace(go.Scatter(x=[c.index[-1]], y=[y.iloc[-1]], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=9, color=SERIES[i], line=dict(color="#fff", width=2))))
        fig.add_annotation(x=c.index[-1], y=y.iloc[-1], text=f"<b>{s}</b> {y.iloc[-1] - 100:+.1f}%", showarrow=False,
                           xanchor="left", xshift=8, font=dict(color="#1d2433", size=12))
    fig.add_hline(y=100, line=dict(color="#c9ced6", width=1, dash="dot"))
    style_fig(fig, 420)
    fig.update_layout(hovermode="x unified")
    xs = [t.x for t in fig.data if len(t.x)]
    if xs:
        lo, hi = min(x[0] for x in xs), max(x[-1] for x in xs)
        fig.update_xaxes(range=[lo, hi + (hi - lo) * 0.16])   # مساحة لأسماء الأسهم آخر كل خط
    sec(f"📈 لو حطيت 100 جنيه من {per or '3 شهور'}", "كام بقوا النهارده")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    if finals:
        best = max(finals, key=lambda t: t[1])
        worst = min(finals, key=lambda t: t[1])
        html(f'<div class="small" style="margin:-4px 0 6px">الأحسن في المدة دي <b style="color:#1d2433">{best[0]}</b> '
             f'({pct(best[1] - 100, 1)}) · الأضعف <b style="color:#1d2433">{worst[0]}</b> ({pct(worst[1] - 100, 1)})</div>')

    sec("📊 جنب بعض")
    html(compare_metrics(syms, snap, ss.snap_raw))
    top = snap[snap["السهم"].isin(syms)].sort_values("الاحتمالية", ascending=False).iloc[0]
    note("b", "💡", f"حسب الموديل، <b>{top['السهم']}</b> صاحب أعلى فرصة يوصل الهدف ({float(top['الاحتمالية']):.0%}) "
                   f"وحكمه «{top['الحكم'].split(' ')[-1].replace('صالح', 'فرصة').replace('بلاش', 'ابعد')}».")


# ═══════════════════════ 4) صفقاتي ═══════════════════════
def page_trades():
    html('<div class="hello">💼 صفقاتي</div><p class="lead">سجّل الأسهم اللي اشتريتها على ثاندر، والبرنامج هيقولك إمتى تبيع.</p>')
    note("b", "🧭", "<b>قواعد ثابتة:</b> اشتغل بفلوس مش هتحتاجها خلال سنة · التزم بالهدف والوقف والمدة زي ما هم · "
                    "متغيّرش صفتك وانت جوه الصفقة (مضارب يبقى مستثمر عشان السهم نزل) · إدارة المخاطر أهم من التحليل.")
    with st.form("add_trade", clear_on_submit=True):
        a, b, c, d = st.columns([1.3, 1, 1, 1])
        t_sym = a.selectbox("السهم", list(snapshot()["السهم"]))
        t_price = b.number_input("سعر الشراء", 0.0, 1e6, 0.0, 0.01, format="%.2f")
        t_qty = c.number_input("الكمية", 0, 10_000_000, 0, 1)
        t_date = d.date_input("تاريخ الشراء", now.date())
        if st.form_submit_button("➕ سجّل الصفقة"):
            if t_price <= 0 or t_qty <= 0:
                st.error("اكتب سعر الشراء والكمية الأول.")
            else:
                portfolio.add(t_sym, t_price, t_qty, str(t_date), EXIT_PLAN["target"], EXIT_PLAN["stop"])
                st.rerun()
    trades = portfolio.load()
    open_t = [t for t in trades if t["status"] == "open"]
    sec("📂 صفقات مفتوحة", f"{len(open_t)} صفقة")
    if not open_t:
        html('<div class="empty">مفيش صفقات مفتوحة. لما تشتري سهم سجّله فوق.</div>')
    for t in open_t:
        atr = ss.snap_raw.set_index("symbol")["atr_pct"].get(t["symbol"]) if "atr_pct" in ss.snap_raw else None
        s = portfolio.status(t, ss.clean, EXIT_PLAN, atr)
        pv = s["pnl_pct"] or 0
        cls = {"red": "r", "green": "g", "orange": "a"}.get(s["color"], "a")
        html(f"""<div class="box"><div class="head"><div style="display:flex;gap:10px;align-items:center">
<span class="sym">{t['symbol']}</span><span class="badge {cls}">{s['advice']}</span></div>
<div class="big {tone(pv)}" style="font-size:1.5rem">{pct(pv) if s['pnl_pct'] is not None else '—'}</div></div>
<div class="lv3" style="grid-template-columns:repeat(auto-fit,minmax(110px,1fr))">
<div class="lv"><div class="k">اشتريت بـ</div><div class="x">{t['entry_price']:.2f}</div></div>
<div class="lv"><div class="k">دلوقتي</div><div class="x">{s['price'] or 0:.2f}</div></div>
<div class="lv g"><div class="k">الهدف</div><div class="x">{t['target']:.2f}</div></div>
<div class="lv r"><div class="k">الوقف {'(اتحدّث)' if s['stop'] > t['stop'] else ''}</div><div class="x">{s['stop']:.2f}</div></div>
<div class="lv"><div class="k">جلسات عدّت</div><div class="x">{s['days']} من {C['horizon']}</div></div></div>
{''.join(f'<div class="small" style="margin-top:6px">{n}</div>' for n in s['notes'])}
<div class="ft">تاريخ الشراء {ltr(t['entry_date'])}</div></div>""")
        x1, x2, _ = st.columns([1, 1, 4])
        if x1.button("✔️ بعت السهم", key="c" + t["id"]):
            portfolio.close(t["id"], s["price"] or t["entry_price"])
            st.rerun()
        with x2.popover("🗑️ امسح"):
            delete_form(t)
    closed = [t for t in trades if t["status"] == "closed"]
    if closed:
        df = pd.DataFrame(closed)
        df["الربح %"] = (df["exit_price"] / df["entry_price"] - 1) * 100 - config.COST_PCT
        sec("📁 صفقات خلصت", f"{len(df)} صفقة")
        stats([("نسبة الكسب", f"{(df['الربح %'] > 0).mean():.0%}", ""),
               ("متوسط الصفقة", pct(df["الربح %"].mean()), "بعد العمولة")])
        st.dataframe(df[["symbol", "entry_date", "entry_price", "exit_date", "exit_price", "الربح %"]].rename(columns={
            "symbol": "السهم", "entry_date": "اشتريت", "entry_price": "بسعر", "exit_date": "بعت", "exit_price": "بسعر البيع"}),
            hide_index=True, width="stretch", column_config={"الربح %": st.column_config.NumberColumn(format="%+.2f")})
        with st.expander("🗑️ امسح صفقة متسجلة بالغلط"):
            labels = {t["id"]: f"{t['symbol']} · اشتريت {t['entry_date']} بـ {t['entry_price']:.2f}" for t in closed}
            pick = st.selectbox("الصفقة", list(labels), format_func=labels.get, key="del_closed")
            delete_form(next(t for t in closed if t["id"] == pick))


def delete_form(t: dict):
    """مسح صفقة — محمي بباسورد عشان محدش يمسح بالغلط."""
    with st.form("del_" + t["id"], clear_on_submit=True, border=False):
        st.caption(f"هتمسح صفقة {t['symbol']} نهائيًا. اكتب الباسورد للتأكيد.")
        pw = st.text_input("الباسورد", type="password", key="pw_" + t["id"])
        if st.form_submit_button("تأكيد المسح", type="primary"):
            if portfolio.delete(t["id"], pw):
                st.toast(f"اتمسحت صفقة {t['symbol']} ✔️")
                st.rerun()
            else:
                st.error("الباسورد غلط — الصفقة متمسحتش.")


# ═══════════════════════ 5) النتايج ═══════════════════════
def paper_portfolio():
    """المحفظة الوهمية: لو كنت سمعت كلام البرنامج — كنت كسبت ولا خسرت؟ + البرنامج اتعلّم إيه من ده."""
    s = engine.settings()
    trader = s.get("thndr_trader", False)
    sec("💼 المحفظة الوهمية: لو كنت سمعت كلام البرنامج")
    amount = float(st.number_input("لو حطيت في كل صفقة (جنيه)", 500, 100_000, int(min(100_000, max(500, s["cap"] // 5 // 100 * 100))),
                                   step=500, key="paper_amt",
                                   help="البرنامج «بيشتري» على الورق كل سهم من الخمسة بالمبلغ ده — والحسبة بعد رسوم ثاندر الحقيقية."))
    plan = journal._plan()
    note("b", "🛒", f"كل يوم الساعة 2:00 البرنامج <b>بيشتري على الورق</b> أعلى 5 أسهم بـ {amount:,.0f} جنيه لكل سهم، "
                   f"و<b>بيبيع لوحده</b> بخطة الخروج: هدف +{plan['target']:g}% · وقف −{plan['stop']:g}%"
                   + (f" · لو طلع +{plan['be_at']:g}% الوقف يطلع لسعر الشرا" if plan.get("be_at") else "")
                   + f" · وإلا بيبيع بعد {config.SWING['horizon']} جلسات. مفيش فلوس حقيقية — ده بس عشان تشوف لو كنت مشيت وراه.")

    t1, t2 = st.tabs(["🟢 من يوم ما بدأنا (حقيقي)", "📜 آخر 3 شهور (محسوب على الماضي)"])
    with t2:
        paper_backfill(amount, trader)
    with t1:
        jr = journal.evaluate(ss.clean)
        if jr.empty:
            html('<div class="empty">المحفظة لسه فاضية — بتبدأ أول ما البرنامج يسجّل ترشيحات الساعة 2:00 في يوم تداول.</div>')
            return
        jr = journal.paper_money(jr, amount, trader)
        sc = journal.scenarios(jr)
        paper_cards(sc)
        if sc[0]["done"] < 30:
            html(f'<div class="small">⚠️ لسه {sc[0]["done"]} صفقة بس خلصت — أول كام أسبوع النتيجة بتبقى حظ أكتر منها مهارة. '
                 'احكم بعد 30 صفقة على الأقل.</div>')
        paper_table(jr, amount)
        paper_insights_learning(jr)


def paper_cards(sc: list[dict]):
    main = sc[0]
    items = [("لو اشتريت الخمسة كل يوم", f"{main['egp']:+,.0f} ج",
              f"{main['done']} صفقة خلصت" + (f" · كسبانة {main['win']:.0%}" if main["win"] is not None else ""))]
    if main["open"]:
        items.append(("الصفقات المفتوحة دلوقتي", f"{main['open_egp']:+,.0f} ج",
                      f"{main['open']} صفقة لسه شغالة (لو بعتها النهارده)"))
    for x in sc[1:]:
        if x["n"]:
            items.append((f"لو {x['name']}", f"{x['egp']:+,.0f} ج",
                           f"{x['done']} خلصت" + (f" · كسبانة {x['win']:.0%}" if x["win"] is not None else "")))
    stats(items[:4])
    if len(items) > 4:
        stats(items[4:])


def paper_backfill(amount: float, trader: bool):
    bf = journal.load_backfill()
    if not bf.get("rows"):
        html('<div class="empty">لسه متحسبش — شغّل <code>python research/paper_backfill.py</code></div>')
        return
    note("a", "📜", f"ده <b>محسوب على الماضي</b> ({ltr(bf['from'])} → {ltr(bf['to'])}، {bf['days']} يوم تداول): "
                    "كل فترة اترتّبت بموديل اتدرّب على اللي قبلها بس — يعني مشافش الأيام دي، زي الحقيقة بالظبط. "
                    "بس الترتيب تقريبي (من غير فلاتر الصفحة)، ومش بيدخل في تعلّم البرنامج — التعلّم بس من السجل الحقيقي.")
    jb = journal.paper_money(journal.evaluate(ss.clean, rows=bf["rows"]), amount, trader)
    sc = journal.scenarios(jb)
    paper_cards(sc)
    # منحنى المكسب التراكمي بالجنيه (بتاريخ البيع) — نفس المحور لكل الطرق
    d = jb[jb["egp"].notna()].copy()
    if len(d):
        fig = go.Figure()
        for (name, m), col in zip((("الخمسة كل يوم", d["rank"] <= 5), ("أعلى 3", d["rank"] <= 3),
                                   ("رقم 1 بس", d["rank"] == 1), ("⭐ بس", d["prob"] >= engine.STRONG_PROB)), SERIES):
            cv = d[m].groupby("date")["egp"].sum().cumsum()
            fig.add_trace(go.Scatter(x=pd.to_datetime(cv.index), y=cv.values, name=name, line=dict(color=col, width=2),
                                     hovertemplate="%{x|%d/%m}: %{y:+,.0f} ج<extra>" + name + "</extra>"))
        fig.add_hline(y=0, line=dict(color=GRAY, width=1))
        style_fig(fig, 340)
        fig.update_layout(hovermode="x unified", margin=dict(t=56), legend=dict(y=1.14, yanchor="bottom"))
        fig.update_yaxes(ticksuffix=" ج")
        sec("💹 المكسب المتجمّع (بيوم الشرا)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        worst = d.groupby("date")["egp"].sum().min()
        html(f'<div class="small">أوحش يوم (الخمسة مع بعض): {worst:+,.0f} ج — طبيعي يبقى فيه أيام وأسابيع خسرانة '
             'حتى لو المحصلة كسبانة. المهم متغيّرش الخطة في نص الطريق.<br>'
             '«كسبانة %» قليلة لأن صفقات 🔒 التأمين (خرجت على سعر الشرا) بتطلع خسارة صغيرة بعد رسوم ثاندر — '
             'المكسب بييجي من صفقات 🎯 الهدف (+10%) اللي بتغطّي كذا وقف.</div>')
    with st.expander("الصفقات صفقة صفقة"):
        paper_table(jb, amount)


def paper_table(jr: pd.DataFrame, amount: float):
    t = jr.sort_values(["date", "rank"], ascending=[False, True]).copy()
    money = t["egp"].where(t["egp"].notna(), t["egp_open"])
    ret = t["net_real"].where(t["net_real"].notna(), t["egp_open"] / amount * 100)
    view = pd.DataFrame({
        "اليوم": t["date"], "#": t["rank"], "السهم": t["symbol"],
        "اشترى بـ": t["entry"].fillna(t["price_2pm"]),
        "النتيجة": t["status"],
        "باع بـ": t["exit_price"],
        "جلسات": t["held"],
        "% بعد الرسوم": ret,
        "المكسب ج": money,
    })
    view["النتيجة"] = [f"{st_} (لو بعت النهارده)" if st_ == "⏳ لسه" and pd.notna(m) else st_
                       for st_, m in zip(view["النتيجة"], view["المكسب ج"])]
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "اشترى بـ": st.column_config.NumberColumn(format="%.2f"),
        "باع بـ": st.column_config.NumberColumn(format="%.2f"),
        "% بعد الرسوم": st.column_config.NumberColumn(format="%+.2f%%"),
        "المكسب ج": st.column_config.NumberColumn(format="%+.0f"),
    })


def paper_insights_learning(jr: pd.DataFrame):
    # إيه النوع اللي بينجح؟
    done = jr[jr["egp"].notna()]
    if len(done) >= 10:
        parts = []
        for label, m in (("⭐ قوية", done["prob"] >= engine.STRONG_PROB), ("عادية", done["prob"] < engine.STRONG_PROB)):
            x = done[m]
            if len(x):
                parts.append(f"{label}: {len(x)} صفقة · كسبانة {(x['egp'] > 0).mean():.0%} · متوسط {pct(x['net_real'].mean())}")
        if "risk" in done and done["risk"].notna().any():
            for rk, x in done.groupby("risk"):
                parts.append(f"مخاطرة {rk}: {len(x)} صفقة · متوسط {pct(x['net_real'].mean())}")
        html('<div class="box"><h4>🔍 أنهي نوع ترشيحات بينجح فعلًا؟</h4>'
             + "".join(f'<div class="row"><span class="x">{p}</span></div>' for p in parts) + "</div>")

    # التعلّم
    L = engine.live_learning(jr)
    if L["active"]:
        txt = (f"البرنامج قارن توقعاته بـ <b>{L['n']}</b> صفقة خلصت: كان متوقع إن {L['pred_prob']:.0%} توصل الهدف، "
               f"والحقيقي {L['real_hit']:.0%}. عشان كده بيضرب الاحتمالية في <b>{L['prob_factor']:.2f}</b>"
               + (f" وبيعدّل الربح المتوقع بـ <b>{L['exp_shift']:+.2f}%</b>" if L["exp_shift"] else "")
               + " — والـ ⭐ بتتحسب بعد التصحيح.")
        cls = "g"
    else:
        cmp_ = (f" لحد دلوقتي: كان متوقع {L['pred_prob']:.0%} توصل الهدف والحقيقي {L['real_hit']:.0%}."
                if L["real_hit"] is not None else "")
        txt = (f"المحفظة دي بتعلّم البرنامج: بيقارن اللي قاله باللي حصل، ولو طلع بيبالغ بيقلّل ثقته (ولو بيقلّل بيزوّدها). "
               f"بس مش هيعدّل أي حاجة غير بعد <b>{L['min']}</b> صفقة خلصانة — عندنا <b>{L['n']}</b>. "
               f"أقل من كده التعديل هيبقى على الحظ مش على الحقيقة.{cmp_}")
        cls = "b"
    html(f'<div class="box"><h4>🧠 البرنامج بيتعلّم من النتايج دي</h4><div class="note {cls}">{txt}</div>'
         f'<div class="bar"><i style="width:{min(L["n"] / L["min"], 1) * 100:.0f}%"></i></div>'
         '<div class="small" style="margin-top:6px">وده غير التدريب الشهري: كل شهر الموديل بيتدرّب من الأول على كل بيانات السوق '
         'الجديدة — يعني بيتعلّم من الشهر اللي فات حتى لو إحنا متاجرناش.</div></div>')


def page_results():
    html('<div class="hello">📊 النظام شغال كويس؟</div><p class="lead">نتايج حقيقية من ترشيحات البرنامج، ومعاها اختبار الموديل على 3 سنين.</p>')
    part = st.segmented_control("القسم", ["📒 الترشيحات الحقيقية", "🧪 اختبار الموديل"], default="📒 الترشيحات الحقيقية",
                                key="res_part", label_visibility="collapsed")
    rep = swing_rep
    if (part or "📒").startswith("📒"):
        note("b", "ℹ️", "كل يوم بعد الساعة 2:00 البرنامج <b>بيسجّل أعلى 5 أسهم لوحده</b>، وبعد ما المدة تخلص بيحسب حصل إيه فعلًا. "
                        "ده أصدق اختبار، لأن الترشيح بيتسجّل قبل ما النتيجة تبان.")
        h = paper_health()
        first = pd.Timestamp(h["first"]) if h["first"] else None
        weeks = (now.tz_localize(None) - first).days / 7 if first is not None else 0
        cls = {"ok": "g", "warn": "a", "bad": "r"}.get(h["level"], "b")
        cmp_txt = (f"الحقيقي: كسبان <b>{h['win']:.0%}</b> · متوسط <b>{pct(h['net'])}</b> &nbsp;|&nbsp; "
                   f"الاختبار: كسبان {h['exp_win']:.0%} · متوسط {pct(h['exp_net'])}") if h["win"] is not None else ""
        html(f"""<div class="box"><h4>🧪 فترة التجربة على الورق</h4>
<div class="row"><span class="k">بدأت</span><span class="x">{ltr(h['first'] or '—')} ({weeks:.0f} أسبوع)</span></div>
<div class="row"><span class="k">صفقات خلصت (أعلى 3)</span><span class="x">{h.get('n3', 0)} من 30 مطلوبين</span></div>
<div class="bar"><i style="width:{min(h.get('n3', 0) / 30, 1) * 100:.0f}%"></i></div>
<div class="note {cls}" style="margin-top:10px">{h['verdict']}</div>
<div class="small">{cmp_txt}</div>
<div class="small" style="margin-top:6px">القاعدة: متحطش مبالغ كبيرة غير لما يبقى فيه 30 صفقة خلصانة على الأقل والأداء الحقيقي قريب من الاختبار
(4–8 أسابيع تقريبًا). البرنامج بيسجّل لوحده — مش محتاج تعمل حاجة.</div></div>""")
        sl = engine.slippage()
        if sl["n"]:
            v = sl["avg"]
            rows = "".join(f'<div class="row"><span class="k">{x["symbol"]} · {ltr(x["date"])}</span>'
                           f'<span class="x {"dn" if x["slip"] > 0.15 else "up" if x["slip"] < -0.15 else ""}">'
                           f'{x["pick"]:.2f} ← {x["paid"]:.2f} ({x["slip"]:+.2f}%)</span></div>' for x in sl["rows"][-6:])
            html(f"""<div class="box"><h4>🎯 سعر التنفيذ: اشتريت بكام مقارنة بسعر الترشيح؟</h4>{rows}
<div class="note {'r' if v >= 0.5 else 'g'}" style="margin-top:10px">في المتوسط ({sl['n']} صفقة) اشتريت
{'أغلى' if v > 0 else 'أرخص'} بـ <b>{abs(v):.2f}%</b>{' — ده بياكل من المكسب: استخدم أمر محدد السعر وماتطاردش السهم لو طلع' if v >= 0.5 else ''}</div>
<div class="small">الاختبار بيفترض إنك بتشتري بسعر الساعة 2:00 بالظبط. الفرق ده بيتطرح من مكسبك الحقيقي.</div></div>""")
        paper_portfolio()
        return

    p1, pr = rep["portfolio"]["top1"], rep["portfolio_random"]
    stats([
        ("محفظة الموديل سنويًا", pct(p1["cagr"], 0), "أقصى هبوط " + ltr(f"{p1['max_dd']:.0f}%")),
        ("لو اخترت عشوائي", pct(pr["cagr"], 0), "أقصى هبوط " + ltr(f"{pr['max_dd']:.0f}%")),
        ("دقة الترتيب (AUC)", f"{rep['auc']:.3f}", "0.5 = عشوائي · 0.55+ = ميزة حقيقية"),
        ("وصل الهدف لو عشوائي", f"{rep['base_rate']:.0%}", "النسبة الطبيعية في السوق"),
    ])
    html(f'<div class="small">اتدرب {ltr(rep["trained_at"])} على {rep["n_samples"]:,} يوم-سهم من {rep["n_symbols"]} سهم — '
         f'واتختبر من {ltr(rep["test_from"])} لحد {ltr(rep["test_to"])} على فترات ماشافهاش.</div>')
    l, r_ = st.columns(2, gap="medium")
    with l:
        sec("💹 نمو المحفظة في الاختبار")
        fig = go.Figure()
        for key, name, col in (("top1", "الأول كل يوم", SERIES[2]), ("top3", "أول 3 كل يوم", SERIES[0])):
            cv = pd.DataFrame(rep["portfolio"][key]["curve"])
            fig.add_trace(go.Scatter(x=cv["date"], y=(cv["equity"] - 1) * 100, name=name, line=dict(color=col, width=2)))
        cv = pd.DataFrame(pr["curve"])
        fig.add_trace(go.Scatter(x=cv["date"], y=(cv["equity"] - 1) * 100, name="عشوائي", line=dict(color=GRAY, width=2, dash="dot")))
        style_fig(fig, 360)
        fig.update_layout(hovermode="x unified")
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with r_:
        sec("🏅 ترتيب السهم ← متوسط المكسب")
        rt = pd.DataFrame(rep["rank_tiers"])
        fig = go.Figure(go.Bar(x=rt["tier"], y=rt["avg_net_ret"], marker_color=[GREEN if v > 0 else RED for v in rt["avg_net_ret"]],
                               text=[f"{v:+.2f}%" for v in rt["avg_net_ret"]], textposition="outside", cliponaxis=False,
                               customdata=np.c_[rt["win_rate"] * 100, rt["n"]],
                               hovertemplate="الترتيب %{x}<br>صافي %{y:+.2f}%<br>كسب %{customdata[0]:.0f}%<br>n=%{customdata[1]:,}<extra></extra>"))
        style_fig(fig, 360)
        fig.update_layout(showlegend=False, bargap=.4)
        fig.update_xaxes(type="category", title="ترتيب السهم في اليوم")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    sec("📅 كل سنة لوحدها")
    stats([(str(y), pct(v, 1), "") for y, v in p1["yearly"].items()])
    note("a", "⚠️", "<b>حدود لازم تعرفها:</b> الأسهم اللي اتشطبت مش موجودة في البيانات، والاختبار بيفترض الشراء بالسعر بالظبط، "
                    "والعائد بالجنيه في فترة تضخم، والأداء السابق مش ضمان. لو نتايجك الحقيقية بعد 30–40 صفقة أقل بوضوح من الاختبار، وقّف.")
    with st.expander("🧱 ثبات الموديل عبر الفترات"):
        st.dataframe(pd.DataFrame(rep["folds"]).rename(columns={"fold": "الفترة", "from": "من", "to": "لحد", "auc": "AUC", "base": "العشوائي"}),
                     hide_index=True, width="stretch")
    with st.expander("🐞 مشاكل اكتشفناها واتصلحت"):
        st.markdown("""
1. **Bid-Ask Bounce** — الدخول بقى على الشمعة اللي بعد الإشارة مش على إغلاقها.
2. **افتتاح TradingView اليومي مزيّف** للأسهم المصرية — الشمعة اليومية بقت بتتبني من شموع الساعة.
3. **أسهم كانت ميتة زمان** — السهم لازم يكون سايل (5 مليون/يوم أو أكتر) *وقتها*.
4. **الفجوة تحت الوقف** — الخسارة بتتحسب بسعر الفتح.
5. **الأسهم المجانية/التجزئة** — أي صفقة فيها فجوة أكبر من 20% بتتشال.
6. **الشمعة اللي لسه ماقفلتش** — بقت بتتحسب صح وقت الجلسة.
7. **معلومة مش متاحة وقت القرار** — الموديل بيشتغل على البيانات **لحد 2:00 بس**.
8. **اختبار التسريب** — على نتايج متلخبطة عشوائيًا الربح بقى ≈ صفر، يعني الميزة حقيقية. ✅
""")
    if intra_rep:
        with st.expander("⚡ الموديل اللحظي (تجريبي)"):
            st.markdown(f"AUC **{intra_rep['auc']:.3f}** — بيرتّب كويس، بس بعد تكلفة 0.4% النتيجة حوالي التعادل، "
                        "علشان كده مش بنستخدمه كإشارة شراء.")
            st.dataframe(pd.DataFrame(intra_rep["buckets"]), hide_index=True, width="stretch")


# ═══════════════════════ 6) الإعدادات ═══════════════════════
TASK_NAME = "EGX-Radar-Worker"


@st.cache_data(ttl=3600, show_spinner=False)
def bot_username(token: str) -> str:
    r = notify.call(token, "getMe") if token else {}
    return (r.get("result") or {}).get("username") or "MyEGXRadar_77_bot"


def telegram_box():
    s = engine.settings()
    with st.container(border=True):
        st.markdown("**📲 تنبيهات تليجرام (ليك ولصاحبك)**")
        uname = bot_username(s["tg_token"])
        link = f"https://t.me/{uname}"
        with st.expander("📲 إزاي تدخل على البوت؟", expanded=True):
            st.markdown(f"1. من الموبايل افتح الرابط ده: **[{'@' + uname}]({link})** — أو دوّر في تليجرام على **@{uname}**.\n"
                        "2. دوس **Start**.\n"
                        "3. لو إنت جديد هيقولك «البوت ده خاص» — عادي. صاحب البرنامج هيلاقي اسمك هنا تحت ويدوس «ضيفه».\n"
                        "4. خلاص! ابعت **فرص** أو اسم أي سهم، أو دوس ☰ تحت تشوف كل الأوامر.")
            st.caption("البوت بيرد على المتسجلين بس (إنت وصاحبك) — محدش تاني يقدر يشوف صفقاتكم.")
        token = st.text_input("توكن البوت", value=s["tg_token"], type="password")
        chats = st.text_input("الـ chat IDs (افصل بينهم بفاصلة)", value=s["tg_chats"])
        c1, c2 = st.columns(2)
        if c1.button("🔍 هات الـ chat IDs", width="stretch", disabled=not token):
            try:
                found = notify.discover_chats(token)
                if found:
                    chats = ",".join(sorted({*[c for c in chats.split(",") if c.strip()], *[c for c, _ in found]}))
                    st.success("لقيت: " + "، ".join(f"{n or '؟'} ({c})" for c, n in found))
                else:
                    st.warning("محدش بعت رسالة للبوت لسه — ابعتوا له أي رسالة وجرّب تاني.")
            except Exception as e:
                st.error(f"التوكن غلط أو مفيش نت ({e.__class__.__name__}).")
        if (token, chats) != (s["tg_token"], s["tg_chats"]):
            s = engine.save_settings(tg_token=token.strip(), tg_chats=chats.strip())
        if c2.button("✉️ ابعت رسالة تجربة", width="stretch", disabled=not notify.configured(s)):
            n = notify.send(s, "✅ رادار الأسهم: التنبيهات شغالة. هتوصلك الفرص الساعة 2:00 + الهدف/الوقف + الأخبار المهمة.")
            (st.success if n else st.error)(f"وصلت لـ {n} شخص" if n else "موصلتش — راجع التوكن والـ chat IDs")
        t1, t2 = st.columns(2)
        flags = {"alert_picks": t1.toggle("🎯 فرص الساعة 2:00", s["alert_picks"]),
                 "alert_trades": t2.toggle("💼 الهدف/الوقف لصفقاتي", s["alert_trades"]),
                 "alert_news": t1.toggle("📰 أخبار مهمة", s["alert_news"]),
                 "alert_health": t2.toggle("🩺 الأسعار واقفة / الموديل بيضعف", s["alert_health"])}
        if any(flags[k] != s[k] for k in flags):
            engine.save_settings(**flags)
        if notify.configured(s):
            alive = notify.bot_alive()
            html(f'<div class="small">💬 البوت التفاعلي (تكلّمه من الموبايل): '
                 f'<b>{"شغال ✅" if alive else "واقف — العامل هيشغّله في أول لفة"}</b></div>')
            known = set(notify._chats(s))
            for c, n in [(c, n) for c, n in notify.pending() if c not in known]:
                w1, w2 = st.columns([3, 1])
                w1.warning(f"🙋 **{n or 'حد'}** ({c}) دوس Start في البوت ومستني تضيفه")
                if w2.button("ضيفه", key=f"addchat_{c}", width="stretch"):
                    engine.save_settings(tg_chats=",".join([*known, c]))
                    notify.send_to(s["tg_token"], c, "✅ اتضفت! ابعت <b>فرص</b> أو اسم أي سهم، أو <b>مساعدة</b> تشوف الأوامر.")
                    st.rerun()
        st.caption("التنبيهات والبوت بيشغّلهم «العامل اللي في الخلفية» (تحت) — لازم يكون شغال.")


def _task_installed() -> bool:
    import subprocess
    r = subprocess.run(["schtasks", "/Query", "/TN", TASK_NAME], capture_output=True)
    return r.returncode == 0


def worker_box():
    import subprocess
    import sys
    from pathlib import Path
    with st.container(border=True):
        st.markdown("**🤖 العامل اللي في الخلفية**")
        st.caption("بيشتغل كل ربع ساعة لوحده من «جدولة المهام» في ويندوز — حتى لو الصفحة مقفولة: يحدّث الأسعار والأخبار، "
                   "يسجّل الترشيحات، يبعت التنبيهات، ويدرّب الموديل كل شهر. الكمبيوتر لازم يكون شغال (مش نايم).")
        installed = _task_installed()
        logf = config.DATA_DIR / "worker.log"
        last = ""
        if logf.exists():
            lines = logf.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            last = lines[-1] if lines else ""
        html(f'<div class="small">الحالة: <b>{"🟢 شغال" if installed else "⚪ مش متفعّل"}</b>'
             f'{"<br>آخر حاجة عملها: " + escape(last) if last else ""}</div>')
        c1, c2 = st.columns(2)
        pyw = Path(sys.executable).with_name("pythonw.exe")
        pyw = pyw if pyw.exists() else Path(sys.executable)
        if not installed and c1.button("▶️ فعّله", width="stretch", type="primary"):
            cmd = f'"{pyw}" "{config.ROOT / "worker.py"}"'
            r = subprocess.run(["schtasks", "/Create", "/F", "/SC", "MINUTE", "/MO", "15", "/TN", TASK_NAME, "/TR", cmd],
                               capture_output=True, text=True)
            (st.success if r.returncode == 0 else st.error)("اتفعّل ✅" if r.returncode == 0 else f"مقدرش: {r.stderr or r.stdout}")
            st.rerun()
        if installed and c1.button("⏹️ وقّفه", width="stretch"):
            subprocess.run(["schtasks", "/Delete", "/F", "/TN", TASK_NAME], capture_output=True)
            st.rerun()
        if c2.button("⚡ شغّله دلوقتي مرة", width="stretch"):
            with st.spinner("شغال (دقيقة تقريبًا)..."):
                subprocess.run([sys.executable, str(config.ROOT / "worker.py")], cwd=config.ROOT, capture_output=True)
            st.rerun()


def page_settings():
    html('<div class="hello">⚙️ الإعدادات</div>')
    a, b = st.columns(2, gap="medium")
    with a:
        with st.container(border=True):
            st.markdown("**💰 فلوسك**")
            ss.cap = st.number_input("رأس المال اللي هتستثمره (جنيه)", 500, 100_000_000, int(ss.cap), 500)
            cur_s = engine.settings()
            small = st.toggle("🐣 وضع المبلغ الصغير (سهم واحد بالمبلغ كله)", bool(cur_s["small_mode"]),
                              help="للمبالغ الصغيرة (تحت 20 ألف تقريبًا): التقسيم على 3 أسهم بيضاعف الرسوم الثابتة. "
                                   "في المحاكاة على 2024–2026 بـ 5,000 ج، سهم واحد كان أحسن من 2 أو 3.")
            style = cur_s["style"]
            if small:
                style = st.radio("الأسلوب", list(engine.STYLES), index=list(engine.STYLES).index(cur_s["style"]),
                                 format_func=engine.STYLES.get)
                html('<div class="small">في المحاكاة (2024–2026، 5,000 ج، بعد رسوم ثاندر الحقيقية):<br>'
                     '⚡ <b>نشيط</b>: ≈ 220 صفقة · كسبان ~48% · أسوأ هبوط للمحفظة <b>−29%</b><br>'
                     '🛡️ <b>حذر</b>: ≈ 60 صفقة بس (حوالي 2 في الشهر) · كسبان ~53% · أسوأ هبوط <b>−11%</b><br>'
                     'الأرقام دي على الماضي — الحقيقي غالبًا أقل بكتير. ابدأ بمبلغ تقدر تستغنى عنه.</div>')
            if (small, style) != (bool(cur_s["small_mode"]), cur_s["style"]):
                engine.save_settings(small_mode=bool(small), style=style)
                st.rerun()
            ss.maxpos = st.number_input("عدد الأسهم اللي هتقسم عليها", 1, 10, int(ss.maxpos), 1,
                                        help="المقترح 3: أول 3 فرص كل يوم بمبالغ متساوية — كل سهم = رأس المال ÷ العدد ده")
            ss.risk = st.number_input("أقصى خسارة تقبلها في الصفقة الواحدة (% من رأس المال)", 0.25, 5.0,
                                      float(ss.risk), 0.25, format="%.2f",
                                      help="قاعدة إدارة المخاطر: حجم الصفقة = أقصى خسارة ÷ مسافة الوقف. "
                                           f"الوقف على بعد {C['stop_pct']:g}%.")
            st_amt = stake_amount()
            html(f'<div class="small">كل سهم هيتحطله حوالي <b>{st_amt:,.0f} ج</b> — لو الوقف اتضرب تخسر حوالي '
                 f'<b>{st_amt * C["stop_pct"] / 100:,.0f} ج</b> ({st_amt * C["stop_pct"] / ss.cap:.2f}% من رأس المال).'
                 f'{" (نص المبلغ العادي لأن السوق ضعيف النهارده)" if engine.market_regime(ss.get("snap_raw"))["weak"] else ""}</div>')
        with st.container(border=True):
            st.markdown("**🧾 رسوم ثاندر (بتتحسب لوحدها حسب مبلغ صفقتك)**")
            cur_s = engine.settings()
            trader = st.toggle("مشترك في Thndr Trader (245 ج/شهر — العمولة بترجع على أول 50 أمر + أمر وقف تلقائي)",
                               bool(cur_s["thndr_trader"]),
                               help="من غير الاشتراك ثاندر مش بيسمح بأمر وقف (Stop Sell) — البوت هو اللي بيراقب الوقف ويقولك «بيع». "
                                    "مع الاشتراك البوت هيقولك تحط أمر وقف في ثاندر يشتغل لوحده.")
            if trader != bool(cur_s["thndr_trader"]):
                engine.save_settings(thndr_trader=bool(trader))
            rows = "".join(f"<tr><td>{v:,} ج</td><td>{engine.round_trip_cost_pct(v, trader):.2f}%</td>"
                           f"<td>{engine.round_trip_cost_pct(v, trader) * v / 100:,.1f} ج</td></tr>"
                           for v in (1_000, 2_000, 5_000, 10_000, int(stake_amount())))
            html('<table class="tbl"><tr><th>مبلغ الصفقة</th><th>الرسوم (شراء+بيع)</th><th>بالجنيه</th></tr>'
                 f'{rows}</table><div class="small">على كل أمر: عمولة ثاندر 2 ج + 0.1% · البورصة 0.01% · المقاصة 0.01% · '
                 'حماية المستثمر 0.005% · الدمغة 0.05% · الرقابة المالية 0.005% (أقل حاجة 1 ج). '
                 'الصفقات الصغيرة نسبة رسومها أعلى بسبب الجنيهات الثابتة — البرنامج بيطرحها من الربح المتوقع لكل سهم.</div>')
        cur = engine.settings()
        if (cur["cap"], cur["maxpos"], cur["risk"], cur["auto"]) != (ss.cap, ss.maxpos, ss.risk, ss.auto):
            engine.save_settings(cap=int(ss.cap), maxpos=int(ss.maxpos), risk=float(ss.risk), auto=bool(ss.auto))
        with st.container(border=True):
            st.markdown("**🔄 تحديث الأسعار**")
            ss.auto = st.toggle("تحديث تلقائي كل ربع ساعة وقت البورصة", value=bool(ss.auto),
                                help="الأحد–الخميس 9:45–3:00. لازم الصفحة تفضل مفتوحة.")
            if st.button("حدّث الأسعار دلوقتي (حوالي دقيقة ونص)", width="stretch"):
                load_state(refresh=True)
                st.rerun()
            if st.button("📰 هات الأخبار الجديدة دلوقتي (ثواني)", width="stretch",
                         help="الأخبار بتتجاب لوحدها كل 3 دقايق وقت السوق — الزرار ده لو مستعجل."):
                with st.spinner("بيجيب من المصادر الموثوقة..."):
                    k = news.poll_live()
                st.success(f"اتجاب {k} خبر جديد ✅")
    with b:
        with st.container(border=True):
            st.markdown("**📱 أسهم ثاندر**")
            st.caption("البرنامج بيعرض أسهم البورصة المصرية اللي بتتداول بالجنيه بس، لأن ثاندر مش بيدعم الأسهم المقيّدة "
                       "بالدولار. لو لقيت سهم مش ظاهر عندك في ثاندر، شيله من هنا.")
            allsyms = data.universe()
            names = data.english_names()
            hidden = st.multiselect("أسهم مش موجودة عندي في ثاندر", allsyms, default=[s for s in data.thndr_hidden() if s in allsyms],
                                    format_func=lambda s: f"{s} — {names.get(s, s)}", placeholder="مفيش")
            if sorted(hidden) != sorted(data.thndr_hidden()):
                data.set_thndr_hidden(hidden)
                ss.pop("snap", None)
                st.rerun()
            html(f'<div class="small">بيتابع دلوقتي <b>{len(allsyms) - len(hidden)}</b> سهم.</div>')
        telegram_box()
        worker_box()
        with st.expander("🧠 تحديث كامل + إعادة تدريب الموديل"):
            st.caption(f"بينزّل كل البيانات ويدرّب الموديلات من جديد (حوالي نص ساعة). آخر تدريب: {swing_rep.get('trained_at', '—')}. "
                       "لو العامل اللي في الخلفية شغال، هو بيعمل ده لوحده كل شهر (يوم جمعة).")
            # التدريب بيشتغل في عملية منفصلة: لو قفلت الصفحة أو دوست على أي حاجة، ميتقطعش
            tlog = config.DATA_DIR / "train.log"
            running = TRAIN_PROC.get("p") is not None and TRAIN_PROC["p"].poll() is None
            if running:
                st.info("⏳ التدريب شغال في الخلفية — تقدر تستخدم البرنامج عادي. لما يخلص اقفل البرنامج وافتحه تاني.")
            elif st.button("ابدأ", width="stretch"):
                import subprocess
                import sys
                py = sys.executable
                cmd = (f'"{py}" train.py > "{tlog}" 2>&1 && "{py}" train_forecast.py >> "{tlog}" 2>&1')
                TRAIN_PROC["p"] = subprocess.Popen(cmd, cwd=config.ROOT, shell=True,
                                                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                st.rerun()
            if tlog.exists():
                tail = tlog.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-6:]
                st.caption("آخر سطور التدريب:")
                st.code("\n".join(tail) or "…", language=None)
    tguide = config.ROOT / "دليل_ثاندر.md"
    if tguide.exists():
        with st.expander("📱 دليل ثاندر — القواعد اللي النظام شغال بيها"):
            st.markdown(tguide.read_text(encoding="utf-8"))
    guide = config.ROOT / "البحث_المضاربة_اليومية.md"
    if guide.exists():
        with st.expander("📚 الدليل الكامل (إزاي النظام بيشتغل)"):
            st.markdown(guide.read_text(encoding="utf-8"))


{PAGES[0]: page_home, PAGES[1]: page_stock, PAGES[2]: page_compare, PAGES[3]: page_trades,
 PAGES[4]: page_results, PAGES[5]: page_settings}.get(page or PAGES[0], page_home)()
