"""أخبار الشركات من مصادر موثوقة وقانونية → تحليل كل عنوان → مؤشرات للموديل.

المصادر والقواعد القانونية: شوف news_sources.py (RSS / واجهة WordPress العامة + احترام robots.txt
+ حفظ العنوان واللينك بس + طلب واحد في المرة لكل موقع).

قاعدة ذهبية: المؤشر بتاع يوم D بيتحسب من الأخبار اللي اتنشرت **قبل الساعة 2:00 يوم D** بس.

التخزين:
  data/news_raw/<source>.json  → كل العناوين اللي اتجابت من المصدر  {id, ts(UTC), d(توقيت الموقع), t, link}
  data/news/<SYMBOL>.json      → العناوين اللي اتطابقت على الشركة   {t, src, ts, lang, link, trust, n_cos}
"""
from __future__ import annotations

import html as _html
import json
import re
import threading
import time
import urllib.robotparser as _rp
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

from . import config
from .news_sources import ALIASES, SOURCES, TRUSTED_LEGACY

NEWS_DIR = config.DATA_DIR / "news"
RAW_DIR = config.DATA_DIR / "news_raw"
NEWS_DIR.mkdir(exist_ok=True)
RAW_DIR.mkdir(exist_ok=True)
NAMES_PATH = config.DATA_DIR / "names_ar.json"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EGX-Radar/2.0 (personal research; RSS reader)"
HDR = {"User-Agent": UA}
PAUSE = 1.5            # ثواني بين كل طلبين لنفس الموقع
_lock = threading.RLock()
SRC = {s["key"]: s for s in SOURCES}

# ───────────── أسماء الشركات بالعربي (نفس الأسامي القصيرة اللي في ثاندر) ─────────────


def arabic_names(refresh: bool = False) -> dict[str, str]:
    if NAMES_PATH.exists() and not refresh:
        return json.loads(NAMES_PATH.read_text(encoding="utf-8"))
    body = {"columns": ["name", "description"], "range": [0, 600],
            "filter": [{"left": "type", "operation": "equal", "right": "stock"}], "options": {"lang": "ar"}}
    r = requests.post("https://scanner.tradingview.com/egypt/scan", json=body, timeout=20)
    r.raise_for_status()
    out = {}
    for item in r.json()["data"]:
        sym, desc = item["d"]
        if desc and re.search(r"[؀-ۿ]", desc):
            out[sym] = desc.strip()
    out.update({k: v for k, v in config.NAMES.items() if k not in out})
    NAMES_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ───────────── robots.txt — لو الموقع بيمنع أو مش واضح: مبنقراش ─────────────
_ROBOTS: dict[str, _rp.RobotFileParser | None] = {}


def allowed(url: str) -> bool:
    u = urlparse(url)
    host = f"{u.scheme}://{u.netloc}"
    if host not in _ROBOTS:
        rp = None
        try:
            r = requests.get(host + "/robots.txt", headers=HDR, timeout=20)
            if r.status_code in (401, 403) or r.status_code >= 500:
                rp = None                         # ممنوع أو مش واضح → منقراش
            else:
                rp = _rp.RobotFileParser()
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])   # 404 = مفيش قيود
        except requests.RequestException:
            rp = None
        _ROBOTS[host] = rp
    rp = _ROBOTS[host]
    return bool(rp and rp.can_fetch(UA, url))


def _get(url: str, params: dict | None = None, tries: int = 4) -> requests.Response | None:
    if not allowed(url):
        return None
    for a in range(tries):
        try:
            r = requests.get(url, params=params, headers=HDR, timeout=40)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 503):
                time.sleep(60 * (a + 1))
                continue
            return None
        except requests.RequestException:
            time.sleep(5 * (a + 1))
    return None


# ───────────── الجلب ─────────────
def _clean_title(s: str) -> str:
    s = re.sub(r"<!\[CDATA\[|\]\]>|<[^>]+>", "", s or "")
    return re.sub(r"\s+", " ", _html.unescape(s)).strip()


def _wp_page(src: dict, before: str | None = None, after: str | None = None, per_page: int = 100) -> list[dict] | None:
    p = {"per_page": per_page, "orderby": "date", "order": "desc", "_fields": "id,date,date_gmt,title,link"}
    if before:
        p["before"] = before
    if after:
        p["after"] = after
    if src.get("cats"):
        p["categories"] = ",".join(map(str, src["cats"]))
    r = _get(src["base"] + "/wp-json/wp/v2/posts", p)
    if r is None:
        return None
    try:
        js = r.json()
    except ValueError:
        return None
    out = []
    for x in js if isinstance(js, list) else []:
        t = _clean_title(x.get("title", {}).get("rendered", ""))
        if not t:
            continue
        out.append({"id": f"{src['key']}:{x['id']}", "ts": pd.Timestamp(x["date_gmt"], tz="UTC").isoformat(),
                    "d": x["date"], "t": t, "link": x.get("link", "")})
    return out


_AR_MONTHS = {"يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "إبريل": 4, "مايو": 5, "يونيو": 6,
              "يوليو": 7, "أغسطس": 8, "اغسطس": 8, "سبتمبر": 9, "أكتوبر": 10, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12}


def _parse_date(s: str) -> pd.Timestamp:
    s = (s or "").strip().translate(_DIGITS)
    try:
        return pd.Timestamp(parsedate_to_datetime(s)).tz_convert("UTC")
    except (TypeError, ValueError, IndexError):
        pass
    m = re.search(r"(\d{1,2})\s+(\S+)\s+(\d{4})\s+(\d{1,2}):(\d{2})\s*([صم])?", s)   # «الجمعة، 11 ديسمبر 2026 06:25 م»
    if m and m.group(2) in _AR_MONTHS:
        h = int(m.group(4)) % 12 + (12 if m.group(6) == "م" else 0)
        ts = pd.Timestamp(int(m.group(3)), _AR_MONTHS[m.group(2)], int(m.group(1)), h, int(m.group(5)))
        return ts.tz_localize(config.TZ).tz_convert("UTC")
    try:   # «12/11/2026 6:12:21 PM» (شهر/يوم)
        return pd.Timestamp(pd.to_datetime(s, dayfirst=False)).tz_localize(config.TZ).tz_convert("UTC")
    except (ValueError, TypeError):
        return pd.Timestamp.now(tz="UTC")


def _rss_items(src: dict) -> list[dict] | None:
    r = _get(src["url"])
    if r is None:
        return None
    r.encoding = r.encoding or "utf-8"
    out = []
    for block in re.findall(r"<item[\s>](.*?)</item>", r.text, re.S):
        t = re.search(r"<title>(.*?)</title>", block, re.S)
        lk = re.search(r"<link>(.*?)</link>", block, re.S)
        d = re.search(r"<pubDate>(.*?)</pubDate>", block, re.S)
        if not t:
            continue
        title = _clean_title(t.group(1))
        link = _clean_title(lk.group(1)) if lk else ""
        ts = _parse_date(d.group(1) if d else "")
        out.append({"id": f"{src['key']}:{link or title[:80]}", "ts": ts.isoformat(),
                    "d": ts.tz_convert(config.TZ).strftime("%Y-%m-%dT%H:%M:%S"), "t": title, "link": link})
    return out


def _atomic(path, text: str):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _raw_path(key: str):
    return RAW_DIR / f"{key}.json"


def load_raw(key: str) -> list[dict]:
    p = _raw_path(key)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _save_raw(key: str, items: list[dict]) -> list[dict]:
    """يدمج ويحفظ — بيرجّع الأخبار الجديدة بس."""
    with _lock:
        old = load_raw(key)
        seen = {x["id"] for x in old}
        new = [x for x in items if x["id"] not in seen and not seen.add(x["id"])]
        if new:
            allx = sorted(old + new, key=lambda x: x["ts"])
            _atomic(_raw_path(key), json.dumps(allx, ensure_ascii=False))
        return new


def backfill_source(key: str, since: str = "2022-01-01", log=print) -> int:
    """أرشيف موقع WordPress من الأحدث للأقدم لحد since — بيكمل من مكان ما وقف لو اتقطع."""
    src = SRC[key]
    if src["kind"] != "wp":
        return 0
    if not allowed(src["base"] + "/wp-json/wp/v2/posts"):
        log(f"{src['name']}: robots.txt مش سامح (أو مش واضح) — اتخطّى")
        return 0
    have = load_raw(key)
    before = min((x["d"] for x in have), default=None)
    total = len(have)
    while True:
        page = _wp_page(src, before=before)
        time.sleep(PAUSE)
        if not page:
            break
        _save_raw(key, page)
        total += len(page)
        before = page[-1]["d"]
        if total % 1000 < len(page):
            log(f"{src['name']}: {total:,} عنوان — وصل لـ {before[:10]}")
        if before < since:
            break
    log(f"{src['name']}: خلص — {len(load_raw(key)):,} عنوان")
    return total


def backfill_all(since: str = "2022-01-01", log=print):
    keys = [s["key"] for s in SOURCES if s["kind"] == "wp"]
    with ThreadPoolExecutor(len(keys)) as ex:      # موقع لكل خيط — كل موقع بياخد طلب واحد في المرة
        list(ex.map(lambda k: backfill_source(k, since, log), keys))
    return reindex()


def poll_live(log=None) -> int:
    """الجديد من كل المصادر (أسرع طريقة نعرف بيها الخبر) → يطابقه على الشركات على طول. بيرجّع عدد الأخبار الجديدة."""
    new_all = []

    def one(src):
        if src["kind"] == "wp":
            got = _wp_page(src, per_page=50)
        else:
            got = _rss_items(src)
        if not got:
            return []
        new = _save_raw(src["key"], got)
        return [{**x, "_src": src["key"]} for x in new]

    with ThreadPoolExecutor(len(SOURCES)) as ex:
        for part in ex.map(one, SOURCES):
            new_all += part
    if new_all:
        _append(_match(new_all))
    if log:
        log(f"أخبار جديدة: {len(new_all)}")
    _mark_polled()
    return len(new_all)


POLL_PATH = config.DATA_DIR / "news_polled.txt"


def _mark_polled():
    tmp = POLL_PATH.with_suffix(".tmp")
    tmp.write_text(pd.Timestamp.now(tz=config.TZ).isoformat(), encoding="utf-8")
    tmp.replace(POLL_PATH)      # كتابة ذرّية — الصفحة متقراش ملف نصه مكتوب


def last_polled() -> pd.Timestamp | None:
    try:
        t = pd.Timestamp(POLL_PATH.read_text(encoding="utf-8").strip())
        return None if pd.isna(t) else t
    except (OSError, ValueError):
        return None


# للتوافق مع الأزرار/السكريبتات القديمة
def update_many(symbols=None, workers: int = 1, full: bool = False, start: str = "2022-01-01", progress=None):
    if full:
        backfill_all(start)
    else:
        poll_live()
    if progress:
        progress(1.0, "", 0)


# ───────────── المطابقة على الشركات ─────────────
_AR_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "“": '"', "”": '"'})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")


def _norm(s: str) -> str:
    return re.sub(r"[ً-ْـ]", "", str(s)).translate(_AR_NORM).translate(_DIGITS).lower()


_EN_JUNK = r"\b(s\.?a\.?e\.?|sae|co\.?|company|corp\.?|corporation|group|holding|holdings|for|and|the|plc|ltd|inc|egypt|egyptian|&)\b"


def _short_en(desc: str) -> str:
    s = re.sub(r"\(.*?\)|-.*$", " ", desc or "")
    s = re.sub(_EN_JUNK, " ", s, flags=re.I)
    words = [w for w in re.sub(r"[^\w\s]", " ", s).split() if len(w) > 1]
    return " ".join(words[:3])


def aliases(sym: str) -> list[str]:
    if sym in ALIASES:
        return ALIASES[sym]
    out = []
    ar = arabic_names().get(sym, "")
    if len(ar.split()) >= 2:
        out.append(ar)
    try:
        from . import data
        en = _short_en(data.english_names().get(sym, ""))
        if len(en.split()) >= 2:
            out.append(en)
    except Exception:
        pass
    return out


_MATCHER: tuple[re.Pattern, dict] | None = None


def _matcher(symbols: list[str] | None = None):
    global _MATCHER
    if _MATCHER is not None and symbols is None:
        return _MATCHER
    if symbols is None:
        from . import data
        symbols = sorted(set(data.universe()) | set(ALIASES))
    lookup: dict[str, set] = {}
    for sym in symbols:
        for a in aliases(sym):
            n = _norm(a).strip()
            variants = {n}
            if n.startswith("«") and n.endswith("»"):
                variants.add('"' + n[1:-1] + '"')
            if n.startswith("ال"):
                variants.add("لل" + n[2:])          # «للمصرية للاتصالات»
            for v in variants:
                if len(v) >= 3:
                    lookup.setdefault(v, set()).add(sym)
    alts = sorted(lookup, key=len, reverse=True)
    rx = re.compile(r"(?<![\w])(?:[وفبك]|ل(?!ل))?(" + "|".join(map(re.escape, alts)) + r")(?![\w])")
    _MATCHER = (rx, lookup)
    return _MATCHER


def companies_in(title: str) -> set[str]:
    rx, lookup = _matcher()
    return {s for m in rx.finditer(_norm(title)) for s in lookup.get(m.group(1), ())}


# عناوين خدمية (أسعار العملات/الذهب/الشهادات في البنوك) — مش أخبار عن السهم نفسه
NOISE = re.compile(_norm(r"سعر (?:الدولار|الريال|الدرهم|اليورو|الدينار|الجنيه الاسترليني|الذهب|الصرف)|اسعار (?:العملات|الذهب)|"
                         r"مقابل الجنيه|دولاراتك|بأعلي سعر|كم تحصل|شهادات|شهادة ادخار|سعر الفائده|العائد علي الشهادات|"
                         r"قرض شخصي|بطاقات الائتمان|حساب توفير|exchange rate|gold price"))


def _match(items: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for x in items:
        if NOISE.search(_norm(x["t"])):
            continue
        cos = companies_in(x["t"])
        if not cos:
            continue
        src = SRC.get(x.get("_src"), {})
        rec = {"t": x["t"], "src": src.get("name", x.get("src", "")), "ts": x["ts"], "lang": src.get("lang", x.get("lang", "ar")),
               "link": x.get("link", ""), "trust": float(x.get("trust", src.get("trust", 0.6))), "n_cos": len(cos)}
        for s in cos:
            out.setdefault(s, []).append(rec)
    return out


def _path(sym: str):
    return NEWS_DIR / f"{sym}.json"


def load(sym: str) -> list[dict]:
    p = _path(sym)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _write(sym: str, items: list[dict]):
    seen, out = set(), []
    for it in sorted(items, key=lambda x: x["ts"]):
        key = re.sub(r"\W+", "", _norm(it["t"]))[:70]
        if key in seen:              # نفس الخبر من أكتر من مصدر → مرة واحدة (بنحتفظ بالأقدم = الأسرع)
            continue
        seen.add(key)
        out.append(it)
    _atomic(_path(sym), json.dumps(out, ensure_ascii=False))


def _append(matched: dict[str, list[dict]]):
    with _lock:
        for sym, items in matched.items():
            _write(sym, load(sym) + items)


def _legacy_items() -> list[dict]:
    """أخبار جوجل القديمة — بنحتفظ باللي من مصدر معروف وموثوق بس."""
    p = RAW_DIR / "legacy.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    out = []
    for f in NEWS_DIR.glob("*.json"):
        for it in json.loads(f.read_text(encoding="utf-8")):
            if "trust" in it:
                continue
            tr = TRUSTED_LEGACY.get(it.get("src", ""))
            if tr:
                out.append({"id": f"legacy:{it['ts']}:{it['t'][:60]}", "ts": it["ts"], "t": it["t"], "link": "",
                            "src": it["src"], "trust": tr, "lang": it.get("lang", "ar")})
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def reindex(log=print) -> dict[str, int]:
    """يعيد مطابقة كل العناوين المحفوظة على كل الشركات (بعد تعديل الأسامي أو تحميل أرشيف)."""
    global _MATCHER
    _MATCHER = None
    items = _legacy_items()
    for s in SOURCES:
        items += [{**x, "_src": s["key"]} for x in load_raw(s["key"])]
    matched = _match(items)
    with _lock:
        for f in NEWS_DIR.glob("*.json"):
            f.unlink()
        for sym, its in matched.items():
            _write(sym, its)
    counts = {s: len(load(s)) for s in matched}
    log(f"اتطابق {sum(counts.values()):,} خبر على {len(counts)} شركة (من {len(items):,} عنوان)")
    return counts


# ───────────── تحليل العنوان ─────────────
def _rx(p: str) -> re.Pattern:
    # نفس توحيد الحروف بتاع العناوين — من غير lower() عشان رموز زي \S متبوظش
    return re.compile(p.translate(_AR_NORM), re.I)


_W = r"(?:\S+\s+){0,5}"
EVENTS = {
    "earn": _rx(r"ارباح|ربح|نتائج اعمال|القوائم المالي|ايرادات|مبيعات|profit|earnings|results|revenue|net income"),
    "div": _rx(r"(?:توزيع(?:ات)?|توزع|يوزع|تصرف|صرف) (?:\S+ ){0,3}(?:ارباح|نقدي|كوبون|جنيه|قرش)|كوبون|dividend|payout"),
    "bonus": _rx(r"اسهم مجاني|سهم مجاني|توزيع مجاني|تجزئ|bonus share|stock split"),
    "capital": _rx(r"زياد\S* (?:في )?راس ?(?:ال)?مال|اكتتاب|rights issue|capital increase"),
    "buyback": _rx(r"اسهم خزين|شراء اسهم|buyback|buy back|treasury shares"),
    "deal": _rx(r"استحواذ|صفق|اندماج|\bعقد(?:ا|ين)?\b|تعاقد|توقيع|توقع (?:عقد|اتفاق)|اتفاقي|شراك|مشروع\S* جديد|مصنع\S* جديد|"
                r"توسع|يطلق|تطلق|يطلقان|acqui|merger|deal|contract|agreement|stake|partnership|launch"),
    "rating": _rx(r"سعر مستهدف|السعر المستهدف|القيمه العادل|توصي\S* بالشراء|ترفع تصنيف|upgrade|target price|overweight|buy rating"),
    "bad": _rx(r"غرام|ايقاف|وقف التداول|شطب|تحقيق|دعوي|قضي|حجز|افلاس|تعثر|استقال|fine[ds]? |suspend|delist|lawsuit|probe|default|resign"),
}
EV_KEYS = list(EVENTS)
_UP = r"ارتفاع|ترتفع|يرتفع|ارتفعت|نمو|تنمو|نمت|قفز|تقفز|زياد|تضاعف|بزياد|يقفز|rise|rises|rose|jump|surge|grow|grew|climb|increase|up "
_DN = r"تراجع|تتراجع|يتراجع|انخفاض|تنخفض|انخفضت|هبوط|تهبط|fall|fell|drop|decline|down |slump|plunge"
_EARN = r"ارباح|ربح|ايرادات|مبيعات|profit|earnings|revenue|income|sales"
EARN_UP = _rx(rf"(?:{_UP})\S*\s+{_W}(?:{_EARN})|(?:{_EARN})\S*\s+{_W}(?:{_UP})|تحول\S* (?:الي |لل)ربح|swing to profit")
EARN_DN = _rx(rf"(?:{_DN})\S*\s+{_W}(?:{_EARN})|(?:{_EARN})\S*\s+{_W}(?:{_DN})|خسائر|خساره|net loss|losses")
LOSS_CUT = _rx(r"تقليص الخسائر|تقلص\S* خسائر|narrow\S* loss")
POS = _rx(r"ارتفاع|نمو|قفز|يرتفع|ترتفع|قياسي|تصدر الارتفاعات|اعلي مستوي|موافق|اعتماد|rise|jump|surge|growth|record|gain|approv")
NEG = _rx(r"تراجع|انخفاض|هبوط|يتراجع|تتراجع|تصدر الانخفاضات|ادني مستوي|خسائر|fall|drop|decline|plunge|loss|slump")
DENY = _rx(r"تنفي|ينفي|نفي|لا صحه|شائعات|denies|deny|rumou?r")
ACTIVITY = _rx(r"انشط الاسهم|الاكثر ارتفاعا|الاكثر تراجعا|تتصدر|يتصدر|تصدر|most active|top gainers|top losers")
PCT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:%|٪|في المائه|بالمائه)")
DIV_AMT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(جنيه|قرش)")


def analyze(title: str) -> dict:
    """قراءة العنوان: نوع الخبر، اتجاه الأرباح، الأرقام، والنبرة من -1 (وحش جدًا) لـ +1 (كويس جدًا)."""
    n = _norm(title)
    ev = {k: bool(rx.search(n)) for k, rx in EVENTS.items()}
    up, dn = bool(EARN_UP.search(n)), bool(EARN_DN.search(n))
    if LOSS_CUT.search(n):
        up, dn = True, False
    score = 0.5 * len(POS.findall(n)) - 0.5 * len(NEG.findall(n))
    score += 2 * up - 2 * dn
    score += 1.0 * ev["div"] + 1.0 * ev["bonus"] + 1.0 * ev["buyback"] + 1.0 * ev["rating"] + 0.7 * ev["deal"]
    score += 0.3 * ev["capital"] - 2.0 * ev["bad"]
    if DENY.search(n):
        score = -0.5 * score
    score /= 0.8   # (بعد القسمة على 3 تحت: حدث واحد قوي ≈ ±0.8)
    pcts = [float(x.replace(",", ".")) for x in PCT.findall(n)]
    div_amt = None
    if ev["div"]:
        m = DIV_AMT.search(n)
        if m:
            v = float(m.group(1).replace(",", "."))
            div_amt = v / 100 if m.group(2) == "قرش" else v
    return {**ev, "earn_up": up, "earn_down": dn, "activity": bool(ACTIVITY.search(n)),
            "pct": max(pcts) if pcts else None, "div_amt": div_amt, "tone": float(np.clip(score / 3, -1, 1))}


EV_LABELS = {"earn_up": "📈 أرباح طالعة", "earn_down": "📉 أرباح نازلة/خسائر", "earn": "💰 نتائج أعمال",
             "div": "💵 توزيعات", "bonus": "🎁 أسهم مجانية/تجزئة", "capital": "🏦 زيادة رأس مال",
             "buyback": "🔁 أسهم خزينة", "deal": "🤝 صفقة/عقد/توسع", "rating": "🎯 سعر مستهدف/توصية",
             "bad": "⚠️ خبر سلبي", "activity": "📊 نشاط في السوق"}


_FRAME_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}


def frame(sym: str, relevant_only: bool = True) -> pd.DataFrame:
    """كل أخبار السهم بعد التحليل (متخزنة لحد ما ملف السهم يتغير)."""
    p = _path(sym)
    mt = p.stat().st_mtime if p.exists() else 0.0
    hit = _FRAME_CACHE.get(sym)
    if hit and hit[0] == mt:
        return hit[1]
    df = _frame(sym)
    _FRAME_CACHE[sym] = (mt, df)
    return df


def _frame(sym: str) -> pd.DataFrame:
    cols = ["ts", "t", "src", "link", "trust", "n_cos"] + EV_KEYS + ["earn_up", "earn_down", "activity", "pct", "div_amt", "tone", "score"]
    items = load(sym)
    if not items:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(items)
    for c, d in (("link", ""), ("trust", 0.6), ("n_cos", 1), ("src", "")):
        if c not in df:
            df[c] = d
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(config.TZ).dt.tz_localize(None)
    an = pd.DataFrame([analyze(t) for t in df["t"]], index=df.index)
    df = df.join(an)
    # وزن الخبر: مصداقية المصدر × (الخبر عن الشركة دي بس ولا جدول فيه شركات كتير)
    df["score"] = df["tone"] * df["trust"] / np.sqrt(df["n_cos"].clip(lower=1))
    return df.sort_values("ts")


NEWS_FEATURES = ["news_1d", "news_5d", "news_surge", "news_tone5", "news_score1", "news_score5", "news_trust5",
                 "ev_earn5", "ev_earnup5", "ev_earndown5", "ev_div5", "ev_bonus5", "ev_capital5", "ev_buyback5",
                 "ev_deal5", "ev_rating5", "ev_bad5", "news_days_since"]


def features(sym: str, dates: pd.Series, decision_hour: int = 14) -> pd.DataFrame:
    """مؤشرات الأخبار لكل يوم قرار — من الأخبار اللي اتنشرت قبل الساعة 2:00 في اليوم ده بس."""
    dates = pd.to_datetime(pd.Series(dates)).dt.normalize()
    out = pd.DataFrame(index=dates.index, columns=NEWS_FEATURES, dtype=float)
    df = frame(sym)
    if df.empty:
        out[:] = 0.0
        out["news_days_since"] = 365.0
        return out
    ts = df["ts"].to_numpy(dtype="datetime64[ns]")
    cut = (dates + pd.Timedelta(hours=decision_hour)).to_numpy(dtype="datetime64[ns]")

    def lo_of(days):
        return np.searchsorted(ts, cut - np.timedelta64(days, "D"), side="right")

    hi = np.searchsorted(ts, cut, side="left")
    lo1, lo5, lo60 = lo_of(1), lo_of(5), lo_of(60)
    src_cols = {"tone": "tone", "score": "score", "trust": "trust", "earn": "earn", "earn_up": "earn_up",
                "earn_down": "earn_down", "div": "div", "bonus": "bonus", "capital": "capital", "buyback": "buyback",
                "deal": "deal", "rating": "rating", "bad": "bad"}
    cs = {k: np.concatenate([[0.0], df[c].astype(float).cumsum().to_numpy()]) for k, c in src_cols.items()}
    n1, n5, n60 = hi - lo1, hi - lo5, hi - lo60
    out["news_1d"] = n1
    out["news_5d"] = n5
    out["news_surge"] = n5 / (n60 / 12 + 0.5)          # الأخبار الأسبوع ده مقارنة بالمعتاد
    out["news_tone5"] = cs["tone"][hi] - cs["tone"][lo5]
    out["news_score1"] = cs["score"][hi] - cs["score"][lo1]
    out["news_score5"] = cs["score"][hi] - cs["score"][lo5]
    out["news_trust5"] = np.where(n5 > 0, (cs["trust"][hi] - cs["trust"][lo5]) / np.maximum(n5, 1), 0)
    for k, name in (("earn", "earn"), ("earn_up", "earnup"), ("earn_down", "earndown"), ("div", "div"), ("bonus", "bonus"),
                    ("capital", "capital"), ("buyback", "buyback"), ("deal", "deal"), ("rating", "rating"), ("bad", "bad")):
        out[f"ev_{name}5"] = cs[k][hi] - cs[k][lo5]
    last = ts[np.maximum(hi - 1, 0)]
    since = (cut - last) / np.timedelta64(1, "D")
    out["news_days_since"] = np.where(hi > 0, np.minimum(since, 365.0), 365.0)
    return out.astype(float)


def add_to_panel(panel: pd.DataFrame, date_col: str = "ctx_date") -> pd.DataFrame:
    """يضيف مؤشرات الأخبار لكل صف (سهم، يوم)."""
    parts = []
    for sym, g in panel.groupby("symbol"):
        f = features(sym, g[date_col])
        f.index = g.index
        parts.append(f)
    return panel.join(pd.concat(parts)) if parts else panel


def recent(sym: str, n: int = 8) -> pd.DataFrame:
    df = frame(sym)
    return df.tail(n).iloc[::-1] if len(df) else df


def tags(row) -> list[str]:
    keys = ["earn_up", "earn_down"] + [k for k in EV_KEYS if k != "earn"] + ["activity"]
    out = [EV_LABELS[k] for k in keys if bool(row.get(k))]
    if not out and row.get("earn"):
        out.append(EV_LABELS["earn"])
    return out


def summary(sym: str, days: int = 5) -> dict:
    """ملخص أخبار السهم آخر كام يوم: عدد، نبرة موزونة بالمصداقية، أهم حدث."""
    df = frame(sym)
    if df.empty:
        return {"n": 0, "score": 0.0, "label": "مفيش أخبار قريبة", "tone": "flat", "top": None}
    cut = pd.Timestamp.now(tz=config.TZ).tz_localize(None) - pd.Timedelta(days=days)
    d = df[df["ts"] >= cut]
    if d.empty:
        return {"n": 0, "score": 0.0, "label": "مفيش أخبار قريبة", "tone": "flat", "top": None}
    s = float(d["score"].sum())
    label = "أخبار إيجابية" if s >= 0.5 else "أخبار سلبية" if s <= -0.5 else "أخبار محايدة"
    top = d.reindex(d["score"].abs().sort_values(ascending=False).index).iloc[0]
    return {"n": len(d), "score": s, "label": label, "tone": "up" if s >= 0.5 else "down" if s <= -0.5 else "flat",
            "top": top.to_dict()}


def latest_all(symbols: list[str], hours: int = 48, n: int = 12) -> pd.DataFrame:
    """أحدث الأخبار المهمة على كل أسهم ثاندر (للصفحة الرئيسية)."""
    cut = pd.Timestamp.now(tz=config.TZ).tz_localize(None) - pd.Timedelta(hours=hours)
    parts = []
    for s in symbols:
        df = frame(s)
        if len(df):
            d = df[df["ts"] >= cut].copy()
            if len(d):
                d["symbol"] = s
                parts.append(d)
    if not parts:
        return pd.DataFrame()
    allx = pd.concat(parts)
    allx = allx.drop_duplicates(subset=["t", "symbol"])
    allx["imp"] = allx["score"].abs() + 0.2 * allx["trust"]
    return allx.sort_values(["ts"], ascending=False).head(n)
