"""نسخة احتياطية يومية لملفاتك المهمة في فولدر backups (جوه OneDrive → بتترفع على السحابة لوحدها).

- كل يوم: zip فيه صفقاتك + سجل الترشيحات + الإعدادات (آخر 30 يوم)
- الموديلات: آخر نسختين (لو التدريب الجديد باظ، ترجع للقديم)
الرجوع: افتح الـ zip وانسخ الملف لفولدر data.
"""
from __future__ import annotations

import shutil
import zipfile

import pandas as pd

from . import config

FILES = ["trades.json", "journal.json", "settings.json", "bot_pending.json", "today_picks.json"]
MODELS = ["swing.pkl", "intraday.pkl", "forecast.pkl", "swing_report.json", "forecast_report.json"]
KEEP_DAYS = 30


def daily() -> str | None:
    """بيعمل نسخة النهارده لو لسه متعملتش. بيرجّع اسم الملف أو None."""
    d = config.BACKUP_DIR
    d.mkdir(exist_ok=True)
    day = f"{pd.Timestamp.now(tz=config.TZ):%Y-%m-%d}"
    out = d / f"data-{day}.zip"
    if out.exists():
        return None
    tmp = out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            p = config.DATA_DIR / f
            if p.exists():
                z.write(p, f)
    tmp.replace(out)
    for old in sorted(d.glob("data-*.zip"))[:-KEEP_DAYS]:
        old.unlink(missing_ok=True)
    models()
    return out.name


def models():
    """نسخة من الموديلات لو اتغيّرت من آخر نسخة (بنحتفظ بآخر نسختين)."""
    md = config.BACKUP_DIR / "models"
    md.mkdir(parents=True, exist_ok=True)
    for f in MODELS:
        src = config.MODEL_DIR / f
        if not src.exists() or src.stat().st_size == 0:
            continue
        cur, prev = md / f, md / f"prev-{f}"
        if cur.exists() and cur.stat().st_mtime >= src.stat().st_mtime and cur.stat().st_size == src.stat().st_size:
            continue
        if cur.exists():
            shutil.copy2(cur, prev)
        shutil.copy2(src, cur)


def latest() -> str | None:
    z = sorted(config.BACKUP_DIR.glob("data-*.zip")) if config.BACKUP_DIR.exists() else []
    return z[-1].name if z else None
