"""إعدادات البرنامج: قائمة الأسهم، معاملات الصفقة، التكاليف."""
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

BACKUP_DIR = ROOT / "backups"


def write_json_safe(path: Path, obj) -> None:
    """كتابة آمنة لملفاتك المهمة: النسخة السليمة الحالية تتحفظ .bak، والجديد يتكتب في ملف مؤقت وبعدين يحل محله."""
    import json
    import shutil
    if path.exists():
        try:
            json.loads(path.read_text(encoding="utf-8"))
            shutil.copy2(path, path.with_suffix(".bak.json"))
        except (OSError, ValueError):
            pass                                  # الحالي بايظ — منحفظهوش فوق النسخة السليمة
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_json_safe(path: Path, default):
    """لو الملف بايظ: نرجع لآخر نسخة سليمة (.bak) — بدل ما نعتبره فاضي ونمسح كل حاجة في أول حفظ."""
    import json
    for p in (path, path.with_suffix(".bak.json")):
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
    if path.exists():
        raise RuntimeError(f"{path.name} بايظ ومفيش نسخة سليمة — رجّعه من فولدر backups")
    return default


TZ = ZoneInfo("Africa/Cairo")
EXCHANGE = "EGX"
INDEX_SYMBOL = "EGX30"

MIN_VALUE_MN = 10.0   # أقل متوسط قيمة تداول يومي (مليون جنيه) عشان السهم يدخل القائمة

# قائمة احتياطية لو الـ Scanner مش شغال — القائمة الأساسية بتتجاب أوتوماتيك (data.universe())
UNIVERSE = [
    "COMI", "EFIC", "ORAS", "TMGH", "ZMID", "GTWL", "ABUK", "MFPC", "EMFD", "PHDC",
    "NIPH", "FWRY", "OFH", "SKPC", "AIH", "EGCH", "ATQA", "HRHO", "PHAR", "MASR",
    "EGAL", "BTFH", "OCDI", "ADIB", "GBCO", "EAST", "CLHO", "SPMD", "VLMRA", "ISPH",
    "TALM", "EFID", "SWDY", "EFIH", "PRDC", "RMDA", "AMER", "ORWE", "RAYA", "ACAMD",
    "SUGR", "CIRA", "ALCN", "ELKA", "EGTS", "MTIE", "POUL", "DSCW", "AFDI", "JUFO",
    "QNBE", "ASCM", "SAUD", "OLFI", "RACC", "CIEB", "ETEL", "HELI", "AMOC",
    "ORHD", "CCAP", "ARCC",
]

NAMES = {
    "COMI": "التجاري الدولي CIB", "EFIC": "المالية والصناعية للأسمدة", "ORAS": "أوراسكوم كونستراكشون",
    "TMGH": "طلعت مصطفى", "ZMID": "زهراء المعادي", "GTWL": "جولدن تكس للأصواف", "ABUK": "أبوقير للأسمدة",
    "MFPC": "موبكو", "EMFD": "إعمار مصر", "PHDC": "بالم هيلز", "NIPH": "النيل للأدوية", "FWRY": "فوري",
    "OFH": "أوراسكوم المالية", "SKPC": "سيدي كرير للبتروكيماويات", "AIH": "أرابيا القابضة",
    "EGCH": "الصناعات الكيماوية كيما", "ATQA": "عتاقة للصلب", "HRHO": "إي إف جي القابضة",
    "PHAR": "إيبيكو", "MASR": "مدينة مصر", "EGAL": "مصر للألومنيوم", "BTFH": "بلتون المالية",
    "OCDI": "سوديك", "ADIB": "أبوظبي الإسلامي مصر", "GBCO": "جي بي كوربوريشن", "EAST": "الشرقية للدخان",
    "CLHO": "كليوباترا مستشفيات", "SPMD": "سبيد ميديكال", "VLMRA": "فاليمور", "ISPH": "ابن سينا فارما",
    "TALM": "تعليم", "EFID": "إيديتا", "SWDY": "السويدي إليكتريك", "EFIH": "إي فاينانس",
    "PRDC": "بايونيرز العقارية", "RMDA": "راميدا", "AMER": "عامر جروب", "ORWE": "النساجون الشرقيون",
    "RAYA": "راية القابضة", "ACAMD": "العربية لإدارة الأصول", "SUGR": "الدلتا للسكر", "CIRA": "القاهرة للاستثمار (سيرا)",
    "ALCN": "الإسكندرية للحاويات", "ELKA": "القاهرة للإسكان", "EGTS": "المصرية للمنتجعات",
    "MTIE": "إم إم جروب", "POUL": "القاهرة للدواجن", "DSCW": "دايس", "AFDI": "الأهلي للتنمية",
    "JUFO": "جهينة", "QNBE": "QNB مصر", "ASCM": "أسيك للتعدين", "SAUD": "بنك البركة", "OLFI": "عبور لاند",
    "RACC": "راية لخدمات مراكز الاتصالات", "CIEB": "كريدي أجريكول", "ETEL": "المصرية للاتصالات",
    "HELI": "مصر الجديدة للإسكان", "ESRS": "حديد عز", "AMOC": "أموك", "ORHD": "أوراسكوم للتنمية",
    "CCAP": "القلعة", "ARCC": "العربية للأسمنت", "KIMA": "كيما", "MNHD": "مدينة نصر",
}

COST_PCT = 0.40       # تكلفة اللفة كاملة % (عمولة 0.1%×2 + رسوم بورصة/مقاصة/هيئة + دمغة) — محافظ
try:                  # لو اتعدّلت من صفحة الإعدادات (العمولة الحقيقية من كشف حساب ثاندر)
    import json as _json
    COST_PCT = float(_json.loads((DATA_DIR / "settings.json").read_text(encoding="utf-8")).get("cost_pct", COST_PCT))
except (OSError, ValueError, TypeError):
    pass

# ─── الموديل الأساسي: سوينج قصير (اللي أثبت نفسه في الاختبار) ───
# القرار بالبيانات لحد 2:00 م ← الشراء 2:00–2:25 (تداول مستمر لحد 2:15 أو مزاد/جلسة سعر الإقفال)
# اتختارت من تجارب research/ (وسط «هضبة» نتايج كويسة — مش قمة معزولة)
SWING = dict(target_pct=7.0, stop_pct=3.5, horizon=6, entry_mode="close",
             min_value_mn=5.0, since="2022-01-01", n_seeds=5)
SWING_PARAMS = dict(num_leaves=31, min_child_samples=300, n_estimators=400, learning_rate=0.02,
                    colsample_bytree=0.7, reg_lambda=20.0)   # اتختاروا على نص فترة الاختبار واتأكدوا على النص التاني

# ─── موديل التوقيت اللحظي (تجريبي — حوالي التعادل بعد التكلفة) ───
INTRADAY = dict(interval="15m", target_pct=2.0, stop_pct=1.0, min_value_mn=20.0)
