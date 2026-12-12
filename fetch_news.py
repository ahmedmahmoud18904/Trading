"""أخبار الشركات من المصادر الموثوقة (شوف egx_trader/news_sources.py).

    python fetch_news.py          ← الأرشيف من 2022 (أول مرة بس — بيكمل من مكان ما وقف لو اتقطع)
    python fetch_news.py --recent ← الجديد من كل المصادر (ثواني)
"""
import sys
import time

from egx_trader import news

t = time.time()
if "--recent" in sys.argv:
    print(f"أخبار جديدة: {news.poll_live()}", flush=True)
else:
    news.arabic_names(refresh=True)
    news.backfill_all("2022-01-01", log=lambda m: print(f"[{time.time() - t:5.0f}s] {m}", flush=True))
print("خلص", flush=True)
