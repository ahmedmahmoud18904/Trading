"""ينزّل كل البيانات لكل الأسهم (15m + 30m + 1h + 1d)."""
import sys, time
from egx_trader import config, data

syms = data.refresh_universe()
print("عدد الأسهم:", len(syms))
for iv in sys.argv[1:] or ["15m", "1h", "30m", "1d"]:
    t = time.time()
    got = data.update_many(syms + [config.INDEX_SYMBOL], iv, workers=5)
    miss = sorted(set(syms) - set(got))
    print(f"{iv}: {len(got)} في {time.time()-t:.0f}s — ناقص {len(miss)}: {miss[:30]}", flush=True)
