#!/usr/bin/env python3
"""
Download the full NASA OMNI2 hourly dataset for the capstone study period.
Source: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/  (public, no token)
Usage:  python fetch_omni2.py            # 1996-2025 into ./omni2_raw/
        python fetch_omni2.py 2010 2020  # custom year range
"""
import sys, os, urllib.request

BASE = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{}.dat"
FMT  = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text"

def main():
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 1996
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2025
    out = "omni2_raw"
    os.makedirs(out, exist_ok=True)
    # format / data-dictionary
    try:
        urllib.request.urlretrieve(FMT, os.path.join(out, "omni2_FORMAT.txt"))
        print("saved omni2_FORMAT.txt")
    except Exception as e:
        print("format doc failed:", e)
    total = 0
    for y in range(y0, y1 + 1):
        dst = os.path.join(out, f"omni2_{y}.dat")
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f"skip {y} (exists)"); continue
        try:
            urllib.request.urlretrieve(BASE.format(y), dst)
            kb = os.path.getsize(dst) / 1024
            total += kb
            print(f"downloaded omni2_{y}.dat ({kb:.0f} KB)")
        except Exception as e:
            print(f"FAILED {y}: {e}")
    print(f"\nDone. {y0}-{y1} into ./{out}/  (~{total/1024:.1f} MB)")

if __name__ == "__main__":
    main()
