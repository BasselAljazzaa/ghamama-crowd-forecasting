"""Round 29: the clean-copy reproduction check of final_package/ with the three files it now builds
(sub_r22_sat_m.csv first pick; sub_r28_sat_mh_imam_hedge.csv second pick from Nov 18; sub_r22_sat_mh_hedge.csv fallback).
Same procedure as methods/r24_package_check.py (run unchanged, constants redirected).
    python methods/r29_package_check.py   -> reports/figures/round29_package.txt
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r24_package_check as P  # noqa: E402

P.FILES = ("sub_r22_sat_m.csv", "sub_r28_sat_mh_imam_hedge.csv", "sub_r22_sat_mh_hedge.csv")
P.COPY = os.path.join(P.ROOT, "cache", "r29_cleancopy")
P.OUT = os.path.join(P.ROOT, "reports", "figures", "round29_package.txt")
assert P.COPY.startswith(P.ROOT) and P.OUT.startswith(P.ROOT)

if __name__ == "__main__":
    P.main()
