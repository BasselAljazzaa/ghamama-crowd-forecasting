"""Round 24: bench building blocks for methods/r24_predict.py (camera D level curves, bench ratios per method,
event-resampling spreads). Output: reports/figures/round24_blocks.txt  (python methods/r24_blocks.py > that file)"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from methods import r14_common as C
ev = C.ev
def cache(*p): return pd.read_pickle(os.path.join(ev.CACHE_DIR, *p))
def R(g, c): return np.abs(g.y - g[c]).sum() / np.abs(g.y - g.ref_score).sum()
T20 = cache("r22", "r20_tabs.pkl")
# D level curves
grid = np.round(np.arange(0.70, 1.41, 0.01), 2)
for kind in ("hidden", "hidden-future"):
    d = T20[kind]; d = d[d.unit == "cam_D"]
    for (b, day), g in d.groupby(["bench", "day"]):
        den = np.abs(g.y - g.ref_score).sum()
        r = np.array([np.abs(g.y - c * g.ours).sum() / den for c in grid])
        k = r.argmin(); cs = grid[k]
        # curvature: fit r - rmin = a * ln(c/c*)^2 on |ln| <= 0.2
        x = np.log(grid / cs); m = np.abs(x) <= 0.2
        a = (np.sum((r[m] - r[k]) * x[m] ** 2) / np.sum(x[m] ** 4))
        def at(f): return np.interp(cs * f, grid, r) - r[k]
        print(f"{kind:14s} {b}@{day[5:]}: ours {R(g,'ours'):.3f} c*={cs:.2f} ratio at c* {r[k]:.3f}  a={a:.2f}  cost at -10% {at(0.9):.3f} +10% {at(1.1):.3f} -5% {at(0.95):.3f} +5% {at(1.05):.3f} -15% {at(0.85):.3f} +15% {at(1.15):.3f}  sum ours/sum y {g.ours.sum()/g.y.sum():.3f}")
# B/G curves for reference (Friday mirror)
for kind in ("hidden", "hidden-future"):
    d = T20[kind]; d = d[d.unit != "cam_D"]
    for (b, day), g in d.groupby(["bench", "day"]):
        den = np.abs(g.y - g.ref_score).sum()
        r = np.array([np.abs(g.y - c * g.ours).sum() / den for c in grid]); k = r.argmin()
        print(f"{kind:14s} BG {b}@{day[5:]}: ours {R(g,'ours'):.3f} c*={grid[k]:.2f} at c* {r[k]:.3f}")
# FM changes on T
FM = cache("r11_bench.pkl")["M"]["T"]
FM = ev.rescore(FM)
for kind, col, lay in (("forecast", "FT-F5", "Fri"), ("hidden", "FM-H1", "Sat"), ("hidden-future", "FT-HF", "Sat"), ("missing", "FM-M2", "Fri")):
    g = FM[(FM.kind == kind) & (FM.layout == lay) & np.isfinite(FM[col]) & np.isfinite(FM.cur)]
    print("FM", kind, lay, len(g), "cur %.3f fm %.3f" % (R(g, "cur"), R(g, col)))
# bootstrap sd of the forecast day ratio over blocks (T benches), v2
v2 = ev.rescore(cache("v2__testweek__fold_full__s0.pkl").holes)
rng = np.random.default_rng(0)
for lay in ("Fri", "Sat"):
    g = v2[(v2.kind == "forecast") & (v2.layout == lay)].copy()
    g["blk"] = (g.now_minute_of_day // 50).astype(int)
    num = np.abs(g.y - g.pred).groupby(g.blk).sum().values; den = np.abs(g.y - g.ref_score).groupby(g.blk).sum().values
    bs = [(lambda i: num[i].sum() / den[i].sum())(rng.integers(0, len(num), len(num))) for _ in range(4000)]
    print("forecast T", lay, "ratio %.3f blocks %d bootstrap sd %.3f" % (num.sum() / den.sum(), len(num), np.std(bs)))
# missing TX cluster bootstrap for the mix
from methods import r22_missing as M22
tabs = M22.tables()
for bn in ("TX", "TC", "T"):
    for lay in ("Fri", "Sat"):
        q = tabs[bn][tabs[bn].layout == lay].copy()
        q["mix"] = M22.mix(q, 0.5, 0.2)
        line = f"missing {bn}-{lay}: CDH {R(q,'CDH'):.3f} mix {R(q,'mix'):.3f} v2 {R(q,'v2'):.3f} v1 {R(q,'v1'):.3f} group {R(q,'group'):.3f} M4 {R(q,'M4'):.3f}"
        if bn != "T":
            cl = M22.real_cluster(q)
            num = np.abs(q.y - q.mix).groupby(cl).sum().values; den = np.abs(q.y - q.ref_score).groupby(cl).sum().values
            bs = [(lambda i: num[i].sum() / den[i].sum())(rng.integers(0, len(num), len(num))) for _ in range(4000)]
            line += f" | clusters {len(num)} bootstrap sd {np.std(bs):.3f}"
        print(line)
# hidden / HF other numbers
h = T20["hidden"]; hf = T20["hidden-future"]
for nm, d in (("hidden", h), ("hf", hf)):
    print(nm, d.groupby(["bench", "day"]).apply(lambda g: round(R(g, "ours"), 3)).to_dict())
st = ev.rescore(cache("starter_r3__testweek__fold_full__s0.pkl").holes); v1 = ev.rescore(cache("v1r2__testweek__fold_full__s0.pkl").holes)
for nm, d in (("starter", st), ("v1", v1), ("v2", v2)):
    out = {}
    for kind, lay in (("forecast", "Fri"), ("hidden", "Sat"), ("hidden-future", "Sat"), ("forecast", "Sat"), ("hidden", "Fri"), ("hidden-future", "Fri")):
        g = d[(d.kind == kind) & (d.layout == lay)]; out[f"{kind}@{lay}"] = round(R(g, "pred"), 3)
    print(nm, out)
B16 = cache("r16_bench__testweek.pkl")["df"]
from methods import r16_eval as E16
q = E16.sel(B16, "hidden", "Sat"); print("r16 T@19 hidden: v2 %.3f H6 %.3f LV %.3f" % (R(q, "v2"), R(q, "H6"), R(q, "LV")))
q = E16.sel(B16, "hidden", "Fri"); print("r16 T@18 hidden D: v2 %.3f H6 %.3f LV %.3f" % (R(q, "v2"), R(q, "H6"), R(q, "LV")))
BJ = cache("r16_bench__both_weeks_jit.pkl")["df"]
for lay in ("Fri", "Sat"):
    q = E16.sel(BJ, "hidden", lay)
    print("r16 J hidden", lay, q.groupby("day").apply(lambda g: dict(v2=round(R(g, "v2"), 3), H6=round(R(g, "H6"), 3), LV=round(R(g, "LV"), 3))).to_dict())
HP = cache("r13_hf_parts.pkl")["B"]
for bn in ("T", "J"):
    d = ev.rescore(HP[bn]) if bn == "T" else HP[bn]
    d = d[d.kind == "hidden-future"]
    print("r13 HF", bn, d.groupby(["layout", "day"]).apply(lambda g: dict(v2=round(R(g, "v2"), 3), AFR=round(R(g, "AFR"), 3), n=len(g))).to_dict())
