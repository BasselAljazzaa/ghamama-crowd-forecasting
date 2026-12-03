"""
Round 15, task C: do our predictions sit above or below the median of the truth? (reports/round_15_designs.md, sec. 3)

Per kind, the current method p on the benches; k* = argmin_k sum |y - k p| = the p-weighted median of y / p (the
MAE-optimal single factor), the plain median of y / p, per camera group, bootstrap over `now` cycles.
  forecast       p = v2                        earlier weeks: J, FBR+ (weights w)   test week: T
  missing        p = CDH                       earlier weeks: J (round 14)          test week: T, TX
  hidden         p = H6 with LV-CL block level earlier weeks: HJ (round 10)         test week: HT
  hidden-future  p = AFR on B/G, v2 on D       earlier weeks: J, FBR+ (round 13)    test week: T
Rule C (designs section 3), applied as written; output reports/figures/round15_median.txt, cache/r15_median.pkl
Bench tables only (evaluation); nothing here reads the real test's future or the sample file.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import r8_stats as S  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round15_median.txt")
GRP = {"cam_A": "AEF", "cam_E": "AEF", "cam_F": "AEF", "cam_B": "BDG", "cam_D": "BDG", "cam_G": "BDG",
       "cam_C": "CH", "cam_H": "CH"}
NB = 300


def wmedian(r, w):
    o = np.argsort(r)
    r, w = r[o], w[o]
    c = np.cumsum(w)
    return float(r[np.searchsorted(c, 0.5 * c[-1])])


def kstar(d, w=None):
    p = np.clip(d.p.values.astype(float), 0.5, None)
    y = np.clip(d.y.values.astype(float), 0, None)
    ww = p * (1.0 if w is None else np.asarray(w, float))
    return wmedian(y / p, ww), float(np.median(y / p))


def kboot(d, w=None, seed=0):
    rng = np.random.default_rng(seed)
    key = pd.factorize(d.recording.str.replace(r"[+-]\d+$", "", regex=True).str.replace(r"#[SF]\+\d+$", "", regex=True)
                       + "|" + d.cycle.astype(str))[0]
    groups = [np.flatnonzero(key == k) for k in range(key.max() + 1)]
    out = []
    for _ in range(NB):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        out.append(kstar(d.iloc[idx], None if w is None else np.asarray(w)[idx])[0])
    return np.percentile(out, [10, 90])


def load():
    B12 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts.pkl"))["B"]
    M14 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r14_ideas.pkl"))
    H10 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_parts.pkl"))
    F13 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl"))["B"]
    out = {}

    def prep(d, col, w=None):
        d = d[d.unit.isin(ev.SCORED_UNITS)].copy()
        d["p"] = d[col].astype(float)
        d["w"] = 1.0 if w is None else d[w]
        d["grp"] = d.unit.map(GRP)
        return d.reset_index(drop=True)
    out["forecast"] = {"J": prep(B12["J"], "v2"), "FBR+": prep(B12["D"], "v2", "w"), "T": prep(B12["T"], "v2")}
    out["missing"] = {"J": prep(M14["J"], "CDH"), "T": prep(M14["T"], "CDH"), "TX": prep(M14["TX"], "CDH")}
    out["hidden"] = {"HJ": prep(H10["HJ"], "LV-CL"), "HT": prep(H10["HT"], "LV-CL")}
    hf = {}
    for b, nm in (("J", "J"), ("D", "FBR+"), ("T", "T")):
        d = F13[b].copy()
        d["cur"] = np.where(d.unit.isin(["cam_B", "cam_G"]), d.AFR, d.v2)
        hf[nm] = prep(d, "cur")
    out["hidden-future"] = hf
    return out


EARLY = {"forecast": ("J", "FBR+"), "missing": ("J",), "hidden": ("HJ",), "hidden-future": ("J", "FBR+")}
TEST = {"forecast": ("T",), "missing": ("T", "TX"), "hidden": ("HT",), "hidden-future": ("T",)}


def ratio_with(d, k, lay=None):
    q = d if lay is None else d[d.layout == lay]
    q = q.assign(pk=q.p * k)
    return S.paired(q, "pk", "p", q.w.values)


def main():
    lines = []
    say = C.say_to(lines)
    B = load()
    say("# Round 15 task C: median correction. k* = p-weighted median of truth / prediction (the MAE-optimal factor);"
        " med = plain median of y / p; [10%, 90%] bootstrap over cycles")
    res = {}
    for kind, benches in B.items():
        say(f"\n## {kind}")
        say(f"{'bench':6s} {'layout':6s} {'n':>6s} {'k*':>7s} {'[10, 90]':>16s} {'med':>7s}   by group k* (AEF / BDG / CH)")
        tab = {}
        for b, d in benches.items():
            for lay in ("Fri", "Sat", "both"):
                q = d if lay == "both" else d[d.layout == lay]
                if not len(q):
                    continue
                k, m = kstar(q, q.w.values)
                lo, hi = kboot(q, q.w.values)
                gk = {g: kstar(qq, qq.w.values)[0] for g, qq in q.groupby("grp")}
                tab[(b, lay)] = dict(k=k, lo=lo, hi=hi, med=m, g=gk)
                say(f"{b:6s} {lay:6s} {len(q):6d} {k:7.3f} [{lo:6.3f}, {hi:6.3f}] {m:7.3f}   "
                    + " / ".join(f"{gk.get(g, np.nan):.3f}" for g in ("AEF", "BDG", "CH")))
        # rule C
        ek = [tab[(b, "both")]["k"] for b in EARLY[kind]]
        k_J = ek[0]
        c1 = all(abs(np.log(k)) >= 0.02 for k in ek) and len({np.sign(np.log(k)) for k in ek}) == 1
        c2, c3, rows = True, True, []
        for b in TEST[kind]:
            d = benches[b]
            pooled = ratio_with(d, k_J)
            days = {lay: ratio_with(d, k_J, lay) for lay in ("Fri", "Sat") if (d.layout == lay).any()}
            ok2 = pooled[1] < 0 and pooled[3] >= 0.80 and all(v[1] <= 0.003 for v in days.values())
            ok3 = np.sign(np.log(tab[(b, "both")]["k"])) == np.sign(np.log(k_J))
            c2 &= ok2
            c3 &= ok3
            rows.append(f"   {b}: with x{k_J:.3f}: pooled {S.fmt(pooled)}; " + "; ".join(f"{l} {S.fmt(v)}" for l, v in days.items())
                        + f"  -> cond 2 {'ok' if ok2 else 'no'}, cond 3 {'ok' if ok3 else 'no'} (k_T {tab[(b, 'both')]['k']:.3f})")
        say(f"rule C: k_J = {k_J:.3f} (earlier-week benches {', '.join(f'{b} {k:.3f}' for b, k in zip(EARLY[kind], ek))}); "
            f"cond 1 (|log k| >= 0.02, same side on every earlier-week bench): {'ok' if c1 else 'no'}")
        for r in rows:
            say(r)
        # rule 4: per group
        g_early = [tab[(b, "both")]["g"] for b in EARLY[kind]]
        g_test = [tab[(b, "both")]["g"] for b in TEST[kind]]

        def opposite(gs):
            out = []
            for g in gs:
                up = [k for k, v in g.items() if np.log(v) >= 0.02]
                dn = [k for k, v in g.items() if np.log(v) <= -0.02]
                out.append(bool(up and dn))
            return all(out)
        c4 = opposite(g_early) and opposite(g_test)
        acc = c1 and c2 and c3
        say(f"verdict: {'ACCEPTED x%.3f' % k_J if acc else 'rejected'}; per-group rule 4 (opposite sides >= 2% on every "
            f"bench): {'met' if c4 else 'not met'}")
        res[kind] = dict(tab=tab, k_J=k_J, c1=c1, c2=c2, c3=c3, c4=c4, acc=acc)
    pd.to_pickle(res, os.path.join(ev.CACHE_DIR, "r15_median.pkl"))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
