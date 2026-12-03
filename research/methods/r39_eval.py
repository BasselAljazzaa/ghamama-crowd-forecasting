"""
Round 39, task 4 gate run: the pre-registered forecast candidates F1-F5 (reports/round_39_designs.md).
    python methods/r39_eval.py -> reports/figures/round39_forecast.txt, cache/r39/eval_forecast.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r39_flow as FL  # noqa: E402
from methods import r39_model as MD  # noqa: E402

W = {"W1": ("2026-09-04", "2026-09-05"), "W2": ("2026-09-11", "2026-09-12")}
WGRID = np.round(np.arange(0, 1.0001, 0.1), 2)
FIG = os.path.join(ev.ROOT, "reports", "figures")


def jum(M):
    P = {d: ev.prayer_times(d)["dhuhr"] for d in M.day.unique()}
    return np.array([w.startswith("Fri") and P[d] + 10 <= t <= P[d] + 75 for d, w, t in zip(M.day, M.weekday, M.t)])


def benches(delays):
    B = {}
    for b in ("J", "T", "TL", "TW"):
        q = MD.prep(FL.load(b), delays)
        q = q[q.kind == "forecast"].reset_index(drop=True)
        q["jum"] = jum(q)
        B[b] = q
    return B


# ---------- candidate machinery: fit(train) -> params ; pred(rows, params) ----------
def res_fit(q, excl_jum):
    q = q[~q.jum] if excl_jum else q
    return MD.fit(q, ("AEF",))


def res_pred(q, g, excl_jum):
    p = MD.apply(q, g)
    return np.where(q.jum.values, q.v2.values, p) if excl_jum else p


def alone_fit(q):
    g = {}
    for key, r in q[q.Lnow.notna()].groupby(["grp", "phase", "hb"]):
        e = [np.abs(np.exp(r.Lnow.values + x * r.S.values) - r.y.values).sum() for x in MD.GRID]
        g[key] = float(MD.GRID[int(np.argmin(e))])
    return g


def alone_pred(q, g):
    gg = np.array([g.get(k, 0.0) for k in zip(q.grp, q.phase, q.hb)])
    p = np.exp(q.Lnow.values + gg * q.S.values)
    return np.where(np.isfinite(p), p, q.v2.values)


def blend_fit(q, ga):
    q = q.assign(F=alone_pred(q, ga))
    w = {}
    for key, r in q.groupby(["phase", "hb"]):
        lv, lf = MD.lg(r.v2), MD.lg(r.F)
        e = [np.abs(np.exp((1 - x) * lv + x * lf) - r.y.values).sum() for x in WGRID]
        w[key] = float(WGRID[int(np.argmin(e))])
    return w


def blend_pred(q, ga, w):
    F = alone_pred(q, ga)
    ww = np.array([w.get(k, 0.0) for k in zip(q.phase, q.hb)])
    return np.exp((1 - ww) * MD.lg(q.v2) + ww * MD.lg(F))


def make(name):
    if name in ("F1", "F2", "F5"):
        ex = name == "F2"
        return (lambda tr: res_fit(tr, ex)), (lambda q, p: res_pred(q, p, ex))
    if name == "F3":
        return alone_fit, alone_pred
    if name == "F4":
        def f(tr):
            ga = alone_fit(tr)
            return ga, blend_fit(tr, ga)
        return f, (lambda q, p: blend_pred(q, p[0], p[1]))
    raise ValueError(name)


def phase_delta(q, col):
    out = {}
    for ph, r in q.groupby("phase"):
        den = (r.ref_score - r.y).abs().sum()
        out[ph] = float(((r[col] - r.y).abs().sum() - (r.v2 - r.y).abs().sum()) / den)
    return out


def day_contrib(q, col, by):
    den = q.groupby("day").apply(lambda r: (r.ref_score - r.y).abs().sum())
    d = q.assign(dE=(q[col] - q.y).abs() - (q.v2 - q.y).abs()).groupby(["day", by]).dE.sum().unstack()
    return d.div(den, axis=0)


def run(name, B, L):
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    fit, pred = make(name)
    J = B["J"].copy()
    J["lodo"] = np.nan
    J["lowo"] = np.nan
    for d in sorted(J.day.unique()):
        te = J.day == d
        J.loc[te, "lodo"] = pred(J[te], fit(J[~te]))
    for wk, days in W.items():
        te = J.day.isin(days)
        J.loc[te, "lowo"] = pred(J[te], fit(J[~te]))
    pall = fit(J)
    R = {"J": J}
    for b in ("T", "TL", "TW"):
        q = B[b].copy()
        q["pred"] = pred(q, pall)
        R[b] = q
    if name == "F5":
        q = R["TW"]
        for d in sorted(q.day.unique()):
            tr = pd.concat([J, q[q.day != d]], ignore_index=True)
            te = q.day == d
            q.loc[te, "pred"] = pred(q[te], fit(tr))
    say(f"\n## {name}")
    r0 = MD.table_by(J, "day", "lodo")
    say("  J LODO   day ratio v2 -> new (delta): " + " | ".join(f"{k[5:]} {a:.3f}->{b:.3f} ({c:+.4f})"
                                                              for k, a, b, c in zip(r0.key, r0.v2, r0.new, r0.delta)))
    wl = []
    gates = {}
    for wk, days in W.items():
        r = J[J.day.isin(days)]
        dlt = MD.ratio(r, "lowo") - MD.ratio(r, "v2")
        gates[f"J LOWO {wk}"] = dlt < 0
        wl.append(f"{wk} {MD.ratio(r, 'v2'):.3f}->{MD.ratio(r, 'lowo'):.3f} ({dlt:+.4f})")
    say("  J LOWO   week ratio (pooled): " + " | ".join(wl))
    r1 = MD.table_by(J, "day", "lowo")
    say("  J LOWO   per day: " + " | ".join(f"{k[5:]} {c:+.4f}" for k, c in zip(r1.key, r1.delta)))
    for b in ("T", "TL", "TW"):
        q = R[b]
        t = MD.table_by(q, "day")
        parts = []
        for k, a, bb, c in zip(t.key, t.v2, t.new, t.delta):
            lo, hi, pw = MD.resample(q[q.day == k])
            n, sh = MD.cycle_share(q[q.day == k])
            parts.append(f"{k[5:]} {a:.3f}->{bb:.3f} ({c:+.4f}; 80% [{lo:+.4f}, {hi:+.4f}], P(worse) {pw:.2f};"
                         f" cycles changed {n}, improved {sh:.0%})")
            if b == "TW":
                gates[f"TW {k[5:]}"] = c < 0
        say(f"  {b:3s}      " + " | ".join(parts))
    # phases
    worst = 0.0
    for b, col in (("J", "lodo"), ("TW", "pred")):
        q = R[b]
        for d, r in q.groupby("day"):
            pdl = phase_delta(r, col)
            worst = max(worst, max(pdl.values()))
            say(f"  phase delta {b} {d[5:]}: " + " ".join(f"{k} {v:+.4f}" for k, v in pdl.items()))
    gates["no phase worse > 0.02"] = worst <= 0.02
    for b, col in (("J", "lodo"), ("TW", "pred"), ("TL", "pred"), ("T", "pred")):
        say(f"  {b} contribution to the day ratio by camera:")
        say("    " + day_contrib(R[b], col, "unit").round(4).to_string().replace("\n", "\n    "))
    for b, col in (("J", "lodo"), ("TW", "pred")):
        say(f"  {b} contribution by horizon bucket (after phase rows only change for F1/F2/F5):")
        say("    " + day_contrib(R[b], col, "hb").round(4).to_string().replace("\n", "\n    "))
    say("  params (all J): " + str(pall if not isinstance(pall, tuple) else pall[1]))
    say("  GATES: " + " | ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in gates.items())
        + f"  -> {'ALL PASS' if all(gates.values()) else 'FAIL'}")
    return R, gates


def main():
    L = ["# Round 39, task 4: pre-registered forecast candidates (methods/r39_eval.py; designs reports/round_39_designs.md)",
         "# ratio = sum|pred-y| / sum|ref-y| per day; delta = new - v2 (negative = better). Forecast rows only.",
         "# J LODO/LOWO: fitted without the day / week. T, TL, TW: fitted on all J (F5: J + the other TW day)."]
    # choose d for A/E/F on J LODO mean
    best = None
    for d in (1, 2, 3, 4):
        B = benches({"AEF": d, "DH": 4, "BG": 5, "C": 1})
        J = B["J"].copy()
        J["p"] = np.nan
        for day in sorted(J.day.unique()):
            te = J.day == day
            J.loc[te, "p"] = res_pred(J[te], res_fit(J[~te], False), False)
        m = MD.table_by(J, "day", "p").delta.mean()
        L.append(f"# d choice on J LODO (mean day delta): d={d} {m:+.4f}")
        if best is None or m < best[1]:
            best = (d, m)
    L.append(f"# chosen d = {best[0]}")
    B = benches({"AEF": best[0], "DH": 4, "BG": 5, "C": 1})
    out = {}
    for name in ("F1", "F2", "F3", "F4", "F5"):
        out[name] = run(name, B, L)
    pd.to_pickle({k: v[1] for k, v in out.items()}, os.path.join(ev.CACHE_DIR, "r39", "eval_forecast.pkl"))
    open(os.path.join(FIG, "round39_forecast.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
