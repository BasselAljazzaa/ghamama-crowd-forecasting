"""
Round 17 Task 0 (reports/round_17_designs.md, section 1): why bench gains reversed on the board.

  b1real    B1's rows on the real Friday (sub_r16_fri_b1 vs sub_r14_fri_jumua): per block, phase, size, shape change
  b1bench   B1's bench gain on HJ-Fri Sep 11, by block, camera and jitter
  days      own-day and per-event breakdown of cached bench results: B1, LV-CL, H6 (hidden, r16 benches), COMB / PP /
            SS-G (forecast, r12 benches), AFR (hidden-future, r13 benches), CDH / M4 (missing, r14 benches), Jumu'ah D3
  ph        pseudo-hidden shape check PH: visible cameras A, C, E, F, H treated as hidden; anchor shape vs anchor shape +
            1/2 x the source day's centred camera/anchor ratio path (B1's construction), shape-only MAE (block level
            set to the truth); test week, week 1, and same weekday one week apart
Output: reports/figures/round17_task0.txt. Evaluation only (released rows, cached bench tables, the two upload files).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import hidden as H  # noqa: E402
from methods import r16_eval as E  # noqa: E402
from methods import r12_bench as RB  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round17_task0.txt")
ANCH = ["cam_A", "cam_C", "cam_E", "cam_F", "cam_H"]


def phase(day, t):
    m, p = H.adhan_position(day, t)
    names = np.array(H.PRAYER_NAMES + ("none",))
    return names[np.where(p >= 0, p, len(names) - 1)], m


def b1real(say):
    full, rel, holes = ev.load_data()
    sub = lambda n: pd.read_csv(os.path.join(ev.ROOT, "submissions", n)).set_index("id").people  # noqa: E731
    a, b = sub("sub_r14_fri_jumua.csv"), sub("sub_r16_fri_b1.csv")
    h = holes.set_index("id")
    d = h.loc[a.index].copy()
    d["base"], d["b1"] = a, b
    d = d[(d.recording == ev.LAYOUTS["Fri"]) & (d.kind == "hidden")]
    d["ch"] = (d.b1 - d.base).abs() > 5e-4
    R = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r16_bench__real.pkl"))["df"].set_index("id")
    d["blk"] = R.blk.reindex(d.index)
    d["prayer"], d["m"] = phase("2026-09-18", d.minute_of_day.values)
    d["lr"] = np.log(d.b1.clip(0.1) / d.base.clip(0.1))
    say("## B1 on the real Friday (rows changed vs the base)")
    say(f"rows changed {int(d.ch.sum())} of {len(d)}; sum |change| {float((d.b1 - d.base).abs().sum()):.0f} people")
    rows = []
    for (u, k), q in d[d.ch].groupby(["unit", "blk"]):
        q = q.sort_values("minute_of_day")
        lb = np.log(q.base.clip(0.1)); lb = lb - lb.mean()
        lB = np.log(q.b1.clip(0.1)); lB = lB - lB.mean()
        rows.append(dict(unit=u, blk=int(k), start=int(q.minute_of_day.min()), prayer=q.prayer.iloc[0],
                         from_adhan=round(float(q.m.min()), 1), n=len(q), mean_abs_logchg=round(float(q.lr.abs().mean()), 3),
                         sum_abs_chg=round(float((q.b1 - q.base).abs().sum()), 1),
                         corr_shapes=round(float(np.corrcoef(lb, lB)[0, 1]), 2)))
    say(pd.DataFrame(rows).to_string(index=False))


def b1bench(say):
    B = E.benches()
    q0 = E.sel(B["J"], "hidden", "Fri")
    q0["B1"] = E.b1_pred(q0)
    den = np.abs(q0.y - q0.ref_score).sum()
    q = q0[q0.day == "2026-09-11"].copy()
    q["dd"] = np.abs(q.y - q.B1) - np.abs(q.y - q.LV)
    q["prayer"], q["m"] = phase("2026-09-11", q.minute_of_day.values)
    g = q.groupby(["blk", "unit"]).agg(start=("minute_of_day", "min"), prayer=("prayer", "first"), n=("dd", "size"),
                                       contrib=("dd", "sum"))
    g["contrib"] = g.contrib / den
    g = g[g.contrib.abs() > 1e-6]
    say("\n## B1 on its bench (HJ-Fri, Sep 11 <- Sep 12, 5 jitters pooled): contribution to the ratio change")
    say(g.round(4).to_string())
    say(f"by camera: {g.groupby(level=1).contrib.sum().round(4).to_dict()}; total {g.contrib.sum():+.4f}")
    q["jit"] = q.recording.str.extract(r"@Fri([+-]\d+)?$")[0].fillna("0")
    say("per jitter: " + str(q.groupby("jit").apply(lambda z: round(z.dd.sum() / np.abs(z.y - z.ref_score).sum(), 4)).to_dict()))


def base_rec(s):
    return s.str.replace(r"@.*$", "", regex=True).str.replace(r"[+-]\d+$", "", regex=True).str.replace(
        r"#[SF]\+\d+$", "", regex=True)


def breakdown(say, name, d, a, b, keyf, w=None):
    d = d.reset_index(drop=True)
    w = np.ones(len(d)) if w is None else np.asarray(w, float)
    den = np.sum(w * np.abs(d.y - d.ref_score))
    dd = w * (np.abs(d.y - d[a]) - np.abs(d.y - d[b]))
    tot = dd.sum() / den
    own = {dy: float(np.sum(dd[d.day.values == dy]) / np.sum((w * np.abs(d.y - d.ref_score))[d.day.values == dy]))
           for dy in np.unique(d.day.values)}
    pe = pd.Series(dd).groupby(pd.Series(keyf(d)).values).sum() / den
    pe = pe[pe.abs() > 1e-9].sort_values()
    say(f"{name:34s} total {tot:+.4f} | own-day " + ", ".join(f"{k[5:]} {v:+.3f}" for k, v in own.items())
        + f" | events {int((pe < 0).sum())}/{len(pe)} better, without best 2 {tot - pe.iloc[:2].sum():+.4f}")


def days(say):
    hid = lambda d: (base_rec(d.recording) + "|" + d.unit + "|" + d.blk.astype(int).astype(str)).values  # noqa: E731

    def cyc(d):
        rank = d.groupby("recording").cycle.rank(method="dense").astype(int).astype(str)
        return (base_rec(d.recording) + "|" + rank).values
    say("\n## Own-day and per-event breakdown (negative = better)")
    B = E.benches()
    for bn, lay, lab in (("J", "Fri", "HJ-Fri B/G"), ("T", "Sat", "HT-BG19 B/G"), ("J", "Sat", "HJ-Sat D"),
                         ("T", "Fri", "HT-D18 D")):
        q = E.sel(B[bn], "hidden", lay)
        q["B1"] = E.b1_pred(q)
        for a, b in (("B1", "LV"), ("LV", "H6"), ("H6", "v2")):
            breakdown(say, f"{a} vs {b} {lab}", q, a, b, hid)
    V = RB.views(pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl")))
    for bname in ("J-Fri", "FBR+-Fri", "T-Fri", "J-Sat", "FBR+-Sat", "T-Sat"):
        d, w = V[bname]
        for c in ("COMB", "PP", "SS-G"):
            breakdown(say, f"{c} vs v2 {bname}", d, c, "v2", cyc, w)
    HP = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl"))["B"]
    for bn in ("J", "T", "D"):
        for lay in ("Fri", "Sat"):
            q = HP[bn][(HP[bn].layout == lay) & HP[bn].unit.isin(ev.SCORED_UNITS)]
            if len(q):
                breakdown(say, f"AFR vs v2 HF {bn}-{lay}", q, "AFR", "v2", cyc)
    M = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r14_ideas.pkl"))
    for bn in ("TX", "TC", "T", "J"):
        d = M[bn][np.isfinite(M[bn].CDH) & np.isfinite(M[bn].M4)]
        for lay in ("Fri", "Sat"):
            q = d[d.layout == lay]
            if len(q):
                key = (lambda q: (base_rec(q.recording) + "|" + q.cluster.astype(str)).values) if "cluster" in q else cyc
                breakdown(say, f"CDH vs M4 {bn}-{lay}", q, "CDH", "M4", key)
    say("\nJumu'ah level, round 14 table D3 (log levels; comb = the file's level):")
    say(pd.read_pickle(os.path.join(ev.CACHE_DIR, "r14_jumua.pkl"))["D3"].round(3).to_string())


def ph_one(T, S_, truth, w=0.5):
    Vt, Vs = T.values, S_.values
    St, Ss = H.centered(Vt), H.centered(Vs)
    dh = ev.prayer_times(T.day)["dhuhr"]
    rows = []
    for X in ANCH:
        jx = ev.UI[X]
        if not (np.isfinite(Vt[:, jx]).any() and np.isfinite(Vs[:, jx]).any()):
            continue
        Ys = [y for y in ANCH if y != X and np.isfinite(Vt[:, ev.UI[y]]).any() and np.isfinite(Vs[:, ev.UI[y]]).any()]
        for b in ev.released_blocks(T):
            if b[0] < dh + 80:
                continue
            t = b[np.isfinite(truth[b, jx])]
            if len(t) < 8:
                continue
            tp = np.rint(ev.prayer_warp(T.day, S_.day, t)).astype(int).clip(0, 1439)
            with np.errstate(all="ignore"):
                la = np.nanmean(np.log(np.clip(np.column_stack([St[t, ev.UI[y]] for y in Ys]), 0.1, None)), 1)
                rp = np.nanmean(np.column_stack([np.log(np.clip(Ss[tp, jx], .1, None)) - np.log(np.clip(Ss[tp, ev.UI[y]], .1, None))
                                                 for y in Ys]), 1)
            ok = np.isfinite(la) & np.isfinite(rp)
            if ok.sum() < 8:
                continue
            t, la, rp = t[ok], la[ok], rp[ok]
            y = truth[t, jx]

            def mae(shape):
                p = np.exp(shape - shape.mean())
                p = p * y.sum() / p.sum()
                return np.abs(p - y).sum()
            yc = np.log(np.clip(y, .5, None))
            rows.append(dict(X=X, e0=mae(la), e1=mae(la + w * (rp - rp.mean())),
                             corr=np.corrcoef(rp - rp.mean(), (yc - yc.mean()) - (la - la.mean()))[0, 1] if np.std(rp) > 0 else np.nan))
    return pd.DataFrame(rows)


def ph(say):
    full, rel, _ = ev.load_data()
    v11, _ = ev.transplant(full["20260911_1100"], "Fri", "prayer", 0)
    v12, _ = ev.transplant(full["20260912_1100"], "Sat", "prayer", 0)
    F18, S19 = rel[ev.LAYOUTS["Fri"]], rel[ev.LAYOUTS["Sat"]]
    t11, t12 = full["20260911_1100"].values, full["20260912_1100"].values
    say("\n## PH: pseudo-hidden shape transfer (A, C, E, F, H; blocks from Dhuhr + 80), shape-only MAE change")
    for lab, T, S_, tr in (("week 1 Fri 11 <- Sat 12", v11, v12, t11), ("week 1 Sat 12 <- Fri 11", v12, v11, t12),
                           ("test week Fri 18 <- Sat 19 (B1's direction)", F18, S19, F18.values),
                           ("test week Sat 19 <- Fri 18", S19, F18, S19.values),
                           ("Fri 18 <- Fri 11 (same weekday, a week earlier)", F18, v11, F18.values),
                           ("Sat 19 <- Sat 12", S19, v12, S19.values),
                           ("Fri 11 <- Fri 18", v11, F18, t11), ("Sat 12 <- Sat 19", v12, S19, t12)):
        D = ph_one(T, S_, tr)
        say(f"  {lab:48s} blocks {len(D):3d}  change {(D.e1.sum() - D.e0.sum()) / D.e0.sum():+.4f}  better "
            f"{int((D.e1 < D.e0).sum())}/{len(D)}  median corr {D['corr'].median():+.2f}")
    f11, f12 = full["20260911_1100"], full["20260912_1100"]
    say("  control (added after the first PH table): the source is the FULLY observed training day, no block edges")
    for lab, T, S_, tr in (("Fri 11 <- Sat 12 (full)", v11, f12, t11), ("Sat 12 <- Fri 11 (full)", v12, f11, t12),
                           ("Fri 18 <- Fri 11 (full, same weekday)", F18, f11, F18.values),
                           ("Sat 19 <- Sat 12 (full, same weekday)", S19, f12, S19.values),
                           ("Fri 18 <- Sat 12 (full, other weekday)", F18, f12, F18.values),
                           ("Sat 19 <- Fri 11 (full, other weekday)", S19, f11, S19.values)):
        D = ph_one(T, S_, tr)
        say(f"  {lab:48s} blocks {len(D):3d}  change {(D.e1.sum() - D.e0.sum()) / D.e0.sum():+.4f}  better "
            f"{int((D.e1 < D.e0).sum())}/{len(D)}  median corr {D['corr'].median():+.2f}")


def main():
    lines = []
    say = C.say_to(lines)
    b1real(say)
    b1bench(say)
    days(say)
    ph(say)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
