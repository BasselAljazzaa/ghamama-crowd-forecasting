"""Round 18 Task C (reports/round_18_designs.md, section 3): the per-kind Saturday table.

estimate(kind) = Saturday bench(kind) + correction(kind)
  forecast       T-Sat + c_F, c_F = -0.026 (range -0.059 .. 0)                                   [round 13]
  missing        T-Sat of the method + its own board - T-Fri gap (CDH -0.033, M4 -0.025, group +0.074), range -0.017 .. +0.033
  hidden         J-Sat + lambda c_H,  c_H  = 0.769 - r_HF                                         [probe 1]
  hidden-future  J-Sat + lambda c_HF, c_HF = r_HF - 0.983                                         [probe 1]
  r_HF = 1 - 4 (s1 - 0.734) (probe 1); placeholder s1 = 0.8115 (my 0.87 / 0.69 split).
Overall = mean of the four; low / high = forecast and missing at their range ends and one common lambda = 1 / 0 (round 13);
also the extremes with separate lambdas for hidden and hidden-future.

    python methods/r18_table.py [s1]

Output: reports/figures/round18_table.txt, cache/r18_table.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods.r14_common import ev, say_to  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round18_table.txt")
S1_PLACEHOLDER = 0.8115
F_FRI, M_FRI, HH_FRI, SAFE_PUB = 0.724, 0.652, 1.560, 0.734
C_F = (-0.026, -0.059, 0.0)
C_M = {"CDH": -0.033, "M4": -0.025, "group": 0.074}
M_FRI_OF = {"CDH": 0.652, "M4": 0.660, "group": 0.740}
LEVELS = (0.97, 1.00, 1.03, 1.07, 1.10)
SAFE_D = 0.967             # the safe file's Saturday D hidden level / v2 (round 17)


def cache(n):
    return pd.read_pickle(os.path.join(ev.CACHE_DIR, n))


def ratio(q, p):
    return float(np.abs(q.y - p).sum() / np.abs(q.y - ev._ref_col(q)).sum())


def corrections(s1):
    r_hf = 1 - 4 * (s1 - SAFE_PUB)
    r_h = HH_FRI - r_hf
    return dict(r_hf=r_hf, r_h=r_h, c_h=(r_h + 0.004) - 0.795, c_hf=(r_hf + 0.060) - 1.043)


def est(bench, c, lo_hi):
    """(central, low, high) of one kind."""
    return bench + c[0], bench + lo_hi[0], bench + lo_hi[1]


def row(name, fc, ms, cm, hid, hf, cc):
    """Per-kind (central, low, high) and the overall with a common lambda and with separate lambdas."""
    k = {}
    k["forecast"] = (fc + C_F[0], fc + C_F[1], fc + C_F[2])
    k["missing"] = (ms + cm, ms + cm - 0.017, ms + cm + 0.033)
    ch, chf = cc["c_h"], cc["c_hf"]
    k["hidden"] = (hid + 0.5 * ch, hid + min(0, ch), hid + max(0, ch))
    k["hidden-future"] = (hf + 0.5 * chf, hf + min(0, chf), hf + max(0, chf))
    central = np.mean([v[0] for v in k.values()])
    fm_lo = k["forecast"][1] + k["missing"][1]
    fm_hi = k["forecast"][2] + k["missing"][2]
    common = sorted([(fm_lo + hid + hf + ch + chf) / 4, (fm_hi + hid + hf) / 4,
                     (fm_lo + hid + hf) / 4, (fm_hi + hid + hf + ch + chf) / 4])
    low_c = (fm_lo + hid + hf + min(0, ch + chf)) / 4
    high_c = (fm_hi + hid + hf + max(0, ch + chf)) / 4
    low_s = (fm_lo + k["hidden"][1] + k["hidden-future"][1]) / 4
    high_s = (fm_hi + k["hidden"][2] + k["hidden-future"][2]) / 4
    return dict(name=name, kinds=k, central=central, low=low_c, high=high_c, low_sep=low_s, high_sep=high_s,
                bench=(fc + ms + hid + hf) / 4)


def main(s1=None):
    lines = []
    say = say_to(lines)
    placeholder = s1 is None
    s1 = S1_PLACEHOLDER if placeholder else float(s1)
    cc = corrections(s1)
    say(f"# Round 18 Task C: per-kind Saturday table ({'PLACEHOLDER' if placeholder else 'probe 1 public'} s1 = {s1:.4f})")
    say(f"  probe 1: r_HF = 1 - 4 (s1 - 0.734) = {cc['r_hf']:.3f}; r_H = 1.560 - r_HF = {cc['r_h']:.3f}")
    say(f"  corrections: c_H = r_H + 0.004 - 0.795 = {cc['c_h']:+.3f}; c_HF = r_HF + 0.060 - 1.043 = {cc['c_hf']:+.3f}; "
        f"sum {cc['c_h'] + cc['c_hf']:+.3f} (round 13: -0.213)")

    # ---------------------------------------------------------------- benches
    from methods import r14_files as R14
    from methods import r13_files as R13F
    R = R14.bench(lambda *a: None)
    tS = R["sub_r14_fri_jumua.csv"].table
    Rh = R13F.benches()
    tH = Rh["sub_r13_nocomb_hedge.csv"].table
    v2T = ev.rescore(cache("v2__testweek__fold_full__s0.pkl").holes)
    gT = ev.rescore(cache("miss_group__testweek__fold_full__s0.pkl").holes)
    MS = cache("r9_parts.pkl")["MS"]["T"].set_index("id")
    qm = v2T[(v2T.kind == "missing") & (v2T.layout == "Sat")]
    g = gT.set_index("id").pred
    miss = {"CDH": ratio(qm, MS["M-CDH"].reindex(qm.id).values),
            "M4": ratio(qm, 0.5 * qm.pred.values + 0.5 * g.reindex(qm.id).values),
            "group": ratio(qm, g.reindex(qm.id).values), "v2": ratio(qm, qm.pred.values)}
    say(f"  T-Sat missing ratios: " + ", ".join(f"{k} {v:.3f}" for k, v in miss.items())
        + f"  (bench of record for the safe pick: {tS.loc['Sat', 'missing']:.3f})")
    J = cache("r16_bench__both_weeks_jit.pkl")["df"]
    T = cache("r16_bench__testweek.pkl")["df"]
    jh = J[(J.layout == "Sat") & (J.kind == "hidden") & (J.unit == "cam_D")]
    jf = J[(J.layout == "Sat") & (J.kind == "hidden-future") & (J.unit == "cam_D")]
    th = T[(T.layout == "Fri") & (T.kind == "hidden") & (T.unit == "cam_D")]
    tf = T[(T.layout == "Fri") & (T.kind == "hidden-future") & (T.unit == "cam_D")]
    say(f"  check: J-Sat D hidden with LV {ratio(jh, jh.LV):.3f} (record {tS.loc['Sat', 'hidden']:.3f}); "
        f"J-Sat D hidden-future v2 {ratio(jf, jf.v2):.3f} (record {tS.loc['Sat', 'hidden-future']:.3f})")
    # the real hedge's hidden-future factor (causal per cycle), as a mean over the Saturday D rows
    from methods import compose as C
    hz = pd.read_csv(os.path.join(C.SUB_DIR, "sub_r13_nocomb_hedge.csv")).set_index("id").people
    sf = pd.read_csv(os.path.join(C.SUB_DIR, "sub_r14_fri_jumua.csv")).set_index("id").people
    ho = C.holes()
    ids_hf = ho.id[(ho.recording == C.SAT) & (ho.kind == "hidden-future")].values
    ids_h = ho.id[(ho.recording == C.SAT) & (ho.kind == "hidden")].values
    m_hf = float(hz.reindex(ids_hf).sum() / sf.reindex(ids_hf).sum())
    m_h = float(hz.reindex(ids_h).sum() / sf.reindex(ids_h).sum())
    say(f"  real Saturday D: hedge / safe = {m_h:.4f} (hidden), {m_hf:.4f} (hidden-future, causal per-cycle factor, mean)")

    fc = tS.loc["Sat", "forecast"]
    rows = []
    rows.append(row("safe  sub_r14_fri_jumua", fc, miss["CDH"], C_M["CDH"], tS.loc["Sat", "hidden"], tS.loc["Sat", "hidden-future"], cc))
    rows.append(row("hedge sub_r13_nocomb_hedge (recipe replay, of record)", fc, miss["CDH"], C_M["CDH"],
                    tH.loc["Sat", "hidden"], tH.loc["Sat", "hidden-future"], cc))
    rows.append(row("hedge, its fixed real factors on the bench", fc, miss["CDH"], C_M["CDH"],
                    ratio(jh, jh.LV * m_h), ratio(jf, jf.v2 * m_hf), cc))
    for mname in ("M4", "group"):
        rows.append(row(f"missing {mname} on Saturday (else safe)", fc, miss[mname], C_M[mname],
                        tS.loc["Sat", "hidden"], tS.loc["Sat", "hidden-future"], cc))
    tw = {}
    for L in LEVELS:
        f = L / SAFE_D
        rows.append(row(f"D level v2 x {L:.2f} (hidden safe x {f:.3f}, HF v2 x {L:.2f})", fc, miss["CDH"], C_M["CDH"],
                        ratio(jh, jh.LV * f), ratio(jf, jf.v2 * L), cc))
        tw[L] = (ratio(th, th.LV * f), ratio(tf, tf.v2 * L))
    tw["safe"] = (ratio(th, th.LV), ratio(tf, tf.v2))
    tw["hedge"] = (ratio(th, th.LV * m_h), ratio(tf, tf.v2 * m_hf))

    # ---------------------------------------------------------------- print
    say("\n## Friday (board, safe pick) per kind")
    say(f"  forecast {F_FRI:.3f} | missing {M_FRI:.3f} (M4 {M_FRI_OF['M4']:.3f}, group {M_FRI_OF['group']:.3f}) | "
        f"hidden {cc['r_h']:.3f} | hidden-future {cc['r_hf']:.3f} | score {SAFE_PUB:.3f}   (hidden, HF from probe 1)")
    say("\n## Saturday estimates per kind: central (low .. high); overall with one common lambda; [separate lambdas]")
    for r in rows:
        k = r["kinds"]
        say(f"\n  {r['name']}")
        say("    " + " | ".join(f"{kk[:6]} {v[0]:.3f} ({v[1]:.3f}..{v[2]:.3f})" for kk, v in k.items()))
        say(f"    bench {r['bench']:.4f} -> overall {r['central']:.3f} ({r['low']:.3f}..{r['high']:.3f}) "
            f"[{r['low_sep']:.3f}..{r['high_sep']:.3f}]")
        weakest = max(k, key=lambda x: k[x][0])
        widest = max(k, key=lambda x: k[x][2] - k[x][1])
        say(f"    weakest kind: {weakest} ({k[weakest][0]:.3f}); widest range: {widest} ({k[widest][2] - k[widest][1]:.3f})")
    say("\n## Test-week D readings (Friday 18, D hidden; the bench of record cannot see the test week's growth)")
    say("   level                       HT-D18 hidden   T-Fri hidden-future   change vs safe (score = (dH + dHF) / 4)")
    b = tw["safe"]
    for L in ("safe", "hedge") + LEVELS:
        a = tw[L]
        lab = L if isinstance(L, str) else f"v2 x {L:.2f}"
        say(f"   {lab:26s}  {a[0]:.3f}           {a[1]:.3f}                 {((a[0] - b[0]) + (a[1] - b[1])) / 4:+.4f}")
    pd.to_pickle(dict(s1=s1, cc=cc, rows=rows, tw=tw, miss=miss, m_h=m_h, m_hf=m_hf),
                 os.path.join(ev.CACHE_DIR, "r18_table.pkl"))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
