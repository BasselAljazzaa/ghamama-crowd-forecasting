"""Round 11: build, check and log the probe files (BEFORE upload).

    python methods/r11_files.py [--log]

P1 probe_r11_fm_only.csv   all four kinds from the foundation-model designs (designs section 7)
P2 probe_r11_lvcl_fri.csv  sub_r10_combined + LV-CL's block level on Friday B / G hidden rows

For each file: validation, rows changed against its twin, Saturday rows identical where they must be,
bench prediction with the CORRECTED (round 11) references, design "recommended" as rounds 6-10
(forecast + missing from the test-week bench T, hidden + hidden-future from J = both_weeks_jit), and
the expected public score. With --log: one row per file appended to submissions/prediction_log.csv
(append only; a file already in the log is not appended again).
Output: reports/figures/round11_files.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import compose as C  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round11_files.txt")
BENCH = os.path.join(ev.CACHE_DIR, "r11_bench.pkl")
_out = []
PUBLIC_R10 = 0.761            # expected public of sub_r10_combined (= sub_r6_safe_m4's 0.761, CDH ~0)
P1_COLS = {}                  # filled by choose_p1()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def read(n):
    return pd.read_csv(os.path.join(C.SUB_DIR, n)).set_index("id").people


def res(h):
    return ev.Result(ev.score_table(h), h, "bench", 0, "fold_full")


def r10_benches():
    """Round 10's bench machinery (methods/r10_files.bench), rescored with the round 11 references."""
    from methods import r10_files as F10
    from methods import r7_files as F7
    R = F10.bench()
    P = F7.bench_parts()
    HJ = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r10_parts.pkl"))["HJ"].set_index("id")
    comb = R["sub_r10_combined.csv"].holes.copy()
    # P2: LV-CL's shape also on the Friday-layout hidden cameras (Saturday D already has it in the
    # combined file), keeping the file's own per-row level against H6
    m = ((comb.kind == "hidden") & (comb.layout == "Fri")).values
    lv, h6 = HJ["LV-CL"].reindex(comb.id[m]).values, HJ["H6"].reindex(comb.id[m]).values
    assert np.isfinite(lv).all() and np.isfinite(h6).all()
    sub = comb[m].copy()
    sub["pred"] = sub.pred.values / h6 * lv
    comb_p2 = comb.copy()
    comb_p2.loc[m, "pred"] = sub.pred.values
    out = {"sub_r10_combined.csv": res(ev.rescore(R["sub_r10_combined.csv"].holes)),
           "probe_r11_lvcl_fri.csv": res(ev.rescore(comb_p2))}
    return out


def choose_p1(B):
    """Designs section 7: per kind, the FM design with the best Saturday bench-of-record ratio."""
    M = B["M"]
    rec = {"forecast": ("D", "Sat"), "missing": ("T", "Sat"), "hidden": ("J", "Sat"), "hidden-future": ("J", "Sat")}
    pref = {"forecast": ("FM0-F", "FM-F", "FT-F"), "missing": ("FM0-M", "FM-M", "FT-M"),
            "hidden": ("FM0-H", "FM-H", "FT-H"), "hidden-future": ("FM-HF", "FT-HF")}
    for kind, (b, lay) in rec.items():
        g = M[b][(M[b].kind == kind) & (M[b].layout == lay)]
        cols = [c for c in g.columns if c.startswith(pref[kind]) and g[c].notna().any()]
        if kind == "hidden":
            cols = [c for c in cols if not c.startswith(("FM-HF", "FT-HF"))]
        r = {}
        for c in cols:
            v = g[c].astype(float).where(np.isfinite(g[c].astype(float)), g.reference)
            r[c] = np.abs(g.y - v).sum() / np.abs(g.y - g.ref_score).sum()
        P1_COLS[kind] = min(r, key=r.get)
        say(f"  P1 {kind:13s}: {b}-{lay} " + ", ".join(f"{c} {x:.3f}" for c, x in sorted(r.items(), key=lambda t: t[1]))
            + f"  -> {P1_COLS[kind]}")


def p1_bench(B):
    """Bench of the FM-only file: design recommended (forecast, missing from T; hidden, HF from J)."""
    M = B["M"]
    parts = []
    for kind, b in (("forecast", "T"), ("missing", "T"), ("hidden", "J"), ("hidden-future", "J")):
        g = M[b][M[b].kind == kind].copy()
        v = g[P1_COLS[kind]].astype(float)
        g["pred"] = v.where(np.isfinite(v), g.reference)
        parts.append(g)
    return res(pd.concat(parts, ignore_index=True))


def main(log=False):
    R = r10_benches()
    B = pd.read_pickle(BENCH) if os.path.exists(BENCH) else None
    files = ["probe_r11_lvcl_fri.csv"]
    if B is not None and "probe_r11_fm_only.csv" in C.SPECS:
        say("# P1 column choice (pre-registered rule)")
        choose_p1(B)
        sp = C.SPECS["probe_r11_fm_only.csv"].parts()
        assert all(sp[k] == f"fm:{v}" for k, v in P1_COLS.items()), (sp, P1_COLS)
        say("  the spec in methods/compose.py uses exactly these columns")
        R["probe_r11_fm_only.csv"] = p1_bench(B)
        files = ["probe_r11_fm_only.csv"] + files
    say("\n# Files")
    base = read("sub_r10_combined.csv")
    h = C.holes().set_index("id")
    sat = h.index[h.recording == C.SAT]
    for n in files:
        s = read(n)
        C.validate(s)
        rebuilt = C.to_csv_bytes(C.compose(C.SPECS[n])) == open(os.path.join(C.SUB_DIR, n), "rb").read()
        say(f"{n}: {C.SPECS[n].purpose}")
        say(f"  rebuilt byte for byte: {rebuilt}")
        ch = C.changed_rows(s, base)
        say("  rows changed vs sub_r10_combined: " + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}" for k, v in ch.items()))
        say(f"  Saturday rows identical to sub_r10_combined: {bool((s.reindex(sat) == base.reindex(sat)).all())}")
    say("\n# Bench predictions (corrected references; design recommended): score Fri / Sat / All | per kind Fri / Sat")
    for n, r in R.items():
        t = r.table
        say(f"{n:26s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            + " ".join(f"{k[:6]} {t.loc['Fri', k]:.3f}/{t.loc['Sat', k]:.3f}" for k in ev.KINDS))
    t0 = R["sub_r10_combined.csv"].table
    say("\n# Expected public score = 0.761 + (bench Friday score - bench Friday score of sub_r10_combined)")
    for n in files:
        d = R[n].table.loc["Fri", "score"] - t0.loc["Fri", "score"]
        say(f"  {n}: Friday bench change {d:+.4f} -> expected public about {PUBLIC_R10 + d:.3f}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out) + "\n")
    if log:
        notes = {
            "probe_r11_fm_only.csv": "ROUND 11 PROBE P1 (diagnostic, never a final pick): every kind from our foundation-"
                                     "model (Chronos-2) designs, per kind the best on the Saturday bench of record: "
                                     + ", ".join(f"{k} {v}" for k, v in P1_COLS.items())
                                     + "; no v2/H6/M4, no Friday B factor. Direct comparison with the host's Foundation "
                                       "Models Benchmark (0.714). Bench uses the round 11 corrected references; logged "
                                       "BEFORE upload",
            "probe_r11_lvcl_fri.csv": "ROUND 11 PROBE P2: sub_r10_combined + LV-CL block level on Friday cam_B/cam_G hidden "
                                      "rows (day level kept); Saturday rows identical; (score - public of sub_r10_combined) "
                                      "x 4 = Friday hidden change. Bench uses the round 11 corrected references; logged "
                                      "BEFORE upload",
        }
        done = set(pd.read_csv(ev.LOG_PATH).file)
        for n in files:
            if n in done:
                say(f"  {n} already in the log: not appended again")
                continue
            ev.log_prediction(n, R[n], note=notes[n])
            say(f"  logged {n}")


if __name__ == "__main__":
    main("--log" in sys.argv)
