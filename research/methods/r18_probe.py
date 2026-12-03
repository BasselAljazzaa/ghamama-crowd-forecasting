"""Round 18 probe 1 (reports/round_18_designs.md, section 1): probe_r18_fri_hfref.csv.

    python methods/r18_probe.py check    bench check, audits, file checks, bench prediction (no log)
    python methods/r18_probe.py log      the same + append the bench prediction to prediction_log.csv (BEFORE upload)

The probe = sub_r14_fri_jumua.csv with the Friday hidden-future rows replaced by the board's hidden-future reference
(compose source hf:REFFRI). Checks:
  1. the predictor (HFRef, the host's recipe through the harness interface) equals ref_score on every bench hidden-future hole
     -> ratio exactly 1.000 on the Friday layout (and with 3-decimal rounding);
  2. scramble audits (real test and test-week folds): rows after `now` do not matter;
  3. HFRef on the real fold equals the compose source on all 322 Friday rows;
  4. the file: validated, rebuilt byte for byte, only the 322 Friday hidden-future rows differ from the safe pick,
     Saturday rows identical, rebuilt with sample_submission.csv unreadable.
Output: reports/figures/round18_probe.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods.r14_common import ev, say_to  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round18_probe.txt")
NAME = "probe_r18_fri_hfref.csv"
BASE = "sub_r14_fri_jumua.csv"
NOTE = ("ROUND 18 PROBE 1 (never a final pick): sub_r14_fri_jumua (0.734) with the 322 Friday cam_B/cam_G hidden-future rows = "
        "the board's hidden-future reference (host fallback recipe at `now`, our code, released cells at `now` + train.csv scales; "
        "sample not read). Friday HF ratio = 1 by definition; Saturday rows identical. r_HF (safe pick, Friday) = 1 - 4 (score - "
        "0.734) +-0.004; r_H = 1.560 - r_HF. Expected public about 0.812 with my 0.87/0.69 split (bench AFR 0.895 would give "
        "0.760); range 0.75-0.83. Logged BEFORE upload")


class HFRef:
    """The board's hidden-future reference as an algorithm: fallback ranking per hidden camera fitted on the fold's full days;
    a hidden-future hole gets scale x the first ranked camera released at `now` in the (truncated) view. Other kinds: the
    released-only reference (not used by the probe)."""

    def __init__(self, seed=0):
        self.rk = None

    def fit(self, train):
        recs = list(train.full.values())
        self.rk = {u: ev.fit_hidden_ranking(recs, u, ev.UNITS) for u in ev.HIDDEN_PLACES}

    def predict(self, rec, holes):
        V = rec.values
        out = holes.reference.astype(float).values.copy()
        for i, x in enumerate(holes.itertuples(index=False)):
            if x.kind == "hidden-future":
                out[i] = ev.fallback_value(V, int(x.now_minute_of_day), self.rk[x.unit])
        return out


def bench_check(say):
    rows = []
    for design in ("both_weeks_jit", "testweek"):
        folds = ev.build_folds(design)
        for fold in folds:
            algo = HFRef()
            algo.fit(fold.train)
            for t in fold.targets:
                hf = t.holes.kind.values == "hidden-future"
                if not hf.any():
                    continue
                p = ev.predict_target(algo, t)[hf]
                g = t.holes[hf]
                rows.append(pd.DataFrame({"design": design, "layout": g.layout.values, "unit": g.unit.values,
                                          "y": g.y.values, "ref_score": g.ref_score.values, "pred": p}))
    B = pd.concat(rows, ignore_index=True)
    say("# 1. Bench check: the predictor HFRef vs the board reference ref_score, hidden-future holes")
    for (d, lay), g in B.groupby(["design", "layout"]):
        ok = np.isfinite(g.pred)
        diff = float(np.nanmax(np.abs(g.pred - g.ref_score))) if ok.any() else np.nan
        r = np.abs(g.y - g.pred).sum() / np.abs(g.y - g.ref_score).sum()
        r3 = np.abs(g.y - g.pred.round(3)).sum() / np.abs(g.y - g.ref_score).sum()
        mae = float(np.abs(g.y - g.ref_score).mean())
        say(f"  {d:15s} {lay}: rows {len(g)} (cams {', '.join(sorted(g.unit.unique()))}); no fallback {int((~ok).sum())}; "
            f"max |pred - ref_score| {diff:.2e}; ratio {r:.6f}; with 3-decimal rounding {r3:.6f}; "
            f"reference MAE per row {mae:.2f} -> rounding bound 0.0005/{mae:.2f} = {0.0005 / mae:.5f}")
    return B


def audits(say):
    say("\n# 2. Scramble audits of HFRef (every value after `now` x U(0.2, 5), 10% removed; and the full view)")
    for lab, kw in (("real test", dict(real=True)), ("test-week folds", dict(design="testweek"))):
        a = ev.scramble_audit(lambda s: HFRef(s), **kw)
        say(f"  {lab}: targets {len(a)}, max change scrambled {a.max_change_scrambled.max():.2e}, "
            f"full view {a.max_change_full_view.max():.2e}")
        assert a.max_change_scrambled.max() == 0 and a.max_change_full_view.max() == 0


def real_match(say):
    from methods import compose as C
    fold = ev.real_fold()
    algo = HFRef()
    algo.fit(fold.train)
    t = [x for x in fold.targets if x.view.name == C.FRI][0]
    hf = t.holes.kind.values == "hidden-future"
    p = pd.Series(ev.predict_target(algo, t)[hf], index=t.holes.id.values[hf])
    s = C.source("hf:REFFRI").reindex(p.index)
    rk_same = algo.rk == ev.organizer_rankings(ev.load_data()[0])
    say(f"\n# 3. Real Friday: HFRef (harness, view truncated at `now`) vs compose source hf:REFFRI on {len(p)} rows: "
        f"max |diff| {float(np.abs(p - s).max()):.2e}; rankings equal the host's (organizer_rankings): {rk_same}")
    h = ev.load_data()[2].set_index("id").loc[p.index]
    used = {}
    V = ev.load_data()[1][C.FRI].values
    for i, x in h.iterrows():
        c = next(c for c, _ in algo.rk[x.unit] if np.isfinite(V[int(x.now_minute_of_day), ev.UI[c]]))
        used[(x.unit, c)] = used.get((x.unit, c), 0) + 1
    say("  camera used per hidden camera: " + ", ".join(f"{u[-1]} <- {c[-1]}: {n}" for (u, c), n in sorted(used.items())))
    assert float(np.abs(p - s).max()) < 1e-9 and rk_same


def file_checks(say):
    from methods import compose as C
    path = C.write(NAME)
    say(f"\n# 4. File {NAME}: {C.SPECS[NAME].purpose}")
    s = pd.read_csv(path).set_index("id").people
    base = pd.read_csv(os.path.join(C.SUB_DIR, BASE)).set_index("id").people
    C.validate(s)
    h = C.holes().set_index("id")
    rebuilt = C.to_csv_bytes(C.compose(C.SPECS[NAME])) == open(path, "rb").read()
    ch = C.changed_rows(s, base)
    exact = (s != base.reindex(s.index))
    say(f"  validated; rebuilt byte for byte: {rebuilt}; rows changed vs {BASE}: "
        + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}" for k, v in ch.items())
        + f"; rows with any byte change: {int(exact.sum())}")
    sat = h.index[h.recording == C.SAT]
    say(f"  Saturday rows identical to {BASE}: {bool((s.reindex(sat) == base.reindex(sat)).all())}")
    other = h.index[(h.recording == C.FRI) & (h.kind != "hidden-future")]
    say(f"  Friday forecast / missing / hidden rows identical to {BASE}: {bool((s.reindex(other) == base.reindex(other)).all())}")
    fri_hf = h.index[(h.recording == C.FRI) & (h.kind == "hidden-future")]
    say(f"  the 322 replaced values equal the reference rounded to 3 decimals: "
        f"{bool((s.reindex(fri_hf) == C.source('hf:REFFRI').reindex(fri_hf).round(3)).all())}")
    sp = os.path.join(ev.DATA_DIR, "sample_submission.csv")
    tmp = sp + ".hidden_r18"
    os.rename(sp, tmp)
    try:
        C._cache.clear()
        ok = C.to_csv_bytes(C.compose(C.SPECS[NAME])) == open(path, "rb").read()
    finally:
        os.rename(tmp, sp)
    say(f"  rebuilt byte for byte with sample_submission.csv unreadable: {ok}")
    assert rebuilt and ok and set(ch.index.get_level_values(1)) == {"hidden-future"}


def bench_prediction(say):
    from methods import r14_files as R14
    from methods import r12b_files as R12B
    R = R14.bench(lambda *a: None)
    h = R[BASE].holes.copy()
    m = ((h.kind == "hidden-future") & (h.layout == "Fri")).values
    h.loc[m, "pred"] = ev._ref_col(h[m]).values
    res = R12B.res(h)
    say("\n# 5. Bench prediction (round 11 references; design recommended): score Fri / Sat / All | per kind Fri / Sat")
    for k, r in ((BASE, R[BASE]), (NAME, res)):
        t = r.table
        say(f"  {k:26s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            + " ".join(f"{kk[:6]} {t.loc['Fri', kk]:.3f}/{t.loc['Sat', kk]:.3f}" for kk in ev.KINDS))
    return res


def main(log=False):
    lines = []
    say = say_to(lines)
    bench_check(say)
    audits(say)
    real_match(say)
    file_checks(say)
    res = bench_prediction(say)
    if log:
        done = set(pd.read_csv(ev.LOG_PATH).file)
        if NAME in done:
            say(f"  {NAME} already in the log: not appended again")
        else:
            ev.log_prediction(NAME, res, note=NOTE)
            say(f"  logged {NAME}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(log=(sys.argv[1:] == ["log"]))
