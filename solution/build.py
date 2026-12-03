"""
Rebuild the two selected submissions of our team from data/train.csv and data/test.csv only.

    python build.py            build output/sub_r46_pick1_final.csv (first pick) and output/sub_r46_pick2_final.csv (second pick)
    python build.py --check    the same, then compare both with expected/ byte for byte
    python build.py --audit    the same, plus the causality audits of every part that predicts forecast or hidden-future holes

Steps (each computed from scratch; nothing is read from an earlier run):
  1. v2 (reference/v2 through baselines.V2Algorithm): all 4,457 holes; its 3-decimal file is v2's part of both files.
  2. the `prayer` hidden family (methods/hidden.py) -> H6 = 0.5 prayer + 0.5 v2 on hidden holes.
  3. group missing (methods/missing.py) -> CDH missing.
  4. LV-CL block level on every hidden camera (methods/r10_level.py) -> H6LVALL.
  5. AFR on the Friday B/G hidden-future holes (methods/afr.py), from v2's forecasts at the same `now`.
  6. the Friday B factor (round 5, methods/growth.py L1) and the Jumu'ah-window factors (round 14, methods/r13b_ratio.py),
     recomputed and checked against the 4-decimal constants in methods/compose_final.py.
  7. the fresh model (fresh/build.py, run as a separate Python process because its module names collide with
     reference/v2's) -> fresh/pred_fresh.csv; then the Saturday missing mix and the Saturday D hidden shape mix.
  8. compose the two files (methods/compose_final.py), including the Saturday D level hedge of the second pick.
sample_submission.csv is never read (the build works without it in data/).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

try:                                   # folder names may hold non-Latin characters
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
PKG = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MADINAH_DATA", os.path.join(PKG, "data"))   # reference/v2 reads its data folder from here
sys.path.insert(0, PKG)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import evaluation as ev  # noqa: E402
from methods import compose_final as C  # noqa: E402

OUT_DIR = os.path.join(PKG, "output")
EXP_DIR = os.path.join(PKG, "expected")
T0 = time.time()


def step(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def need_data():
    for f in ("train.csv", "test.csv"):
        p = os.path.join(ev.DATA_DIR, f)
        if not os.path.exists(p):
            sys.exit(f"missing {p}: copy the competition's train.csv and test.csv into {ev.DATA_DIR}")


def build(audit=False):
    from baselines import V2Algorithm
    from methods import hidden as H
    from methods import missing as M
    from methods import growth as G
    from methods import r13b_ratio as SR
    from methods import afr as AF

    os.makedirs(C.WORK_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    step("loading data/train.csv and data/test.csv (references from released rows only)")
    full, rel, holes = ev.load_data()

    step("1. v2: fitting and predicting all holes")
    v2u = ev.make_submission(lambda s: V2Algorithm(s)).set_index("id").people          # unrounded
    v2f = pd.DataFrame({"id": v2u.index, "people": v2u.round(3).values})
    v2f.to_csv(os.path.join(C.WORK_DIR, "submission_v2.csv"), index=False, lineterminator="\n")
    C.register("v2", C._v2)
    v2 = C.source("v2")

    step("2. the prayer hidden family (H6 = 0.5 prayer + 0.5 v2)")
    pr = ev.make_submission(lambda s: H.HiddenAlgorithm(s, hidden="prayer", partner_fc=False)).set_index("id").people
    C.register("H6", lambda: C.h6_from(pr))

    step("3. group missing (CDH = 50/50 v2 + group; v2 alone on C/D/H where group is the straight line)")
    grp = ev.make_submission(lambda s: M.MissingAlgorithm("group", seed=s)).set_index("id").people
    C.register("miss:group", lambda: grp.reindex(holes.id[holes.kind == "missing"].values))
    C.register("miss:CDH", C._m_cdh)

    step("4. LV-CL block level on every hidden camera")
    C.register("H6LVALL", C._h6_lv_all)
    C.source("H6LVALL")

    step("5. AFR on the Friday B/G hidden-future rows")
    fh = holes[(holes.recording == C.FRI) & (holes.kind == "forecast") & holes.unit.isin(ev.SCORED_UNITS)]
    fc = fh[["id", "recording", "now_minute_of_day", "unit", "horizon"]].assign(v2=v2u.reindex(fh.id).values)
    A = AF.afr_table(fc, v2)
    C.register("hf:AFRFRI", lambda: C.hf_afr_fri_from(A))

    step("6a. Friday B factor (round 5: L1 level factor of Friday cam_B against v2)")
    log = []
    ev.make_submission(lambda s: G.GrowthHidden(dict(v2), hidden="L1", hf="base", log=log))
    lg = pd.DataFrame(log)
    fB = float(lg[(lg.rec == C.FRI) & (lg.unit == "cam_B")].L.iloc[0])
    print(f"      recomputed {fB:.5f} -> {round(fB, 4)} (constant {C.FRI_B_FACTOR})")
    assert round(fB, 4) == C.FRI_B_FACTOR, "Friday B factor does not match the constant"

    step("6b. Jumu'ah-window factors (round 14: SR level of Friday B/G in Dhuhr -90..+90, variant S1, lambda 0.49)")
    base = C.compose(C.BASE_FOR_JUMUA)
    for u, const in (("cam_B", C.JUMUA_B_FACTOR), ("cam_G", C.JUMUA_G_FACTOR)):
        hu = holes[(holes.recording == C.FRI) & (holes.kind == "hidden") & (holes.unit == u)]
        w = SR.window_of(SR.FRI_D, hu.minute_of_day.values)
        ids = hu.id.values[w == 0]
        L = SR.real_levels(u, "Fri", {"W-D": hu.minute_of_day.values[w == 0].astype(int)}).set_index("w")
        k = float(np.exp(0.49 * (L.loc["W-D", "S1"] - np.log(base.loc[ids].mean()))))
        print(f"      {u}: recomputed {k:.6f} -> {round(k, 4)} (constant {const})")
        assert round(k, 4) == const, f"Jumu'ah factor of {u} does not match the constant"

    step("7. the fresh model (fresh/build.py in a separate process), then the two mixes")
    cmd = [sys.executable, "-I", os.path.join(PKG, "fresh", "build.py")] + ([] if audit else ["--no-audit"])
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run(cmd, cwd=PKG, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    for ln in r.stdout.splitlines():
        print("      | " + ln)
    if r.returncode != 0:
        sys.exit("fresh/build.py failed:\n" + r.stderr[-2000:])
    C.register("FRESH20", C._fresh20)
    C.register("miss:X22S", C._r22_missing_mix(C.SAT))
    C.register("H21SD", C._r21_shape_mix(C.SAT, ("cam_D",)))
    fr = C.source("FRESH20")
    print(f"      fresh/pred_fresh.csv: {len(fr)} rows")

    step("7c. F1: Saturday forecast = v2 x exp(g x S3) (methods/flow_f1.py) for each pick, and its causality audit")
    from methods import flow_f1 as F1M
    for nm, kw in C._f1_kws().items():
        f1 = C.source(nm)
        d_f1 = F1M.audit(C.source("v2"), [C.SAT], **kw)
        print(f"      {nm}: F1 rows changed vs v2: {int(((f1 - C.source('v2')).abs() > 1e-9).sum())}; audit (rows after now "
              f"replaced by random values): max |change| {d_f1:.2e}")
        assert d_f1 == 0.0
    if C.HFG_USED:
        import numpy as _np
        full_, rel_, h_ = C.ev.load_data()
        g_ = h_[(h_.recording == C.SAT) & (h_.kind == "hidden-future") & (h_.unit == "cam_D")].reset_index(drop=True)
        base_ = C._hfg_factor(rel_[C.SAT], g_)
        rng_ = _np.random.default_rng(7)
        worst_ = 0.0
        for now_ in sorted(g_.now_minute_of_day.unique().astype(int)):
            V_ = rel_[C.SAT].values.copy()
            V_[now_ + 1:] = rng_.uniform(0, 500, V_[now_ + 1:].shape)
            alt_ = C._hfg_factor(C.ev.Recording(C.SAT, rel_[C.SAT].day, rel_[C.SAT].weekday, V_), g_)
            m_ = (g_.now_minute_of_day == now_).values
            worst_ = max(worst_, float(_np.abs(alt_[m_] - base_[m_]).max()))
        print(f"      HF-g factor audit (Saturday rows after now replaced by random values): max |change| {worst_:.2e}")
        assert worst_ == 0.0
    if C.HFOG_USED:
        import dataclasses as _dc
        from methods import hfog as HG
        for name_, spec_ in C.SPECS.items():
            pre_ = _dc.replace(spec_, adjustments=tuple(a for a in spec_.adjustments if not isinstance(a, HG.HFOG)))
            n_, w_, s_ = HG.audit(C.compose(pre_), HG.DAYS and "2026-09-19", "cam_D")
            print(f"      HF-OG audit {name_}: {n_} Saturday D hidden-future rows; target-day cells after now -> U(0, 500), "
                  f"later cycles' values -> U(0, 100): max |change| {w_:.2e} (other test day scaled at random: {s_:.2f}, declared input)")
            assert w_ == 0.0
    step("8. composing the two files")
    paths = {}
    for name, spec in C.SPECS.items():
        s = C.compose(spec)
        p = os.path.join(OUT_DIR, name)
        with open(p, "wb") as f:
            f.write(C.to_csv_bytes(s))
        paths[name] = p
        print(f"      wrote output/{name}")

    if audit:
        audits(fc, AF, V2Algorithm)
    return paths


def audits(fc, AF, V2Algorithm):
    step("AUDIT a. v2 on the real test: every value after `now` scrambled (x U(0.2, 5), 10% removed), and the full view")
    a = ev.scramble_audit(lambda s: V2Algorithm(s), real=True)
    print(a.to_string(index=False))
    assert a.max_change_scrambled.max() == 0 and a.max_change_full_view.max() == 0
    step("AUDIT b. AFR with Saturday 19 replaced by noise and every Friday 18 value scrambled")
    x, xs = AF.afr_friday(fc), AF.afr_friday(fc, scramble=True)
    d = float(np.nanmax(np.abs(x.values - xs.values)))
    print(f"      max |change| {d:.2e}; same coverage {bool((np.isfinite(x.values) == np.isfinite(xs.values)).all())}")
    assert d < 1e-9
    print("      (AUDIT d, the fresh model: every row after `now` and every later day scrambled; printed in step 7 above."
          " The two selected files use the fresh model for missing and hidden rows only.)")
    step("AUDIT c. Saturday D causal growth hedge: Saturday rows after `now` scrambled (x U(0.2, 5), 10% removed) or left in")
    rng = np.random.default_rng(0)
    hedge = C.ADJ_SAT_D_CAUSAL[1]

    def scrambled(Vs, now):
        V = Vs.copy()
        tail = V[now + 1:]
        tail *= rng.uniform(0.2, 5, tail.shape)
        tail[rng.random(tail.shape) < 0.1] = np.nan
        V[now + 1:] = tail
        return V

    def untruncated(Vs, now):
        return Vs.copy()

    f0 = hedge.factors()
    da = max(abs(f0[k] - v) for k, v in hedge.factors(view_fn=scrambled).items())
    db = max(abs(f0[k] - v) for k, v in hedge.factors(view_fn=untruncated).items())
    print(f"      {len(f0)} cycles; max |change of m(now)|: scrambled {da:.2e}, untruncated {db:.2e}")
    assert da == 0 and db == 0


def check(paths):
    ok = True
    for name, p in paths.items():
        a = open(p, "rb").read()
        b = open(os.path.join(EXP_DIR, name), "rb").read()
        same = a == b
        ok &= same
        print(f"   {name}: {len(a)} bytes, identical to expected/{name}: {same}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    need_data()
    sp = os.path.join(ev.DATA_DIR, "sample_submission.csv")
    print(f"sample_submission.csv present in data/: {os.path.exists(sp)} (never read by this build)")
    paths = build(audit=a.audit)
    step("done")
    if a.check:
        sys.exit(0 if check(paths) else 1)
