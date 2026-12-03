"""Round 13b: the Friday hidden-future file (reports/round_13b_designs.md, section 5).

    python methods/r13b_files.py afr      recompute AFR on the real Friday from scratch + the causality audits -> cache/r13b_afr_real.pkl
    python methods/r13b_files.py check    file checks and bench prediction (no log)
    python methods/r13b_files.py log      the same + append the bench prediction to prediction_log.csv (BEFORE upload)

sub_r13b_fri_hf.csv = probe_r11_lvcl_fri.csv (0.750) + AFR on the Friday cam_B / cam_G hidden-future rows only.
(sub_r13b_fri.csv was not built: the SR rule's A2 failed, figures/round13b_validate.txt.)
Output: reports/figures/round13b_files.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round13b_files.txt")
AFR_REAL = os.path.join(ev.CACHE_DIR, "r13b_afr_real.pkl")
NEW = ["sub_r13b_fri_hf.csv"]
BASE = "probe_r11_lvcl_fri.csv"
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def geo(a, b):
    a, b = np.clip(np.asarray(a, float), 0.5, None), np.clip(np.asarray(b, float), 0.5, None)
    return np.exp(0.5 * np.log(a) + 0.5 * np.log(b))


def afr_friday(scramble: bool = False) -> pd.Series:
    """AFR_x on the real Friday (cam_B, cam_G hidden-future rows), recomputed with round 13's afr_target.
    scramble=True: Sat 19's released values replaced by noise and every Fri 18 row after each `now` scrambled
    (the values must not change)."""
    from methods import r10_level as LV
    from methods import r13_afr as AF
    full, rel, holes = ev.load_data()
    fold = ev.real_fold()
    t = [x for x in fold.targets if x.view.name == ev.LAYOUTS["Fri"]][0]
    srcs = list(full.values()) + list(rel.values())
    rng = np.random.default_rng(1)
    if scramble:
        sat = rel[ev.LAYOUTS["Sat"]]
        v = sat.values.copy()
        v = np.where(np.isfinite(v), v * rng.uniform(0.2, 5, v.shape), np.nan)
        srcs = [s for s in srcs if s.name != sat.name] + [ev.Recording(sat.name, sat.day, sat.weekday, v)]
    used = [s for s in srcs if LV.hf_sources_ok(s, t.view)]
    assert not any(s.day == ev.load_data()[1][ev.LAYOUTS["Sat"]].day for s in used), "a Saturday source reached Friday"
    assert not any(s.day == t.view.day for s in used), "the target day itself is a source"
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl"))["R"]
    fc = P[(P.kind == "forecast") & P.unit.isin(ev.SCORED_UNITS) & (P.recording == t.view.name)][
        ["recording", "now_minute_of_day", "unit", "horizon", "v2"]]
    if scramble:     # the target view itself: AFR must not read it after `now` (it reads only day / weekday)
        vv = t.view.values.copy()
        vv = np.where(np.isfinite(vv), vv * rng.uniform(0.2, 5, vv.shape), np.nan)
        t = ev.Target(ev.Recording(t.view.name, t.view.day, t.view.weekday, vv), t.truth, t.holes, t.layout, t.sources, t.rankings)
    s = AF.afr_target(t, srcs, fc)
    hf = holes[(holes.recording == ev.LAYOUTS["Fri"]) & (holes.kind == "hidden-future")]
    return s.reindex(hf.id.values)


def run_afr():
    from methods import r13_hf_bench as HB
    _, _, holes = ev.load_data()
    v2 = pd.read_csv(os.path.join(ev.ROOT, "submissions", "submission_v2.csv")).set_index("id").people
    P = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl"))["R"]
    fcr = P[(P.kind == "forecast") & (P.recording == ev.LAYOUTS["Fri"]) & P.unit.isin(ev.SCORED_UNITS)].set_index("id")
    d_fc = float(np.nanmax(np.abs(fcr.v2.round(3) - v2.reindex(fcr.index))))
    say(f"audit (iii): the v2 forecasts AFR reads equal the v2 file's Friday forecast rows: max |diff| {d_fc:.4f} ({len(fcr)} rows)")
    x = afr_friday(False)
    xs = afr_friday(True)
    d_scr = float(np.nanmax(np.abs(x.values - xs.values)))
    same_nan = bool((np.isfinite(x.values) == np.isfinite(xs.values)).all())
    say(f"audit (ii): AFR recomputed with Sat 19 = noise and Fri 18 scrambled: max |diff| {d_scr:.2e}, same coverage {same_nan}")
    say("audit (i): source list asserted free of Sat 19 and of Fri 18 itself (assert in afr_friday)")
    R = pd.read_pickle(HB.PARTS)["R"].set_index("id")
    d_cache = float(np.nanmax(np.abs(R.AFR_x.reindex(x.index).values - x.values)))
    say(f"recomputed AFR_x vs round 13's cached real values: max |diff| {d_cache:.2e}; coverage {np.isfinite(x).sum()}/{len(x)}")
    assert d_scr < 1e-9 and same_nan and d_fc < 5e-4 and d_cache < 1e-9
    vv = v2.reindex(x.index).values
    afr = np.where(np.isfinite(x.values), geo(vv, x.values), vv)
    pd.to_pickle(pd.DataFrame({"id": x.index, "v2": vv, "AFR_x": x.values, "AFR": afr}), AFR_REAL)
    h = holes.set_index("id").loc[x.index]
    for u in ("cam_B", "cam_G"):
        m = (h.unit == u).values
        say(f"   {u}: {m.sum()} rows; mean v2 {vv[m].mean():.2f} -> AFR {afr[m].mean():.2f}  (mean log change {np.mean(np.log(np.clip(afr[m], .5, None) / np.clip(vv[m], .5, None))):+.3f})")


def bench():
    from methods import r11_files as F11
    from methods import r12b_files as R12B
    from methods import r13_hf_bench as HB
    p2 = F11.r10_benches()[BASE].holes
    B = pd.read_pickle(HB.PARTS)["B"]["J"].set_index("id")
    h = p2.copy()
    m = ((h.kind == "hidden-future") & (h.layout == "Fri")).values
    a = B.AFR.reindex(h.id[m]).values
    say(f"bench: Friday-layout hidden-future holes {m.sum()}, with a J-bench AFR value {np.isfinite(a).sum()} (others keep the base value)")
    h.loc[m, "pred"] = np.where(np.isfinite(a), a, h.pred[m].values)
    return {BASE: R12B.res(p2), NEW[0]: R12B.res(h)}


def check(log=False):
    from methods import compose as C
    h = C.holes().set_index("id")
    sat = h.index[h.recording == C.SAT]
    base = pd.read_csv(os.path.join(C.SUB_DIR, BASE)).set_index("id").people
    n = NEW[0]
    s = pd.read_csv(os.path.join(C.SUB_DIR, n)).set_index("id").people
    C.validate(s)
    rebuilt = C.to_csv_bytes(C.compose(C.SPECS[n])) == open(os.path.join(C.SUB_DIR, n), "rb").read()
    ch = C.changed_rows(s, base)
    say(f"{n}: {C.SPECS[n].purpose}")
    say(f"  validated; rebuilt byte for byte: {rebuilt}; rows changed vs {BASE}: "
        + ", ".join(f"{k[0][6:8]} {k[1]} {k[2][-1]} {v}" for k, v in ch.items()))
    say(f"  Saturday rows identical to {BASE}: {bool((s.reindex(sat) == base.reindex(sat)).all())}")
    A = pd.read_pickle(AFR_REAL).set_index("id")
    d = (s - base).abs() > 5e-4
    say(f"  every changed row equals round(AFR, 3): {bool((s[d] - A.AFR.reindex(s[d].index).round(3)).abs().max() < 5e-4)}")
    sp = os.path.join(ev.DATA_DIR, "sample_submission.csv")
    tmp = sp + ".hidden_r13b"
    os.rename(sp, tmp)
    try:
        C._cache.clear()
        ok = C.to_csv_bytes(C.compose(C.SPECS[n])) == open(os.path.join(C.SUB_DIR, n), "rb").read()
    finally:
        os.rename(tmp, sp)
    say(f"  rebuilt byte for byte with sample_submission.csv unreadable: {ok}")
    R = bench()
    say("\n# Bench predictions (round 11 references; design recommended): score Fri / Sat / All | per kind Fri / Sat")
    for k, r in R.items():
        t = r.table
        say(f"{k:26s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            + " ".join(f"{kk[:6]} {t.loc['Fri', kk]:.3f}/{t.loc['Sat', kk]:.3f}" for kk in ev.KINDS))
    d = R[n].table.loc["Fri", "score"] - R[BASE].table.loc["Fri", "score"]
    say(f"\n  J bench Friday change {d:+.4f} (hidden-future ratio {4 * d:+.3f}); expected public (designs section 5): central "
        f"0.750 - 0.049/4 = {0.750 - 0.049 / 4:.3f} (T-Sat), range {0.750 - 0.152 / 4:.3f} .. 0.750")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out) + "\n")
    if log:
        note = ("ROUND 13b FRIDAY-ONLY (public rank only): probe_r11_lvcl_fri (0.750) + AFR (round 13 section 3b, geo mean with v2) "
                "on the 322 Friday cam_B/cam_G hidden-future rows; causal (no row after now, no Saturday; audits in "
                "figures/round13b_files.txt); Saturday rows identical, so the private score equals the 0.750 file's. "
                "Expected public about 0.738 (T-Sat), range 0.712-0.750. (score - 0.750) x 4 = AFR's Friday hidden-future change. "
                "Logged BEFORE upload")
        done = set(pd.read_csv(ev.LOG_PATH).file)
        if n in done:
            say(f"  {n} already in the log: not appended again")
        else:
            ev.log_prediction(n, R[n], note=note)
            say(f"  logged {n}")
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(_out) + "\n")


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "check"
    if a == "afr":
        run_afr()
        with open(OUT.replace(".txt", "_afr.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(_out) + "\n")
    else:
        check(log=(a == "log"))
