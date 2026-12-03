"""
Round 29, real-file inputs.

  jumua   F1: the REAL Friday 13:07 cycle (now 787, holes 788-802, the decline after the Jumu'ah exit). v2 predicted with
          Fri 18's Jumu'ah clock moved by s = (Jumu'ah onset fitted on Fri 18's released rows <= 787, r15 A3 template,
          leaders A/E/F) - (mean onset of the training Fridays). Forecast rows of that cycle; hidden-future B/G rows of the
          same cycle via AFR recomputed from the shifted v2 forecasts under the same clock (variant F1b).
          Nothing after `now` is read: the fit uses rows <= 787 only, v2 reads the view truncated at `now` (harness),
          AFR reads training days only (r10_level.hf_sources_ok). Audits: scramble rows after now -> zero change;
          refit v2 == submission_v2.csv; unshifted AFR == the AFR cache used by compose (cache/r13b_afr_real.pkl).
          -> cache/r29/jumua_real.pkl
  f3      F3 (probe): round 28's exit-window method on the REAL Friday with the one non-zero prior known before Sep 18
          (Asr +5.25, Al-Hudhaifi's Isha pace carried to his Asr). -> cache/r29/f3_real.pkl
(Restored on Nov 14 after a failed patch emptied the file; `jumua` re-run and compared with the saved cache.)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r16_common as R  # noqa: E402
from methods import r29_jumua as J  # noqa: E402
from methods.r28_files import scrambler  # noqa: E402

JREAL = os.path.join(ev.CACHE_DIR, "r29", "jumua_real.pkl")
F3REAL = os.path.join(ev.CACHE_DIR, "r29", "f3_real.pkl")
FRI = ev.LAYOUTS["Fri"]
NOW = 787
F3_SHIFT = {"asr": 5.25}


def geo(a, b):
    return np.exp(0.5 * np.log(np.clip(a, .5, None)) + 0.5 * np.log(np.clip(b, .5, None)))


def afr_x(t, h, col):
    from methods import r13_afr as AF
    full, rel, _ = ev.load_data()
    srcs = list(full.values()) + list(rel.values())
    fc = h[h.kind == "forecast"][["recording", "now_minute_of_day", "unit", "horizon", col]].rename(columns={col: "v2"})
    return AF.afr_target(ev.Target(t.view, t.truth, h, t.layout, t.sources, t.rankings), srcs, fc)


def jumua(path=JREAL):
    from baselines import V2Algorithm
    f = ev.real_fold()
    t = [x for x in f.targets if x.view.name == FRI][0]
    day = t.view.day
    prior = J.jum_prior(f.train.full)
    on = J.jum_fit(t.view.values, day, f.train.full, NOW)
    s = on - prior
    sc = scrambler(0)(t.view, NOW)
    on_scr = J.jum_fit(sc.values, day, f.train.full, NOW)
    print(f"Jumu'ah onset fitted on rows <= {NOW}: {on:.1f} min after our adhan; prior {prior:.2f}; shift s = {s:+.2f}; "
          f"with rows after now scrambled: {on_scr:.1f}")
    assert on_scr == on, "fit reads rows after now"
    h = t.holes[(t.holes.now_minute_of_day == NOW) & t.holes.kind.isin(ev.FORWARD_KINDS)].reset_index(drop=True)
    tt = ev.Target(t.view, None, h, t.layout)
    a = V2Algorithm(0).fit(f.train)
    h["v2"] = ev.predict_target(a, tt)
    v2file = pd.read_csv(os.path.join(ev.ROOT, "submissions", "submission_v2.csv")).set_index("id").people
    dmax = float(np.abs(np.round(h.v2, 3) - v2file.reindex(h.id).values).max())
    print("refit v2 vs submission_v2.csv:", dmax)
    assert dmax < 5e-4
    hf = (h.kind == "hidden-future").values
    x0 = afr_x(t, h, "v2").reindex(h.id[hf]).values
    h.loc[hf, "afr_base"] = np.where(np.isfinite(x0), geo(h.v2[hf].values, x0), h.v2[hf].values)
    cache = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13b_afr_real.pkl")).set_index("id").AFR
    bg = hf & h.unit.isin(["cam_B", "cam_G"]).values
    dafr = float(np.abs(h.afr_base[bg].values - cache.reindex(h.id[bg]).values).max())
    print("recomputed unshifted AFR vs compose's AFR cache (B/G rows of this cycle):", dafr)
    assert dafr < 5e-3
    out = {}
    for nm, sh in (("fit", s), ("k49", 4.9), ("m5", 5.0)):
        with R.clock_fixref({day: {"dhuhr": sh}}):
            p = ev.predict_target(a, tt)
            p_scr = ev.predict_target(a, tt, view_fn=scrambler(0))
            h[nm] = p
            x = afr_x(t, h, nm).reindex(h.id[hf]).values
            h.loc[hf, "afr_" + nm] = np.where(np.isfinite(x), geo(p[hf], x), p[hf])
        aud = float(np.abs(p - p_scr).max())
        print(f"  {nm} s={sh:+.2f}: scramble audit max |change| {aud}")
        assert aud == 0.0
        out[nm] = sh
    fc = ~hf & h.unit.isin(ev.SCORED_UNITS).values
    for nm in ("fit", "k49", "m5"):
        r = np.log(np.clip(h.loc[fc, nm], .5, None) / np.clip(h.loc[fc, "v2"], .5, None))
        rb = np.log(np.clip(h.loc[bg, "afr_" + nm], .5, None) / np.clip(h.loc[bg, "afr_base"], .5, None))
        print(f"  {nm}: forecast rows {fc.sum()}: mean log change {r.mean():+.3f}, mean |log| {r.abs().mean():.3f}, sum {h.loc[fc, 'v2'].sum():.0f} -> "
              f"{h.loc[fc, nm].sum():.0f}; B/G HF rows {bg.sum()}: mean log change {rb.mean():+.3f}")
    h.attrs.update(onset=on, prior=prior, shift=s, refit_diff=dmax, afr_diff=dafr, shifts=out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h.to_pickle(path)
    return h


def f3():
    """F3 (Friday mirror of the imam timing, probe): round 28's exit-window method (aw) on the REAL Friday forecast rows,
    with the only prior known before Sep 18 that is not zero: Fri 18's Asr imam (Al-Hudhaifi, weekly schedule) led Isha on
    Sat 5 at 31.2 min after the adhan vs Al-Qarafi's 24.9 / 27.0 (Fri 11 / Sat 12): +5.25 min carried to his Asr
    (cross-prayer pace). Maghrib (Hussain Al-Sheikh) and Isha (Al-Thubaiti) have no earlier measured prayer: no shift.
    Rows: Friday cam A-H forecast rows within adhan + R_asr - 5 .. + 25 (round 28's window), v2 elsewhere.
    Audits: refit v2 == submission_v2.csv; scramble rows after now -> zero change. -> cache/r29/f3_real.pkl"""
    from baselines import V2Algorithm
    f = ev.real_fold()
    t = [x for x in f.targets if x.view.name == FRI][0]
    day = t.view.day
    pri = R.exit_priors(f.train.full)
    r_asr = R.prior_of(pri, "asr", "Fri")
    h = t.holes[(t.holes.kind == "forecast")].reset_index(drop=True)
    tt = ev.Target(t.view, None, h, t.layout)
    a = V2Algorithm(0).fit(f.train)
    base = ev.predict_target(a, tt)
    v2file = pd.read_csv(os.path.join(ev.ROOT, "submissions", "submission_v2.csv")).set_index("id").people
    dmax = float(np.abs(np.round(base, 3) - v2file.reindex(h.id).values).max())
    assert dmax < 5e-4
    with R.clock_fixref({day: F3_SHIFT}):
        s = ev.predict_target(a, tt)
        s_scr = ev.predict_target(a, tt, view_fn=scrambler(0))
    aud = float(np.abs(s - s_scr).max())
    assert aud == 0.0
    P = ev.prayer_times(day)
    x = h.minute_of_day.values - (P["asr"] + r_asr)
    w = (x >= -5) & (x <= 25) & h.unit.isin(ev.SCORED_UNITS).values
    out = h[["id", "unit", "minute_of_day", "now_minute_of_day", "horizon"]].assign(v2=base, shifted=s, inwin=w)
    out.attrs.update(shift=F3_SHIFT, R_asr=r_asr, refit_diff=dmax, audit=aud)
    out.to_pickle(F3REAL)
    d = out[out.inwin]
    print(f"Asr prior (R_asr) {r_asr:.2f}; shift {F3_SHIFT}; refit diff {dmax}; scramble audit {aud}")
    print(f"rows in the Asr exit window {len(d)} (now {sorted(d.now_minute_of_day.unique())}), minutes {d.minute_of_day.min()}-{d.minute_of_day.max()}; "
          f"sum v2 {d.v2.sum():.0f} -> {d.shifted.sum():.0f}; total |change| {np.abs(d.shifted - d.v2).sum():.0f}")
    print(d.pivot_table(index="minute_of_day", columns="unit", values=["v2", "shifted"]).round(0).to_string())
    return out


if __name__ == "__main__":
    if sys.argv[1] == "jumua":
        jumua()
    elif sys.argv[1] == "jumua_check":
        new = jumua(os.path.join(ev.CACHE_DIR, "r29", "jumua_real_rerun.pkl"))
        old = pd.read_pickle(JREAL)
        cols = ["v2", "fit", "k49", "m5", "afr_base", "afr_fit"]
        print("rerun vs saved cache, max |diff|:", float(np.nanmax(np.abs(new[cols].values.astype(float) - old[cols].values.astype(float)))),
              "ids equal:", bool((new.id.values == old.id.values).all()))
    elif sys.argv[1] == "f3":
        f3()
