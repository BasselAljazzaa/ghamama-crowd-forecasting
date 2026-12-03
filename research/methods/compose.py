"""
Round 6: compose an upload file from named parts, so that every file we upload is rebuilt by code.

A submission is assembled in three steps:
  1. PARTS. Each of the four kinds (forecast, missing, hidden, hidden-future) is taken from a
     named source. A source gives one prediction per hole id; it is rounded to 3 decimals, as v2
     wrote its file.
  2. ADJUSTMENTS, applied in the listed order to chosen rows (recording, kind, camera):
       Scale(rows, factor)            new = round(old x factor, 3)
       LevelTo(rows, source, mult)    new = round(old x k, 3), k = mult x sum(source) / sum(old)
                                      over those rows: keeps the old minute-to-minute shape and
                                      sets the day mean to `mult` x the source's mean.
  3. VALIDATION: 4,457 unique ids in test.csv order, finite, non-negative; written with LF line
     ends and header id,people.

Sources (all produced by code in this project; none reads sample_submission.csv):
  "v2"        submissions/submission_v2.csv. Rebuilt byte for byte by
              ev.make_submission(V2Algorithm, decimals=3) (round 2; check again with
              `python methods/compose.py --verify-sources`).
  "H6"        hidden only: 0.5 x the `prayer` hidden family (methods/hidden.py) + 0.5 x v2, the
              round 4/5 accepted hidden method. The `prayer` values come from
              cache/r5_real_store.pkl, written by methods/r5_submit.py:real_store(); the
              --verify-sources check recomputes them from scratch with HiddenAlgorithm.
  "C2"        hidden-future only: round 5's partner move (rejected by the board in round 6;
              kept so that sub_r5_hf.csv / sub_r5_full.csv can be rebuilt too).
  "miss:<m>"  missing only: a methods/missing.py or methods/missing_r6.py method fitted on the
              real test (registered by register_missing()).
  Round 7 (real-test predictions cached by methods/r7_real.py; rerunning it reproduces them exactly):
  "HFMIX"     hidden-future only: 0.5 x v2 + 0.5 x (v2's level per `now` cycle x the shape of the
              Chronos-2 + prayer-covariate forecast of the hidden camera's reference source camera).
  "miss:M4AEF" missing only: M4 with its v2 half taken from v2 + a dedicated A/E/F missing model
              (methods/r7_v2variants.py, MB-AEF): 0.5 x MB-AEF + 0.5 x group.
  "fc:C2"     forecast only, DIAGNOSTIC: Chronos-2 zero-shot (no prayer information); the
              released-only reference where it cannot run (cameras I-M at their first minutes).

  Round 12:
  "fc:R12"    forecast only: COMB (post-prayer model PP x surge template SS-G) on Saturday cameras A-H, v2
              elsewhere; from cache/r12_idea__real.pkl and cache/r12_surge__real.pkl (see _comb).
  "fc:R12B"   the same COMB on both test days (Friday and Saturday cameras A-H).

  Round 13b:
  "hf:AFRFRI" hidden-future only: v2, except AFR (round 13) on the Friday cam_B / cam_G rows (see _hf_afr_fri).

  Round 16:
  "H6LVB1F"   hidden only: H6LVALL with idea B1 (minute shape from Saturday 19) on the Friday cam_B / cam_G rows (see _h6_lv_b1f).

  Round 18:
  "hf:REFFRI" hidden-future only: hf:AFRFRI, except the Friday rows = the board's hidden-future reference (probe 1, see _hf_ref_fri).

  Round 19:
  "H6LVH10F"  hidden only: H6LVALL with the Friday cam_B / cam_G rows = H10 block level + H5b 9-minute smoothing, window
              sums kept (see _h6_lv_h10f).
  "hf:R20FRI" hidden-future only: hf:AFRFRI with the Friday cam_B / cam_G rows = 0.8 AFR + 0.2 reference at now (_hf_r20_fri).

  Round 20:
  "FRESH20"   the independent fresh model (fresh/pred_fresh.csv, rebuilt by fresh/build.py from data/ only).
  "H20SD", "hf:X20S", "hf:X20F", "hf:X20M", "hf:X20F19", "miss:X20S": a base part with chosen rows mixed with
              FRESH20 at fixed weights R20_W (see _r20_mix).

  Round 21:
  "miss:X21F", "H21FS", "H21SD": Friday mirrors of the round 20 Saturday mixes (missing 0.8 CDH + 0.2 fresh on Friday A-H;
              hidden 0.65 ours + 0.35 fresh shape-only on Friday B/G) and the shape-only mix on Saturday D (see _r21_shape_mix).

  Round 22:
  "miss:X22F", "miss:X22S": miss:CDH with the missing rows of cams A-H of one test day (F = Friday, S = Saturday) mixed
              with FRESH20 at camera-specific weights R22_W: 0.5 on cam_A / cam_E (twin views, FRESH20 uses one as the
              donor of the other), 0.2 on the other cameras (see _r22_missing_mix).

SPECS lists every composed file. `python methods/compose.py --check` rebuilds them all and compares
them byte for byte with the files in submissions/; `--write NAME` writes one.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

SUB_DIR = os.path.join(ev.ROOT, "submissions")
REAL_STORE = os.path.join(ev.CACHE_DIR, "r5_real_store.pkl")
FRI, SAT = ev.LAYOUTS["Fri"], ev.LAYOUTS["Sat"]
DECIMALS = 3

# Documented level factors (reasons: reports/round_06_report.md, Task A4)
FRI_B_FACTOR = 0.9274   # round 5's level-matched Friday B factor 0.92737, rounded to 4 decimals
SAT_D_MULT = 1.07       # judgement hedge for D's Saturday growth: about halfway (in log) between
                        # v2's ~0% and D's own-growth rule (+16%)


# ---------------------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------------------
def holes():
    return ev.load_data()[2]


def _v2() -> pd.Series:
    return pd.read_csv(os.path.join(SUB_DIR, "submission_v2.csv")).set_index("id").people


def _real_store() -> dict:
    return pd.read_pickle(REAL_STORE)


def _h6() -> pd.Series:
    h = holes()
    ids = h.id[h.kind == "hidden"].values
    st, v2 = _real_store(), _v2()
    prayer = pd.Series({i: st[i]["prayer"] for i in ids})
    return 0.5 * prayer + 0.5 * v2.reindex(ids)


def _c2() -> pd.Series:
    h = holes()
    ids = h.id[h.kind == "hidden-future"].values
    st = _real_store()
    return pd.Series({i: 0.5 * st[i]["hf:prayer:partner_fc"] + 0.5 * st[i]["hf:v2hid:partner_fc"] for i in ids})


def _group() -> pd.Series:
    """Round 2's group-corrected interpolation on the real test (missing rows), fitted on all
    allowed data; the same predictions as the missing rows of submission_v2_missgroup.csv."""
    from methods import missing as M
    sub = ev.make_submission(lambda s: M.MissingAlgorithm("group", seed=s)).set_index("id").people
    h = holes()
    return sub.reindex(h.id[h.kind == "missing"].values)


def _m4() -> pd.Series:
    """Round 6 M4: 50/50 of v2's missing (as rounded in its file) and group."""
    g = source("miss:group")
    return 0.5 * source("v2").reindex(g.index) + 0.5 * g


R7_REAL_TS = os.path.join(ev.CACHE_DIR, "r7_real_ts.pkl")         # methods/r7_real.py ts
R7_REAL_V2VAR = os.path.join(ev.CACHE_DIR, "r7_real_v2var.pkl")   # methods/r7_real.py v2var


def _hfmix() -> pd.Series:
    """Round 7 HF-MIX: per (recording, now, camera) cycle, L = mean of v2's hidden-future values;
    shape = the C2P forecast of the hidden camera's reference source camera, divided by its own
    mean over the cycle; HF-MIX = 0.5 x v2 + 0.5 x L x shape (so its cycle mean is v2's)."""
    R = pd.read_pickle(R7_REAL_TS)
    h = R[R.kind == "hidden-future"].copy()
    h["v2"] = source("v2").reindex(h.id).values
    key = h.recording + "|" + h.now_minute_of_day.astype(int).astype(str) + "|" + h.unit
    L = h.groupby(key).v2.transform("mean")
    s = h.C2P.astype(float)
    ok = np.isfinite(s).groupby(key).transform("all")
    shape = np.where(ok, L * s / s.groupby(key).transform("mean"), L)
    return pd.Series(0.5 * h.v2.values + 0.5 * shape, index=h.id.values)


def _m4_aef() -> pd.Series:
    """Round 7: M4 with its v2 half taken, on cameras A/E/F, from v2 + the dedicated A/E/F missing
    model (MB-AEF); every other row is M4 exactly (v2's file value, as rounded there)."""
    R = pd.read_pickle(R7_REAL_V2VAR).set_index("id")
    g = source("miss:group")
    aef = holes().set_index("id").unit.reindex(g.index).isin(["cam_A", "cam_E", "cam_F"])
    part = source("v2").reindex(g.index).where(~aef, R["MB-AEF"].reindex(g.index))
    return 0.5 * part + 0.5 * g


def _fc_c2() -> pd.Series:
    """Round 7 diagnostic: forecast rows = Chronos-2 zero-shot (column C2 of methods/r7_ts.py)."""
    R = pd.read_pickle(R7_REAL_TS).set_index("id")
    h = holes()
    ids = h.id[h.kind == "forecast"].values
    return R.C2.reindex(ids).astype(float).fillna(h.set_index("id").reference.reindex(ids))


def _m_cdh() -> pd.Series:
    """Round 9 (accepted, not yet in any file): M4, except on cameras C, D and H where group's
    prediction equals the straight line (no strong partner released): there v2's missing value alone.
    Same inputs as M4 (v2's file values and group, both from the whole released table)."""
    g = source("miss:group")
    v2 = source("v2").reindex(g.index)
    h = holes().set_index("id")
    ref = h.reference.reindex(g.index)
    cdh = h.unit.reindex(g.index).isin(["cam_C", "cam_D", "cam_H"]) & ((g - ref).abs() < 1e-6)
    return (0.5 * v2 + 0.5 * g).where(~cdh, v2)


def _h6_lv() -> pd.Series:
    """Round 10 (accepted): H6 with LV-CL's block level on SATURDAY cam_D only (Friday rows = H6).
    LV-CL (methods/r10_level.py): per released block, the big-camera climatology level of D (anchors
    A, B, C, E, F, G, H; ratios D / anchor at the same prayer-aligned minutes on every training day and
    on Friday Sep 18; same weekday type only in the midday blocks), averaged in log with H6's block
    level (weight 0.5), then rescaled so that the day's sum is H6's. Reads the whole released table
    and train.csv (hidden holes)."""
    from methods import r10_level as LV
    h6 = source("H6")
    R = LV.run_hidden_real(h6)
    sat_d = (R.recording == SAT) & (R.unit == "cam_D")
    out = h6.copy()
    out.loc[R.id[sat_d].values] = R["LV-CL"][sat_d].values
    return out


def _h6_lv_all() -> pd.Series:
    """Round 11 probe P2: H6 with LV-CL's block level on EVERY hidden camera (Friday B and G too)."""
    from methods import r10_level as LV
    h6 = source("H6")
    R = LV.run_hidden_real(h6)
    out = h6.copy()
    out.loc[R.id.values] = R["LV-CL"].values
    return out


FM_REAL = [os.path.join(ev.CACHE_DIR, f"r11_fm{s}__real.pkl") for s in ("", "2", "3")]


def _fm(col: str):
    """Round 11: a foundation-model design's real-test predictions (methods/r11_fm.py, r11_ft.py,
    r11_ft3.py; cached in cache/r11_fm*__real.pkl). Holes the design cannot fill get the released-only
    reference (counted in the round 11 report)."""
    def fn() -> pd.Series:
        h = holes().set_index("id")
        for p in FM_REAL:
            if os.path.exists(p):
                df = pd.read_pickle(p)
                if col in df:
                    s = df.set_index("id")[col].astype(float).reindex(h.index)
                    return s.where(np.isfinite(s), h.reference.astype(float))
        raise KeyError(col)
    return fn


R12_IDEA = os.path.join(ev.CACHE_DIR, "r12_idea__real.pkl")
R12_SURGE = os.path.join(ev.CACHE_DIR, "r12_surge__real.pkl")


def _comb(recordings, exclude_jumuah=False) -> pd.Series:
    """Round 12 (accepted, reports/round_12_report.md): forecast COMB on cameras A-H of the given test
    recordings; every other forecast row = v2. COMB = exp(mean of log PP and log SS-G):
      PP    v2's forecast LightGBM refitted only on training examples whose `now` lies in the exit window
            (-30..+40 min from the expected prayer end, table midpoints) with two timing columns; used inside
            that window, v2 elsewhere (methods/r12_models.py, R12Idea; blend 0.8 model + 0.2 last value as v2);
      SS-G  exp(0.5 log v2 + 0.5 log SS) in the exit window, v2 elsewhere; SS = the surge template of
            methods/r12_surge.py (onset-aligned mean path of train.csv's full days, onset estimated at `now`).
    Both read the test day's view truncated at `now` (harness truncation) and train.csv; the models are trained
    like v2 (train.csv and released rows). Cached real-test predictions are rebuilt by
    `python methods/r12_models.py idea real` and `python methods/r12_surge.py real` (exactly, checked)."""
    v2 = source("v2")
    I = pd.read_pickle(R12_IDEA).set_index("id")
    U = pd.read_pickle(R12_SURGE).set_index("id")
    h = holes().set_index("id")
    ids = h.index[(h.kind == "forecast").values]
    out = v2.reindex(ids).astype(float).copy()
    keep = h.recording.reindex(ids).isin(recordings).values & h.unit.reindex(ids).isin(ev.UNITS_AH).values
    if exclude_jumuah:   # round 13: Friday rows whose target minute is within Dhuhr -90..+90 stay v2
        hh = h.reindex(ids)
        dh = np.array([ev.prayer_times(d)["dhuhr"] for d in hh.day])
        off = hh.minute_of_day.values - dh
        keep &= ~((hh.weekday == "Fri").values & (off >= JUMUAH_WIN[0]) & (off <= JUMUAH_WIN[1]))
    sat = ids[keep]
    assert (I.v2.reindex(sat).round(DECIMALS) - v2.reindex(sat)).abs().max() < 5e-4, "refit v2 != v2 file"
    vv = np.clip(I.v2.reindex(sat).values, 0.5, None)
    pp = np.clip(np.clip(0.8 * I.PP_raw.reindex(sat).values + 0.2 * I.b.reindex(sat).values, 0, None), 0.5, None)
    ss = U.SS.reindex(sat).values
    ssg = np.where(np.isfinite(ss), np.exp(0.5 * np.log(vv) + 0.5 * np.log(np.clip(ss, 0.5, None))), vv)
    out.loc[sat] = np.exp(0.5 * np.log(pp) + 0.5 * np.log(ssg))
    return out


def _fc_r12() -> pd.Series:
    """COMB on Saturday only (sub_r12c_*)."""
    return _comb((SAT,))


JUMUAH_WIN = (-90, 90)   # round 13 (reports/round_13_designs.md, section 1): target minute from Dhuhr


def _fc_r13nj() -> pd.Series:
    """Round 13 probe: COMB on Friday forecast rows OUTSIDE the Jumu'ah window only; everything else v2."""
    return _comb((FRI,), exclude_jumuah=True)


def _fc_r12b() -> pd.Series:
    """COMB on both test days (sub_r12b_*): the public board reads its Friday effect."""
    return _comb((FRI, SAT))


R13B_AFR = os.path.join(ev.CACHE_DIR, "r13b_afr_real.pkl")


def _hf_afr_fri() -> pd.Series:
    """Round 13b (reports/round_13b_designs.md, section 5): hidden-future = v2, except on the FRIDAY cam_B / cam_G rows:
    AFR = exp(0.5 log v2 + 0.5 log AFR_x) (round 13, methods/r13_afr.py). AFR_x = the visible cameras' v2 forecasts at
    the same `now` x the hidden camera's prayer-aligned ratio to them over the same 15 minutes on the training days
    (sources: training days only; no Saturday, no Friday row after `now`). Recomputed from scratch, with the causality
    audits, by `python methods/r13b_files.py afr` (cache/r13b_afr_real.pkl)."""
    v2 = source("v2")
    h = holes()
    ids = h.id[h.kind == "hidden-future"].values
    out = v2.reindex(ids).astype(float).copy()
    A = pd.read_pickle(R13B_AFR).set_index("id")
    fri = h.id[(h.kind == "hidden-future") & (h.recording == FRI) & h.unit.isin(["cam_B", "cam_G"])].values
    assert set(A.index) == set(fri), "AFR cache must cover exactly the Friday B/G hidden-future rows"
    assert (A.v2.reindex(fri) - v2.reindex(fri)).abs().max() < 5e-4, "AFR cache built on another v2"
    out.loc[fri] = A.AFR.reindex(fri).values
    return out


R16_REAL = os.path.join(ev.CACHE_DIR, "r16_real_hidden.pkl")


def _h6_lv_b1f() -> pd.Series:
    """Round 16 idea B1, Friday mirror (reports/round_16_designs.md, sections 2.3 and 5.1.4): H6LVALL, except the FRIDAY
    cam_B / cam_G hidden rows, whose minute shape inside each released block (blocks starting at or after Dhuhr + 80)
    moves halfway (in log) toward the shape read from Saturday 19's B / G through the big anchors A, C, E, F, H
    (Saturday's B/anchor ratio path, prayer-warped, x Friday's anchors; LV-CL's anchor weights); each block's sum is
    kept, so the level is H6LVALL's. Hidden holes may use the whole released table. Rebuilt from scratch by
    `python methods/r16_bench.py real` then `python methods/r16_files.py real` (cache/r16_real_hidden.pkl)."""
    out = source("H6LVALL").copy()
    R = pd.read_pickle(R16_REAL)
    R = R[R.idea == "B1"].set_index("id").value
    h = holes()
    fri = h.id[(h.kind == "hidden") & (h.recording == FRI) & h.unit.isin(["cam_B", "cam_G"])].values
    assert set(R.index) == set(fri), "B1 cache must cover exactly the Friday B/G hidden rows"
    out.loc[fri] = R.reindex(fri).values
    return out


def _hf_ref_fri() -> pd.Series:
    """Round 18 probe 1 (reports/round_18_designs.md, section 1): hf:AFRFRI, except the FRIDAY hidden-future rows (cam_B,
    cam_G), which get the board's hidden-future reference: scale x the first camera of the host's fallback ranking
    (ev.organizer_rankings, fitted on train.csv) released at minute `now` (ev.board_references). Reads only released
    cells at `now` of Friday itself and train.csv; sample_submission.csv is not read."""
    out = source("hf:AFRFRI").copy()
    full, rel, h = ev.load_data()
    g = h[(h.kind == "hidden-future") & (h.recording == FRI)]
    ref = ev.board_references(g, rel[FRI], ev.organizer_rankings(full))
    assert np.isfinite(ref).all(), "a Friday hidden-future row has no released fallback camera at `now`"
    out.loc[g.id.values] = ref
    return out


R17_REAL_HIDDEN = os.path.join(ev.CACHE_DIR, "r17_hidden__R.pkl")
R19_SMOOTH = 9            # round 19 H5b: centred 9-minute moving average inside each released block
R19_REF_W = 0.2           # round 19 HF6 / amendment 5: weight of the reference recipe in Friday B/G hidden-future


def _r19_in_wd(day: str, minute: np.ndarray) -> np.ndarray:
    dh = ev.prayer_times(day)["dhuhr"]
    return (minute >= dh + JUMUAH_WIN[0]) & (minute < dh + JUMUAH_WIN[1])


def _r19_two_window(x: np.ndarray, base: np.ndarray, inwd: np.ndarray) -> np.ndarray:
    """x rescaled so that its sums inside and outside the Jumu'ah window equal base's (one camera's rows)."""
    out = x.astype(float).copy()
    for side in (True, False):
        i = np.flatnonzero(inwd == side)
        if len(i) and out[i].sum() > 0:
            out[i] *= base[i].sum() / out[i].sum()
    return out


def _r19_smooth(x: np.ndarray, minute: np.ndarray, blk: np.ndarray, w: int = R19_SMOOTH) -> np.ndarray:
    """Centred w-minute moving average inside each run of consecutive minutes of each block (shorter at the ends),
    each run's sum kept (one camera's rows)."""
    out = x.astype(float).copy()
    h = w // 2
    for b in np.unique(blk):
        i = np.flatnonzero(blk == b)
        i = i[np.argsort(minute[i])]
        for r in np.split(i, np.flatnonzero(np.diff(minute[i]) != 1) + 1):
            if len(r) < 3:
                continue
            v = x[r]
            s = np.array([v[max(0, j - h): j + h + 1].mean() for j in range(len(v))])
            if s.sum() > 0:
                out[r] = s * v.sum() / s.sum()
    return out


def _h6_lv_h10f() -> pd.Series:
    """Round 19 (reports/round_19_designs.md, H5b, H8, H10 and amendment 5): H6LVALL, except the FRIDAY cam_B / cam_G
    hidden rows. Per camera: H8 = LV-WD (round 17 I4: LV-CL with anchor ratios from same-weekday source days only,
    cache/r17_hidden__R.pkl) rescaled to H6LVALL's sums inside / outside the Jumu'ah window; X = exp(0.5 log H6LVALL
    + 0.5 log H8) (H10); X smoothed by a centred 9-minute moving average inside each released block, block sums kept
    (H5b); finally rescaled again to H6LVALL's two window sums, so the board-backed window levels are unchanged (the
    Friday B and Jumu'ah factors are applied afterwards by the spec, as in the safe pick). Hidden holes may use the
    whole released table."""
    out = source("H6LVALL").copy()
    R = pd.read_pickle(R17_REAL_HIDDEN)
    R = R[(R.recording == FRI) & R.unit.isin(["cam_B", "cam_G"])]
    for u, g in R.groupby("unit"):
        g = g.sort_values("minute_of_day")
        ids = g.id.values
        m = g.minute_of_day.values.astype(int)
        lv = out.reindex(ids).values.astype(float)
        inwd = _r19_in_wd(g.day.iloc[0], m)
        h8 = _r19_two_window(g.LVWD.values, lv, inwd)
        x = np.exp(0.5 * np.log(np.clip(lv, 0.1, None)) + 0.5 * np.log(np.clip(h8, 0.1, None)))
        x = _r19_smooth(x, m, g.blk.values.astype(int))
        out.loc[ids] = _r19_two_window(x, lv, inwd)
    return out


def _hf_r20_fri() -> pd.Series:
    """Round 19 (designs HF6, amendment 5): hf:AFRFRI, except the FRIDAY cam_B / cam_G hidden-future rows =
    0.8 x AFR + 0.2 x the released-only reference recipe at `now` (holes.reference: scale x the source camera's last
    released value at or before `now`; nothing after `now`, no Saturday)."""
    out = source("hf:AFRFRI").copy()
    h = holes()
    g = h[(h.kind == "hidden-future") & (h.recording == FRI) & h.unit.isin(["cam_B", "cam_G"])]
    assert np.isfinite(g.reference).all(), "a Friday hidden-future row has no released-only reference"
    out.loc[g.id.values] = (1 - R19_REF_W) * out.reindex(g.id.values).values + R19_REF_W * g.reference.values
    return out


SOURCES = {"v2": _v2, "H6": _h6, "C2": _c2, "miss:group": _group, "miss:M4": _m4,
           "HFMIX": _hfmix, "miss:M4AEF": _m4_aef, "fc:C2": _fc_c2, "miss:CDH": _m_cdh, "H6LV": _h6_lv,
           "H6LVALL": _h6_lv_all, "fc:R12": _fc_r12,
           "fc:R12B": _fc_r12b, "fc:R13NJ": _fc_r13nj, "hf:AFRFRI": _hf_afr_fri, "H6LVB1F": _h6_lv_b1f,
           "hf:REFFRI": _hf_ref_fri, "H6LVH10F": _h6_lv_h10f, "hf:R20FRI": _hf_r20_fri}
for _c in ("FM0-F", "FM-F1", "FM-F3", "FT-F", "FT-F5", "FM0-M", "FM-M1", "FM-M2", "FT-M", "FM0-H", "FM-H1", "FM-H2",
           "FT-H", "FM-HF0", "FM-HF1", "FT-HF", "FT-HF5"):
    SOURCES[f"fm:{_c}"] = _fm(_c)


# Round 20 (reports/round_20_report.md): the independent "fresh" model and its per-kind combinations.
# FRESH20 = fresh/pred_fresh.csv, rebuilt byte for byte by `python fresh/build.py` from data/train.csv and
# data/test.csv only (sample_submission.csv not read; causality audit inside). Each X20 source = its base source
# (the safe pick's own part) with the chosen rows replaced by (1 - w) x base + w x FRESH20; the weights were fitted on
# one bench (J or T) and confirmed on every day of the other (round 20 report, section 3).
R20_FRESH = os.path.join(ev.ROOT, "fresh", "pred_fresh.csv")
R20_W = {"sat_d_hidden": 0.35, "sat_d_hf": 0.45, "fri_bg_hf": 0.25, "fri_bg_hf19": 0.20, "sat_missing": 0.20}
_SCORED_UNITS = [f"cam_{c}" for c in "ABCDEFGH"]


def _fresh20() -> pd.Series:
    f = pd.read_csv(R20_FRESH).set_index("id").people
    assert f.index.is_unique and len(f) == 4457 and np.isfinite(f.values).all()
    return f


def _r20_rows(name: str) -> np.ndarray:
    h = holes()
    if name == "sat_d_hidden":
        m = (h.recording == SAT) & (h.kind == "hidden") & (h.unit == "cam_D")
    elif name == "sat_d_hf":
        m = (h.recording == SAT) & (h.kind == "hidden-future") & (h.unit == "cam_D")
    elif name in ("fri_bg_hf", "fri_bg_hf19"):
        m = (h.recording == FRI) & (h.kind == "hidden-future") & h.unit.isin(["cam_B", "cam_G"])
    elif name == "sat_missing":
        m = (h.recording == SAT) & (h.kind == "missing") & h.unit.isin(_SCORED_UNITS)
    else:
        raise KeyError(name)
    return h.id[m].values


def _r20_mix(base: str, rows: str):
    def fn() -> pd.Series:
        out = source(base).copy()
        i = _r20_rows(rows)
        w = R20_W[rows]
        out.loc[i] = (1 - w) * out.reindex(i).round(DECIMALS).values + w * source("FRESH20").reindex(i).values
        return out
    return fn


SOURCES.update({
    "FRESH20": _fresh20,
    "H20SD": _r20_mix("H6LVALL", "sat_d_hidden"),        # hidden: Saturday D = 0.65 LV-CL + 0.35 fresh
    "hf:X20S": _r20_mix("hf:AFRFRI", "sat_d_hf"),        # HF: Saturday D = 0.55 v2 + 0.45 fresh
    "hf:X20F": _r20_mix("hf:AFRFRI", "fri_bg_hf"),       # HF: Friday B/G = 0.75 AFR + 0.25 fresh
    "hf:X20M": _r20_mix("hf:X20S", "fri_bg_hf"),         # both of the above
    "hf:X20F19": _r20_mix("hf:R20FRI", "fri_bg_hf19"),   # HF: Friday B/G = 0.8 (round 19's 0.8 AFR + 0.2 ref) + 0.2 fresh
    "miss:X20S": _r20_mix("miss:CDH", "sat_missing"),    # missing: Saturday A-H = 0.8 CDH + 0.2 fresh
})


# Round 21 (reports/round_21_designs.md): Friday mirrors of the round 20 Saturday mixes, so that the public board can read
# the same method before it enters a final pick, and the Saturday files that use them.
#   "miss:X21F"  missing: Friday A-H rows = 0.8 CDH + 0.2 FRESH20 (the exact Friday mirror of miss:X20S).
#   "H21FS"      hidden: H6LVALL with the Friday cam_B / cam_G rows = 0.65 H6LVALL + 0.35 x FRESH20 rescaled to H6LVALL's
#                sums inside / outside the Dhuhr -90..+90 window, per camera ("shape-only": the window levels are kept, so the
#                board-backed B and Jumu'ah factors applied afterwards by the spec act on the same levels).
#   "H21SD"      hidden: the same shape-only mix on the Saturday cam_D rows (the Saturday version of H21FS).
R21_W = {"fri_missing": 0.20, "shape": 0.35}
R21_HF_PROBE = 0.92     # round 21 probe P3: one global level factor on the Friday B/G hidden-future rows


def _r21_fri_missing_rows() -> np.ndarray:
    h = holes()
    return h.id[(h.recording == FRI) & (h.kind == "missing") & h.unit.isin(_SCORED_UNITS)].values


def _miss_x21f() -> pd.Series:
    out = source("miss:CDH").copy()
    i = _r21_fri_missing_rows()
    w = R21_W["fri_missing"]
    out.loc[i] = (1 - w) * out.reindex(i).round(DECIMALS).values + w * source("FRESH20").reindex(i).values
    return out


def _r21_shape_mix(recording: str, units: tuple):
    """Shape-only mix: per camera, FRESH20 is rescaled to the base's sums inside and outside the Dhuhr window (two-window
    rule of round 19), then mixed (1 - w) base + w fresh; the two window sums of the result equal the base's."""
    def fn() -> pd.Series:
        out = source("H6LVALL").copy()
        fresh = source("FRESH20")
        h = holes()
        w = R21_W["shape"]
        for u in units:
            g = h[(h.recording == recording) & (h.kind == "hidden") & (h.unit == u)].sort_values("minute_of_day")
            ids = g.id.values
            inwd = _r19_in_wd(g.day.iloc[0], g.minute_of_day.values.astype(int))
            b = out.reindex(ids).round(DECIMALS).values.astype(float)
            fs = _r19_two_window(fresh.reindex(ids).values.astype(float), b, inwd)
            out.loc[ids] = (1 - w) * b + w * fs
        return out
    return fn


SOURCES.update({
    "miss:X21F": _miss_x21f,
    "H21FS": _r21_shape_mix(FRI, ("cam_B", "cam_G")),
    "H21SD": _r21_shape_mix(SAT, ("cam_D",)),
})


# Round 22 (reports/round_22_designs.md, section 4): the missing mix with camera-specific weights. FRESH20's missing
# estimate uses the twin views cam_A <-> cam_E as donors of each other; for the other cameras it is close to a profile-
# shaped line. Weights fixed before any upload: 0.5 on cam_A / cam_E, 0.2 elsewhere (0.2 = round 20's weight). On the
# three missing benches (TX = the real gap clusters cut into the other test day, TC, T) and both layouts this mix
# improved miss:CDH in all six cells (-0.030 ... -0.077 on the missing ratio; reports/figures/round22_missing.txt).
# Missing holes may use the whole released table; FRESH20's missing weights are fitted on train.csv.
R22_W = {"ae": 0.50, "other": 0.20}
R22_TWINS = ("cam_A", "cam_E")


def _r22_missing_mix(recording: str):
    def fn() -> pd.Series:
        out = source("miss:CDH").copy()
        h = holes()
        g = h[(h.recording == recording) & (h.kind == "missing") & h.unit.isin(_SCORED_UNITS)]
        ids = g.id.values
        w = np.where(g.unit.isin(R22_TWINS).values, R22_W["ae"], R22_W["other"])
        out.loc[ids] = (1 - w) * out.reindex(ids).round(DECIMALS).values + w * source("FRESH20").reindex(ids).values
        return out
    return fn


SOURCES.update({
    "miss:X22F": _r22_missing_mix(FRI),
    "miss:X22S": _r22_missing_mix(SAT),
})


# Round 28 (reports/round_28_report.md, task C): imam-aware exit timing on the SATURDAY forecast rows (pick 2 candidate
# only; no Friday mirror exists, so it needs my explicit decision). v2 predicted with Sat 19's prayer clock moved by the
# imam-expected exit delay (weekly imam schedule of the Prophet's Mosque, public and published before the week; delays read
# on EARLIER days with the same imam: Dhuhr Sat 5, Maghrib and Isha Fri 18's released blocks), used only for the Saturday
# cam A-H forecast rows whose target minute lies within adhan + R_p - 5 .. + 25 of a shifted prayer; v2 elsewhere. Cached by
# `python methods/r28_files.py real` (cache/r28/imam_real.pkl; refit v2 == submission_v2.csv, scramble audit 0.0).
R28_IMAM = os.path.join(ev.CACHE_DIR, "r28", "imam_real.pkl")


def _fc_r28_imam() -> pd.Series:
    out = source("v2").copy()
    A = pd.read_pickle(R28_IMAM)
    assert (A.v2.round(DECIMALS) - out.reindex(A.id).values).abs().max() < 5e-4, "imam cache built on another v2"
    w = A[A.inwin]
    out.loc[w.id.values] = w.shifted.values
    return out


SOURCES.update({"fc:R28IMAM": _fc_r28_imam})


# Round 29 F1 (reports/round_29_designs.md): the REAL Friday 13:07 cycle (now 787, the decline after the Jumu'ah exit).
# v2 predicted with Fri 18's Jumu'ah clock moved by s = Jumu'ah onset fitted on Fri 18's released rows <= 787 (round 15 A3
# template, leaders A/E/F; 29.3 min after our adhan) - the training Fridays' mean onset (23.1): s = +6.19 min. No row after
# `now` is read (fit on rows <= 787; v2 on the truncated view; AFR from training days). Cached by
# `python methods/r29_files.py jumua` (cache/r29/jumua_real.pkl; refit v2 == submission_v2.csv; scramble audit 0.0).
R29_JUM = os.path.join(ev.CACHE_DIR, "r29", "jumua_real.pkl")


def _fc_r29_jum() -> pd.Series:
    out = source("v2").copy()
    A = pd.read_pickle(R29_JUM)
    A = A[A.kind == "forecast"]
    assert (A.v2.round(DECIMALS) - out.reindex(A.id).values).abs().max() < 5e-4, "Jumu'ah cache built on another v2"
    out.loc[A.id.values] = A.fit.values
    return out


def _hf_r29_jum() -> pd.Series:
    """hf:AFRFRI, with the Friday cam_B / cam_G rows of the 13:07 cycle x (AFR under the moved clock / AFR unmoved)."""
    out = source("hf:AFRFRI").copy()
    A = pd.read_pickle(R29_JUM)
    A = A[(A.kind == "hidden-future") & A.unit.isin(["cam_B", "cam_G"])]
    assert (A.afr_base - out.reindex(A.id).values).abs().max() < 5e-3, "Jumu'ah cache built on another AFR"
    out.loc[A.id.values] = out.reindex(A.id).values * (A.afr_fit / A.afr_base).values
    return out


def _fc_p29_ref() -> pd.Series:
    """Probe P1: v2, except the Friday 13:07-cycle forecast rows = the forecast reference (last released value before
    `now`, computed from released data by evaluation.load_data; sample_submission.csv is not read)."""
    out = source("v2").copy()
    h = holes()
    m = (h.recording == FRI) & (h.kind == "forecast") & (h.now_minute_of_day == 787)
    out.loc[h.id[m].values] = h.reference[m].values
    return out


SOURCES.update({"fc:R29JUM": _fc_r29_jum, "hf:R29JUM": _hf_r29_jum, "fc:P29REF": _fc_p29_ref})

# Round 29 F3 (probe; Friday mirror of the imam timing): round 28's exit-window method on the real Friday, Asr only: Fri 18's
# Asr imam (Al-Hudhaifi, weekly imam schedule) led Isha on Sat 5 at 31.2 min after the adhan vs Al-Qarafi's 24.9 / 27.0
# (Fri 11 / Sat 12): +5.25 min carried to his Asr. Cached by `python methods/r29_files.py f3` (cache/r29/f3_real.pkl;
# refit v2 == submission_v2.csv; scramble audit 0.0).
R29_F3 = os.path.join(ev.CACHE_DIR, "r29", "f3_real.pkl")


def _fc_r29_f3() -> pd.Series:
    out = source("v2").copy()
    A = pd.read_pickle(R29_F3)
    assert (A.v2.round(DECIMALS) - out.reindex(A.id).values).abs().max() < 5e-4, "F3 cache built on another v2"
    w = A[A.inwin]
    out.loc[w.id.values] = w.shifted.values
    return out


SOURCES.update({"fc:R29F3": _fc_r29_f3})

# Round 30 (3c, reports/round_30_designs.md): Friday-only 50/50 log-space blends of our part with round 11's fine-tuned
# Chronos-2 (Apache-2.0) predictions on the real test (cache/r11_fm3__real.pkl; forward columns audited in round 11:
# rows after `now` scrambled or left in -> 0.0 change, reports/figures/round11_audit.txt). Saturday rows untouched.
R11_FM3 = os.path.join(ev.CACHE_DIR, "r11_fm3__real.pkl")


def _r30_fm_blend(base_src: str, kind: str, units, col: str):
    def fn() -> pd.Series:
        out = source(base_src).copy()
        F = pd.read_pickle(R11_FM3).set_index("id")[col]
        h = holes()
        ids = h.id[(h.recording == FRI) & (h.kind == kind) & h.unit.isin(list(units))].values
        x = F.reindex(ids).values
        assert np.isfinite(x).all(), f"{col} must cover every Friday {kind} row"
        o = out.reindex(ids).values
        out.loc[ids] = np.exp(0.5 * np.log(np.clip(o, 0.5, None)) + 0.5 * np.log(np.clip(x, 0.5, None)))
        return out
    return fn


SOURCES.update({"fc:R30FM": _r30_fm_blend("v2", "forecast", ev.UNITS_AH, "FT-F5"),
                "hf:R30FM": _r30_fm_blend("hf:AFRFRI", "hidden-future", ("cam_B", "cam_G"), "FT-HF5")})

# Round 32 (round 31 task B, variant B2 "one crowd"; reports/round_32_designs.md): on the forecast rows of cameras A, E, F
# of the chosen recordings, pred = last x exp(0.5 m + 0.5 m_bar), m = log(v2 / last), m_bar = mean of m over the visible
# A / E / F rows at the same (recording, now, horizon). last = the forecast reference (last released value before `now`,
# evaluation.load_data). Inputs: v2's own forecasts at the same `now` and released values <= now only.
R32_BIG = ("cam_A", "cam_E", "cam_F")


def r32_crowd_frame(v2: pd.Series, h: pd.DataFrame, recordings) -> pd.DataFrame:
    q = h[(h.kind == "forecast") & h.unit.isin(R32_BIG) & h.recording.isin(list(recordings))].copy()
    q["v2"] = v2.reindex(q.id).values
    q["last"] = q.reference.values
    ok = np.isfinite(q["last"]) & (q["last"] > 0) & np.isfinite(q.v2)
    q = q[ok]
    q["m"] = np.log(np.clip(q.v2, 0.5, None) / np.clip(q["last"], 0.5, None))
    q["mbar"] = q.groupby(["recording", "now_minute_of_day", "horizon"]).m.transform("mean")
    q["crowd"] = q["last"] * np.exp(0.5 * q.m + 0.5 * q.mbar)
    return q


def _r32_crowd(recordings):
    def fn() -> pd.Series:
        out = source("v2").copy()
        q = r32_crowd_frame(out, holes(), recordings)
        out.loc[q.id.values] = q.crowd.values
        return out
    return fn


SOURCES.update({"fc:R32CROWDFRI": _r32_crowd((FRI,)), "fc:R32CROWDSAT": _r32_crowd((SAT,))})

# Round 36 (host clarification, interpretation (a); reports/round_36_designs.md): forecast rows = exp((1 - w_h) log v2 +
# w_h log S), S = a per-recording curve (the camera's prayer-aligned profile from other days + the recording's residual
# interpolated between its released rows: the block ending at `now` and the next released block), w_h learned on J.
# Inputs of a hole: rows <= now; rows after now only through the fitted curve. Cached by `python methods/r36_files.py`
# (cache/r36/real_a.pkl; audit with the fitted curve fixed: 0.0). The Friday mirror leaves the 13:07 cycle unchanged.
R36_A = os.path.join(ev.CACHE_DIR, "r36", "real_a.pkl")


def _r36_a(recordings, skip_nows=()):
    def fn() -> pd.Series:
        out = source("v2").copy()
        A = pd.read_pickle(R36_A)
        assert (A.v2.round(DECIMALS) - out.reindex(A.id).values).abs().max() < 5e-4, "(a) cache built on another v2"
        A = A[A.recording.isin(list(recordings)) & ~A.now_minute_of_day.isin(list(skip_nows))]
        out.loc[A.id.values] = A.a.values
        return out
    return fn


SOURCES.update({"fc:R36AFRI": _r36_a((FRI,), skip_nows=(787,)), "fc:R36ASAT": _r36_a((SAT,))})


# Round 39 (reports/round_39_report.md, strict (b)): forecast = v2 x exp(g_hb x S3) on rows whose target minute is in the
# after phase (adhan+10..+60, Jumu'ah +75), A / E / F only; S3 = the A/E/F crowd move over the last 3 minutes (causal 3-min
# log means, rows <= now only); g per horizon bucket fitted on J (1-3: 0.3, 4-6: 0.4, 7-10: 0.6, 11-15: 0.3). Cached by
# `python methods/r39_real.py` (cache/r39/real_f1.pkl; causality audit `python methods/r39_real.py audit`: 0.0).
# The Friday mirror leaves the 13:07 cycle unchanged.
R39_F1 = os.path.join(ev.CACHE_DIR, "r39", "real_f1.pkl")


def _r39_f1(recordings, skip_nows=()):
    def fn() -> pd.Series:
        out = source("v2").copy()
        A = pd.read_pickle(R39_F1)
        assert (A.v2.round(DECIMALS) - out.reindex(A.id).values).abs().max() < 5e-4, "F1 cache built on another v2"
        A = A[A.view.isin(list(recordings)) & ~A.now.isin(list(skip_nows))]
        out.loc[A.id.values] = A.f1.values
        return out
    return fn


SOURCES.update({"fc:R39FRI": _r39_f1((FRI,), skip_nows=(787,)), "fc:R39SAT": _r39_f1((SAT,))})


# Round 40 (strict (b)): F1 computed live by methods/flow_f1.py (identical to round 39's cache: max |diff| 0.0).
#   noIsha: cycles whose `now` lies in [isha+10, isha+60] keep v2; jum: F1 also on the Friday 13:07 cycle.
def _f1_live(recordings, skip_nows=(), skip_isha=False):
    def fn() -> pd.Series:
        from methods import flow_f1 as F1M
        out = source("v2").copy()
        p = F1M.predict(source("v2"), list(recordings), skip_nows=skip_nows, skip_isha=skip_isha)
        out.loc[p.index] = p.values
        return out
    return fn


SOURCES.update({"fc:R40NIFRI": _f1_live((FRI,), skip_nows=(787,), skip_isha=True),
                "fc:R40NISAT": _f1_live((SAT,), skip_isha=True),
                "fc:R40JUMFRI": _f1_live((FRI,))})


# Round 41 (strict (b)): Friday mirrors on top of the noIsha mirror (board 0.711).
#   jum: noIsha + F1 on the 13:07 Jumu'ah cycle; g15: noIsha with every F1 gain x 1.5 (13:07 kept at v2).
def _f1_live41(recordings, skip_nows=(), skip_isha=True, mult=1.0):
    def fn() -> pd.Series:
        from methods import flow_f1 as F1M
        out = source("v2").copy()
        g = {k: mult * v for k, v in F1M.F1_GAINS.items()}
        p = F1M.predict(source("v2"), list(recordings), gains=g, skip_nows=skip_nows, skip_isha=skip_isha)
        out.loc[p.index] = p.values
        return out
    return fn


SOURCES.update({"fc:R41JUMFRI": _f1_live41((FRI,)),
                "fc:R41G15FRI": _f1_live41((FRI,), skip_nows=(787,), mult=1.5),
                "fc:R42GOPTFRI": _f1_live41((FRI,), skip_nows=(787,), mult=3.0)})


def _r42_im_line(base: str, recordings):
    """Round 42 addendum 2: missing rows of cameras I-M (scored, probe_r42_fri_im_x5) = the straight line over the gap
    (linear interpolation of the camera's released values; the same recipe as the organizers' reference, computed from the
    released table by evaluation.released_references). I-M test-week check (methods/r42_im_eval.py): line 1.000 vs our
    CDH mix 1.009 (Fri 18) / 1.023 (Sat 19), v2 1.040 / 1.054."""
    def fn() -> pd.Series:
        out = source(base).copy()
        h = holes()
        g = h[h.recording.isin(recordings) & (h.kind == "missing") & ~h.unit.isin(_SCORED_UNITS)]
        assert np.isfinite(g.reference).all() and set(g.id) <= set(out.index)
        out.loc[g.id.values] = g.reference.values
        return out
    return fn


SOURCES.update({"miss:R42IMF": _r42_im_line("miss:X22F", (FRI,))})


# Round 44 (board tests, each a single change on top of sub_r42_fri_flow_gopt, 0.702). Every rule applies the same way to the
# Saturday rows (a Friday verdict transfers), so each source takes the recordings it acts on.
def _f1_class(h: pd.DataFrame) -> np.ndarray:
    """rows of the F1 class: cameras A/E/F with the target minute in the after phase (flow_f1.phase_of); F1 moves them, or
    leaves them at v2 on purpose (Isha cycle, Friday 13:07). Everything else is the REST class of the BCT."""
    from methods import flow_f1 as F1M
    ph = np.array([F1M.phase_of(d, w, int(t)) for d, w, t in zip(h.day, h.weekday, h.minute_of_day)])
    return (h.unit.isin(list(F1M.UP)).values & (ph == "after"))


def _r44_rest(base: str, recordings, k: float, skip_nows=()):
    """Round 44 test 1/2: forecast rows of the REST class (not A/E/F-after-phase, not a skipped cycle such as Friday 13:07),
    all 13 cameras including I-M, x k; F1 rows, the Isha cycle's A/E/F rows and the skipped cycles unchanged."""
    def fn() -> pd.Series:
        out = source(base).copy()
        h = holes()
        g = h[h.recording.isin(recordings) & (h.kind == "forecast")]
        rest = ~_f1_class(g) & ~g.now_minute_of_day.astype(int).isin(list(skip_nows)).values
        ids = g.id.values[rest]
        out.loc[ids] = out.loc[ids].values * k
        return out
    return fn


def _r44_missnet_aef(base: str, recordings, lam=0.5, b=0.75):
    """Round 44 test 3: missing rows of cams A/E/F = (1 - lam) x base + lam x NET, NET = line x exp(b x mean_c log(V_c(t) /
    line_c(t))) over the other A/E/F cameras released at t and at both gap edges (round 43 dep_NEAR, b fitted on J);
    every other missing row unchanged. Reads only the released table (missing holes may use the whole day)."""
    def fn() -> pd.Series:
        from methods import r43_missnet as MN
        out = source(base).copy()
        full, rel, h = ev.load_data()
        for rec in recordings:
            g = h[(h.recording == rec) & (h.kind == "missing") & h.unit.isin(MN.AEF)].reset_index(drop=True)
            q = MN.fill_rows(g, rel[rec].values)
            assert np.abs(q.line.values - g.reference.values).max() < 1e-6, "line != the organizers' reference"
            net = q.line.values * np.exp(b * q.dep_NEAR.values)
            out.loc[g.id.values] = (1 - lam) * out.loc[g.id.values].values + lam * net
        return out
    return fn


def _r44_hfg(base: str, recordings, units, beta=0.75, mult=1.5, skip_nows=()):
    """Round 44 test 4 (HF-g, direct): hidden-future rows of the hidden cameras `units` x exp(beta x mult x m1), m1 = F1's log
    move at gain x 1 for the same now / horizon / phase (A/E/F crowd move S3 over the last 3 minutes, read at `now`);
    the Isha cycle and skipped nows keep the base. Strict (b): S3 uses rows <= now only (flow_f1.frame)."""
    def fn() -> pd.Series:
        from methods import flow_f1 as F1M
        out = source(base).copy()
        full, rel, h = ev.load_data()
        for rec in recordings:
            g = h[(h.recording == rec) & (h.kind == "hidden-future") & h.unit.isin(list(units))].reset_index(drop=True)
            R = F1M.frame(rel[rec], g)
            gain = np.array([F1M.F1_GAINS.get(("cam_A", p, hb), 0.0) for p, hb in zip(R.phase, R.hb)])
            skip = R.now_minute_of_day.astype(int).isin(list(skip_nows)).values | np.array(
                [F1M.is_isha_now(rel[rec].day, int(n)) for n in R.now_minute_of_day])
            m1 = np.where(skip, 0.0, gain * R.S3.values)
            out.loc[R.id.values] = out.loc[R.id.values].values * np.exp(beta * mult * m1)
        return out
    return fn


def _r46_damp(base: str, recordings, d=1 / 3, nows=(1119,)):
    """Round 46 section 4 option: forecast rows of cameras A/E/F in the cycles `nows` (Saturday Maghrib, now 1119) whose
    prediction is above the last released value (the forecast reference, read at `now`) move to last x (1 + (pred / last - 1)
    x d); falls are left as they are."""
    def fn() -> pd.Series:
        from methods import flow_f1 as F1M
        out = source(base).copy()
        h = holes()
        g = h[h.recording.isin(recordings) & (h.kind == "forecast") & h.unit.isin(list(F1M.UP)) &
              h.now_minute_of_day.isin(list(nows))]
        last = g.reference.values
        p = out.loc[g.id.values].values
        up = np.isfinite(last) & (last > 0) & (p > last)
        out.loc[g.id.values[up]] = last[up] * (1 + (p[up] / last[up] - 1) * d)
        return out
    return fn


SOURCES.update({"fc:R44REST095F": _r44_rest("fc:R42GOPTFRI", (FRI,), 0.95, skip_nows=(787,)),
                "fc:R44REST090F": _r44_rest("fc:R42GOPTFRI", (FRI,), 0.90, skip_nows=(787,)),
                "fc:R44REST105F": _r44_rest("fc:R42GOPTFRI", (FRI,), 1.05, skip_nows=(787,)),
                "miss:R44NETAEFF": _r44_missnet_aef("miss:X22F", (FRI,)),
                "hf:R44HFGF": _r44_hfg("hf:AFRFRI", (FRI,), ("cam_B", "cam_G"), skip_nows=(787,))})


def register_missing(name: str, fn):
    """Add a missing-value source 'miss:<name>' (fn() -> Series id -> people on missing holes)."""
    SOURCES[f"miss:{name}"] = fn


_cache: dict = {}


def source(name: str) -> pd.Series:
    if name not in _cache:
        _cache[name] = SOURCES[name]()
    return _cache[name]


# ---------------------------------------------------------------------------------------
# Adjustments
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rows:
    recording: str
    kind: str
    unit: str

    def ids(self) -> np.ndarray:
        h = holes()
        m = (h.recording == self.recording) & (h.kind == self.kind) & (h.unit == self.unit)
        return h.id[m].values


@dataclass(frozen=True)
class Scale:
    rows: Rows
    factor: float
    why: str = ""

    def apply(self, s: pd.Series) -> pd.Series:
        i = self.rows.ids()
        s.loc[i] = (s.loc[i] * self.factor).round(DECIMALS)
        return s


@dataclass(frozen=True)
class LevelTo:
    rows: Rows
    source: str
    mult: float
    why: str = ""

    def factor(self, s: pd.Series) -> float:
        i = self.rows.ids()
        return float(self.mult * source(self.source).loc[i].sum() / s.loc[i].sum())

    def apply(self, s: pd.Series) -> pd.Series:
        i = self.rows.ids()
        s.loc[i] = (s.loc[i] * self.factor(s)).round(DECIMALS)
        return s


@dataclass(frozen=True)
class CausalGrowthHedge:
    """Saturday D hidden-future rows x m(now), per `now` cycle, computed ONLY from rows allowed for
    a hidden-future hole: Saturday Sep 19 up to `now`, Friday Sep 18 (an earlier day) and the
    training days. m(now) = exp(w x (g_rule(now) - g_B(now))):
      g_rule(now) = D's growth on Fri Sep 18 vs Fri Sep 11 + gap(now)
      gap(now)    = median over A, C, E, F, H of (Saturday growth up to now - Friday growth)
      g_B(now)    = B's Saturday growth up to now (v2 reads D mainly from B)
    w = 0.5: equal trust in the two readings (no data used to set it). Growths: methods/growth.py
    (median of 5-minute-smoothed ratios on prayer-aligned matched minutes)."""
    rows: Rows
    w: float = 0.5
    why: str = ""

    def factors(self, view_fn=None) -> dict:
        from methods import growth as G
        full, rel, h = ev.load_data()
        hist = G.day_grid(full.values())
        Vf, Vs = rel[FRI].values, rel[SAT].values
        H11, H12 = hist["2026-09-11"][1], hist["2026-09-12"][1]
        gF = {c: G.log_growth(Vf, "2026-09-18", H11, "2026-09-11", c)[0] for c in G.GAP_CAMS + ("cam_D",)}
        nows = sorted(h.now_minute_of_day[h.id.isin(self.rows.ids())].unique().astype(int))
        out = {}
        for now in nows:
            V = Vs.copy()
            V[now + 1:] = np.nan                      # never read Saturday after `now`
            if view_fn is not None:                   # scramble audit hook
                V = view_fn(Vs, now)
            gs = {c: G.log_growth(V, "2026-09-19", H12, "2026-09-12", c, upto=now) for c in G.GAP_CAMS + ("cam_B",)}
            diffs = [gs[c][0] - gF[c] for c in G.GAP_CAMS if gs[c][1] >= 10]
            gap = float(np.median(diffs)) if diffs else 0.0
            gB = gs["cam_B"][0] if gs["cam_B"][1] >= 10 else 0.0
            out[now] = float(np.exp(self.w * (gF["cam_D"] + gap - gB)))
        return out

    def apply(self, s: pd.Series) -> pd.Series:
        h = holes().set_index("id")
        f = self.factors()
        i = self.rows.ids()
        s.loc[i] = (s.loc[i] * h.loc[i, "now_minute_of_day"].astype(int).map(f).values).round(DECIMALS)
        return s


# ---------------------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Spec:
    forecast: str = "v2"
    missing: str = "v2"
    hidden: str = "v2"
    hidden_future: str = "v2"
    adjustments: tuple = ()
    purpose: str = ""

    def parts(self) -> dict:
        return {"forecast": self.forecast, "missing": self.missing, "hidden": self.hidden,
                "hidden-future": self.hidden_future}


def compose(spec: Spec) -> pd.Series:
    """Series id -> people (test.csv hole order), parts rounded, adjustments applied in order."""
    h = holes()
    out = pd.Series(np.nan, index=pd.Index(h.id.values, name="id"), name="people")
    for kind, name in spec.parts().items():
        i = h.id[h.kind == kind].values
        out.loc[i] = source(name).reindex(i).round(DECIMALS).values
    for adj in spec.adjustments:
        out = adj.apply(out)
    validate(out)
    return out


def validate(s: pd.Series):
    h = holes()
    assert len(s) == 4457 and s.index.is_unique, "wrong number of ids"
    assert s.index.equals(pd.Index(h.id.values)), "ids not in test.csv order"
    assert np.isfinite(s.values).all(), "non-finite prediction"
    assert (s.values >= 0).all(), "negative prediction"


def to_csv_bytes(s: pd.Series) -> bytes:
    return pd.DataFrame({"id": s.index, "people": s.values}).to_csv(index=False, lineterminator="\n").encode()


def write(name: str, spec: Spec | None = None) -> str:
    spec = spec or SPECS[name]
    path = os.path.join(SUB_DIR, name)
    with open(path, "wb") as f:
        f.write(to_csv_bytes(compose(spec)))
    return path


def changed_rows(a: pd.Series, b: pd.Series) -> pd.Series:
    """Count of rows that differ by more than rounding, per (recording, kind, unit)."""
    h = holes().set_index("id")
    d = (a - b.reindex(a.index)).abs() > 5e-4
    return h.loc[d[d].index].groupby(["recording", "kind", "unit"]).size()


# ---------------------------------------------------------------------------------------
# The files
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class WindowRows:
    """Rows of one (recording, kind, unit) whose minute lies within [Dhuhr + lo, Dhuhr + hi] of the day (our prayer
    formula). Round 14 task D: the Jumu'ah window W-D = Dhuhr -90 .. +90."""
    recording: str
    kind: str
    unit: str
    lo: float = -90.0
    hi: float = 90.0

    def ids(self) -> np.ndarray:
        h = holes()
        m = (h.recording == self.recording) & (h.kind == self.kind) & (h.unit == self.unit)
        g = h[m]
        dh = ev.prayer_times(g.day.iloc[0])["dhuhr"]
        w = (g.minute_of_day >= dh + self.lo) & (g.minute_of_day < dh + self.hi)
        return g.id[w].values


# Round 14 task D (reports/round_14_designs.md, section 3; methods/r14_jumua.py): Friday B/G hidden level in the Jumu'ah
# window from Saturday 19's level / the Saturday-Friday ratio (round 13b SR, variant S1, lambda 0.49), as factors on the
# current W-D level (after the Friday B factor). Computed by `python methods/r14_jumua.py` (1.045061, 1.117406).
JUMUA_B_FACTOR = 1.0451
JUMUA_G_FACTOR = 1.1174
# Round 19 probe P1 (designs amendment 6): G's level-matched own-Saturday-growth factor on sub_r19_fri_cum.csv
# (round 5's B recipe; computed by `python methods/r19_growth.py cum`: 1.0740)
R19_G_FACTOR = 1.0740

FRI_B_HID = Rows(FRI, "hidden", "cam_B")
SAT_D_HID = Rows(SAT, "hidden", "cam_D")
SAT_D_HF = Rows(SAT, "hidden-future", "cam_D")

ADJ_FRI_B = Scale(FRI_B_HID, FRI_B_FACTOR, "Friday B level: B did not grow with D in the test week "
                                           "(board-confirmed by probe_r5_friB_level, hidden -0.028)")
ADJ_SAT_D = (LevelTo(SAT_D_HID, "v2", SAT_D_MULT, "Saturday D level hedge: mean = v2 x 1.07, H6's shape"),
             Scale(SAT_D_HF, SAT_D_MULT, "Saturday D hidden-future: v2 x 1.07"))

ADJ_JUMUA_B = Scale(WindowRows(FRI, "hidden", "cam_B"), JUMUA_B_FACTOR, "Friday B hidden, Jumu'ah window: SR level (task D)")
ADJ_JUMUA_G = Scale(WindowRows(FRI, "hidden", "cam_G"), JUMUA_G_FACTOR, "Friday G hidden, Jumu'ah window: SR level (task D)")

ADJ_SAT_D_CAUSAL = (LevelTo(SAT_D_HID, "v2", SAT_D_MULT, "Saturday D level hedge: mean = v2 x 1.07, H6's shape"),
                    CausalGrowthHedge(SAT_D_HF, 0.5, "Saturday D hidden-future: causal per-cycle growth hedge"))

from methods.hfog import HidOG as _HidOG  # noqa: E402

SPECS = {
    "sub_r5_h6_friB.csv": Spec(hidden="H6", adjustments=(ADJ_FRI_B,),
                               purpose="SAFE: only board-confirmed changes vs v2 (H6 hidden, Friday B level)"),
    "sub_r5_h6_friB_satD.csv": Spec(hidden="H6", adjustments=(ADJ_FRI_B,) + ADJ_SAT_D,
                                    purpose="SATURDAY HEDGE: the safe file + Saturday D level x 1.07"),
    # round 6 files
    "sub_r6_safe_m4.csv": Spec(missing="miss:M4", hidden="H6", adjustments=(ADJ_FRI_B,),
                               purpose="SAFE + missing M4 (50/50 v2 + group) on both days: Friday probe of M4"),
    "sub_r6_hedge_m4.csv": Spec(missing="miss:M4", hidden="H6", adjustments=(ADJ_FRI_B,) + ADJ_SAT_D_CAUSAL,
                                purpose="SATURDAY HEDGE: sub_r6_safe_m4 + Saturday D level (hidden x1.07, "
                                        "hidden-future causal per cycle)"),
    "sub_r6_hedge.csv": Spec(hidden="H6", adjustments=(ADJ_FRI_B,) + ADJ_SAT_D_CAUSAL,
                             purpose="SATURDAY HEDGE without M4 (fallback if the board contradicts M4)"),
    # round 7 files
    "sub_r7_safe.csv": Spec(missing="miss:M4AEF", hidden="H6", hidden_future="HFMIX", adjustments=(ADJ_FRI_B,),
                            purpose="sub_r6_safe_m4 + hidden-future HF-MIX + missing M4 with the A/E/F missing "
                                    "model (both days): candidate SAFE pick"),
    "sub_r7_hedge.csv": Spec(missing="miss:M4AEF", hidden="H6", hidden_future="HFMIX",
                             adjustments=(ADJ_FRI_B,) + ADJ_SAT_D_CAUSAL,
                             purpose="sub_r7_safe + Saturday D hedge (as sub_r6_hedge_m4): candidate HEDGE pick"),
    "sub_r7_safe_noext.csv": Spec(missing="miss:M4AEF", hidden="H6", adjustments=(ADJ_FRI_B,),
                                  purpose="ALTERNATIVE to sub_r7_safe without any pretrained model: sub_r6_safe_m4 + "
                                          "missing M4 with the A/E/F missing model only"),
    "sub_r7_hedge_noext.csv": Spec(missing="miss:M4AEF", hidden="H6", adjustments=(ADJ_FRI_B,) + ADJ_SAT_D_CAUSAL,
                                   purpose="ALTERNATIVE to sub_r7_hedge without any pretrained model"),
    "probe_r7_fc_chronos2.csv": Spec(forecast="fc:C2", missing="miss:M4", hidden="H6", adjustments=(ADJ_FRI_B,),
                                     purpose="DIAGNOSTIC: sub_r6_safe_m4 with forecast = Chronos-2 zero-shot "
                                             "(no prayer information); never a final pick"),
    # round 10 files: sub_r6_safe_m4 + round 9's miss:CDH + round 10's LV-CL (Saturday D hidden shape)
    "sub_r10_combined.csv": Spec(missing="miss:CDH", hidden="H6LV", adjustments=(ADJ_FRI_B,),
                                 purpose="COMBINED (round 10): sub_r6_safe_m4 + missing CDH (both days) + "
                                         "Saturday D hidden block level LV-CL (day level unchanged)"),
    "sub_r10_hedge.csv": Spec(missing="miss:CDH", hidden="H6LV", adjustments=(ADJ_FRI_B,) + ADJ_SAT_D_CAUSAL,
                              purpose="SATURDAY HEDGE twin of sub_r10_combined: + Saturday D level (hidden mean "
                                      "= v2 x 1.07 with LV-CL's shape; hidden-future causal per-cycle factor)"),
    # round 11 probe P1 (designs section 7): per kind the FM design with the best Saturday bench-of-record
    # ratio (methods/r11_files.choose_p1 checks this choice); no v2 / H6 / M4 part, no level factor
    "probe_r11_fm_only.csv": Spec(forecast="fm:FT-F5", missing="fm:FM-M2", hidden="fm:FM-H1",
                                  hidden_future="fm:FT-HF",
                                  purpose="PROBE (round 11, P1): foundation-model (Chronos-2) designs only: forecast "
                                          "FT-F5, missing FM-M2, hidden FM-H1, hidden-future FT-HF; never a final pick"),
    # round 11 probe P2 (reports/round_11_designs.md, section 7)
    "probe_r11_lvcl_fri.csv": Spec(missing="miss:CDH", hidden="H6LVALL", adjustments=(ADJ_FRI_B,),
                                   purpose="PROBE (round 11, P2): sub_r10_combined with LV-CL's block level also on "
                                           "Friday cam_B / cam_G hidden rows; Saturday rows identical"),
    # round 12 files: sub_r10_combined / sub_r10_hedge with the Saturday forecast rows replaced (COMB)
    "sub_r12_combined.csv": Spec(forecast="fc:R12", missing="miss:CDH", hidden="H6LV", adjustments=(ADJ_FRI_B,),
                                 purpose="COMBINED (round 12): sub_r10_combined + Saturday forecast COMB (post-prayer "
                                         "model PP x surge template SS-G, exit windows); Friday rows identical"),
    "sub_r12_hedge.csv": Spec(forecast="fc:R12", missing="miss:CDH", hidden="H6LV",
                              adjustments=(ADJ_FRI_B,) + ADJ_SAT_D_CAUSAL,
                              purpose="SATURDAY HEDGE twin of sub_r12_combined (= sub_r10_hedge + the same Saturday "
                                      "forecast rows)"),
    # round 12b / 12c (after the public scores of sub_r10_combined 0.759 and probe_r11_lvcl_fri 0.750):
    # built on probe_r11_lvcl_fri.csv (LV-CL block level on every hidden camera)
    "sub_r12b_combined.csv": Spec(forecast="fc:R12B", missing="miss:CDH", hidden="H6LVALL", adjustments=(ADJ_FRI_B,),
                                  purpose="COMBINED (round 12b): probe_r11_lvcl_fri + forecast COMB on BOTH days "
                                          "(cams A-H); (public - 0.750) x 4 = COMB's Friday forecast change"),
    "sub_r12b_hedge.csv": Spec(forecast="fc:R12B", missing="miss:CDH", hidden="H6LVALL",
                               adjustments=(ADJ_FRI_B,) + ADJ_SAT_D_CAUSAL,
                               purpose="SATURDAY HEDGE twin of sub_r12b_combined (+ Saturday D hedge as sub_r12_hedge)"),
    "sub_r12c_combined.csv": Spec(forecast="fc:R12", missing="miss:CDH", hidden="H6LVALL", adjustments=(ADJ_FRI_B,),
                                  purpose="FALLBACK (round 12c): Friday rows of probe_r11_lvcl_fri + Saturday rows of "
                                          "sub_r12_combined (COMB on Saturday only)"),
    "sub_r12c_hedge.csv": Spec(forecast="fc:R12", missing="miss:CDH", hidden="H6LVALL",
                               adjustments=(ADJ_FRI_B,) + ADJ_SAT_D_CAUSAL,
                               purpose="SATURDAY HEDGE twin of sub_r12c_combined"),
    # round 13 COMB probe (designs section 1): the 0.750 file + COMB on Friday rows outside the Jumu'ah window
    "probe_r13_comb_nojumua.csv": Spec(forecast="fc:R13NJ", missing="miss:CDH", hidden="H6LVALL", adjustments=(ADJ_FRI_B,),
                                       purpose="PROBE (round 13): probe_r11_lvcl_fri + COMB on Friday forecast rows outside "
                                               "the Jumu'ah window (target within Dhuhr -90..+90 excluded); Saturday "
                                               "identical; (score - 0.750) x 4 = COMB's change on Friday's ordinary hours"),
    # round 13 no-COMB base (designs section 1, my rule): the 0.750 file + the Saturday D hedge; Saturday rows =
    # sub_r10_hedge's, Friday rows = probe_r11_lvcl_fri's
    "sub_r13_nocomb_hedge.csv": Spec(missing="miss:CDH", hidden="H6LVALL", adjustments=(ADJ_FRI_B,) + ADJ_SAT_D_CAUSAL,
                                     purpose="SATURDAY HEDGE twin of probe_r11_lvcl_fri (no COMB on Saturday): Friday "
                                             "rows = the 0.750 file, Saturday rows = sub_r10_hedge"),
    # round 13b Friday-only file (designs section 5): the 0.750 file + AFR on Friday B/G hidden-future rows; Saturday identical
    "sub_r13b_fri_hf.csv": Spec(missing="miss:CDH", hidden="H6LVALL", hidden_future="hf:AFRFRI", adjustments=(ADJ_FRI_B,),
                                purpose="FRIDAY-ONLY (round 13b, public rank only): probe_r11_lvcl_fri + AFR on the Friday cam_B / "
                                        "cam_G hidden-future rows; Saturday identical; (score - 0.750) x 4 = AFR's Friday HF change"),
    # round 14 task D (designs section 3): Friday-only, the 0.735 file + the Jumu'ah-window level of Friday B/G hidden
    "sub_r14_fri_jumua.csv": Spec(missing="miss:CDH", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                  adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                  purpose="FRIDAY-ONLY (round 14 task D): sub_r13b_fri_hf + Friday B/G hidden level in the "
                                          "Jumu'ah window (SR from Sat 19); Saturday identical; (score - 0.735) x 4 = the "
                                          "Friday hidden change"),
    # round 16 idea B1, Friday mirror (designs 2.3, 5.1.4): Friday-only, the 0.734 file + B1's minute shape on Friday B/G hidden
    "sub_r16_fri_b1.csv": Spec(missing="miss:CDH", hidden="H6LVB1F", hidden_future="hf:AFRFRI",
                               adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                               purpose="FRIDAY-ONLY (round 16 B1): sub_r14_fri_jumua + Friday B/G hidden minute shape inside "
                                       "each afternoon/evening block from Saturday 19's B/G through the big anchors (block "
                                       "sums kept); Saturday identical; (score - 0.734) x 4 = the Friday hidden change"),
    # round 18 probe 1 (designs section 1): Friday-only, the 0.734 file with the Friday hidden-future rows = the board's reference
    "probe_r18_fri_hfref.csv": Spec(missing="miss:CDH", hidden="H6LVALL", hidden_future="hf:REFFRI",
                                    adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                    purpose="PROBE (round 18, P1): sub_r14_fri_jumua with the 322 Friday cam_B / cam_G hidden-future "
                                            "rows = the board's hidden-future reference (ratio 1 by definition); Saturday identical; "
                                            "r_HF = 1 - 4 (score - 0.734); never a final pick"),
    # round 19 (designs amendment 5): Friday-only files on the 0.734 file; Saturday rows identical
    "sub_r19_fri_cum.csv": Spec(missing="miss:CDH", hidden="H6LVH10F", hidden_future="hf:R20FRI",
                                adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                purpose="FRIDAY-ONLY (round 19 cumulative): sub_r14_fri_jumua + Friday B/G hidden block level "
                                        "H10 + 9-minute smoothing H5b (window levels kept) + Friday B/G hidden-future 0.8 AFR + "
                                        "0.2 reference at now; Saturday identical"),
    "probe_r19_fri_g.csv": Spec(missing="miss:CDH", hidden="H6LVH10F", hidden_future="hf:R20FRI",
                                adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G,
                                             Scale(Rows(FRI, "hidden", "cam_G"), R19_G_FACTOR,
                                                   "Friday G hidden level from G's own Saturday growth (round 19 H1)")),
                                purpose="PROBE (round 19, P1): sub_r19_fri_cum with Friday cam_G hidden x 1.0740; (score - cum) x 4 "
                                        "= the hidden change from G's level; never a final pick"),
    "sub_r19_fri_hid.csv": Spec(missing="miss:CDH", hidden="H6LVH10F", hidden_future="hf:AFRFRI",
                                adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                purpose="FRIDAY-ONLY (round 19, hidden only): sub_r14_fri_jumua + the round 19 Friday B/G hidden "
                                        "rows; (score - 0.734) x 4 = the Friday hidden change"),
    # round 20 (reports/round_20_report.md): the fresh model combined per kind; Friday base = sub_r14_fri_jumua
    "sub_r20_main.csv": Spec(missing="miss:X20S", hidden="H20SD", hidden_future="hf:X20M",
                             adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                             purpose="MAIN (round 20): sub_r14_fri_jumua + fresh-model combinations: Friday B/G hidden-future "
                                     "0.75 AFR + 0.25 fresh; Saturday D hidden 0.65 LV-CL + 0.35 fresh, D hidden-future 0.55 v2 + "
                                     "0.45 fresh, Saturday missing A-H 0.8 CDH + 0.2 fresh; (score - 0.734) x 4 = the Friday "
                                     "hidden-future change"),
    "sub_r20_main_hedge.csv": Spec(missing="miss:X20S", hidden="H20SD", hidden_future="hf:X20M",
                                   adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G,
                                                Scale(SAT_D_HID, SAT_D_MULT, "Saturday D hidden x 1.07 (hedge twin)"),
                                                Scale(SAT_D_HF, SAT_D_MULT, "Saturday D hidden-future x 1.07 (hedge twin)")),
                                   purpose="HEDGE TWIN of sub_r20_main: Saturday D hidden and hidden-future x 1.07"),
    "sub_r20_sat.csv": Spec(missing="miss:X20S", hidden="H20SD", hidden_future="hf:X20S",
                            adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                            purpose="SATURDAY-ONLY FALLBACK (round 20): Friday rows = sub_r14_fri_jumua (public must be "
                                    "exactly 0.734), Saturday rows = sub_r20_main's"),
    "sub_r20_sat_hedge.csv": Spec(missing="miss:X20S", hidden="H20SD", hidden_future="hf:X20S",
                                  adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G,
                                               Scale(SAT_D_HID, SAT_D_MULT, "Saturday D hidden x 1.07 (hedge twin)"),
                                               Scale(SAT_D_HF, SAT_D_MULT, "Saturday D hidden-future x 1.07 (hedge twin)")),
                                  purpose="HEDGE TWIN of sub_r20_sat (Friday rows = sub_r14_fri_jumua; public must be 0.734)"),
    "sub_r20_fri_on19.csv": Spec(missing="miss:CDH", hidden="H6LVH10F", hidden_future="hf:X20F19",
                                 adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                 purpose="FRIDAY-ONLY (round 20): sub_r19_fri_cum + Friday B/G hidden-future 0.8 x (its rows) + "
                                         "0.2 fresh; Saturday identical to the safe pick; (score - cum) x 4 = the fresh HF change"),
    # round 21 (reports/round_21_designs.md): Friday readings on the safe pick (Saturday rows byte-identical to it) ...
    "sub_r21_fri_miss.csv": Spec(missing="miss:X21F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                 adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                 purpose="FRIDAY MIRROR (round 21 P1): sub_r14_fri_jumua + Friday missing A-H 0.8 CDH + 0.2 fresh "
                                         "(the Friday version of the Saturday missing mix); (score - 0.734) x 4 = the change"),
    "sub_r21_fri_hshape.csv": Spec(missing="miss:CDH", hidden="H21FS", hidden_future="hf:AFRFRI",
                                   adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                   purpose="FRIDAY MIRROR (round 21 P2): sub_r14_fri_jumua + Friday B/G hidden 0.65 ours + 0.35 fresh "
                                           "shape-only (window sums kept); (score - 0.734) x 4 = the change"),
    "probe_r21_fri_hf092.csv": Spec(missing="miss:CDH", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                    adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G,
                                                 Scale(Rows(FRI, "hidden-future", "cam_B"), R21_HF_PROBE, "HF level probe"),
                                                 Scale(Rows(FRI, "hidden-future", "cam_G"), R21_HF_PROBE, "HF level probe")),
                                    purpose="PROBE (round 21 P3): sub_r14_fri_jumua with Friday B/G hidden-future x 0.92 (one global "
                                            "level factor); never a final pick; (score - 0.734) x 4 = the change"),
    # ... and the Saturday candidate files: Friday rows byte-identical to sub_r14_fri_jumua (public must be exactly 0.734)
    "sub_r21_sat_m.csv": Spec(missing="miss:X20S", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                              adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                              purpose="SATURDAY (round 21): safe pick + Saturday missing A-H 0.8 CDH + 0.2 fresh"),
    "sub_r21_sat_m_hedge.csv": Spec(missing="miss:X20S", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                    adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G) + ADJ_SAT_D_CAUSAL,
                                    purpose="HEDGE TWIN of sub_r21_sat_m (Saturday D as sub_r13_nocomb_hedge)"),
    "sub_r21_sat_h.csv": Spec(missing="miss:CDH", hidden="H21SD", hidden_future="hf:AFRFRI",
                              adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                              purpose="SATURDAY (round 21): safe pick + Saturday D hidden 0.65 ours + 0.35 fresh shape-only"),
    "sub_r21_sat_h_hedge.csv": Spec(missing="miss:CDH", hidden="H21SD", hidden_future="hf:AFRFRI",
                                    adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G) + ADJ_SAT_D_CAUSAL,
                                    purpose="HEDGE TWIN of sub_r21_sat_h"),
    "sub_r21_sat_mh.csv": Spec(missing="miss:X20S", hidden="H21SD", hidden_future="hf:AFRFRI",
                               adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                               purpose="SATURDAY (round 21): safe pick + both Saturday changes (missing mix, D hidden shape mix)"),
    "sub_r21_sat_mh_hedge.csv": Spec(missing="miss:X20S", hidden="H21SD", hidden_future="hf:AFRFRI",
                                     adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G) + ADJ_SAT_D_CAUSAL,
                                     purpose="HEDGE TWIN of sub_r21_sat_mh"),
    # round 22 (reports/round_22_designs.md, section 4). Friday file: Saturday rows byte-identical to sub_r14_fri_jumua.
    "sub_r22_fri_miss.csv": Spec(missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                 adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                 purpose="FRIDAY (round 22 F1): sub_r14_fri_jumua + Friday missing A-H mixed with the fresh "
                                         "model (0.5 on cam_A / cam_E, 0.2 on the others); the Friday version of the "
                                         "Saturday missing mix; (score - 0.734) x 4 = the Friday missing change"),
    # Saturday candidates: Friday rows byte-identical to sub_r14_fri_jumua (public must be exactly 0.734)
    "sub_r22_sat_m.csv": Spec(missing="miss:X22S", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                              adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                              purpose="SATURDAY (round 22 S1): safe pick + the round 22 Saturday missing mix"),
    "sub_r22_sat_mh_hedge.csv": Spec(missing="miss:X22S", hidden="H21SD", hidden_future="hf:AFRFRI",
                                     adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G) + ADJ_SAT_D_CAUSAL,
                                     purpose="SATURDAY (round 22 S2): sub_r21_sat_h_hedge (Saturday D at the hedge level "
                                             "with the fresh shape mix) + the round 22 Saturday missing mix"),
    # Friday display file, to upload only if F1 and the P3 probe are both confirmed (designs section 5)
    "sub_r22_fri_miss_hf092.csv": Spec(missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                       adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G,
                                                    Scale(Rows(FRI, "hidden-future", "cam_B"), R21_HF_PROBE, "HF level (P3)"),
                                                    Scale(Rows(FRI, "hidden-future", "cam_G"), R21_HF_PROBE, "HF level (P3)")),
                                       purpose="FRIDAY DISPLAY (round 22 F3): sub_r22_fri_miss + Friday B/G hidden-future x 0.92 "
                                               "(= probe_r21_fri_hf092's rows); Saturday rows = the safe pick's"),
    # round 28 task C (CANDIDATE, not uploaded, needs my explicit decision): pick 2 + Saturday imam exit timing
    "sub_r28_sat_mh_imam_hedge.csv": Spec(forecast="fc:R28IMAM", missing="miss:X22S", hidden="H21SD", hidden_future="hf:AFRFRI",
                                          adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G) + ADJ_SAT_D_CAUSAL,
                                          purpose="SATURDAY (round 28 C, candidate): sub_r22_sat_mh_hedge + imam-aware exit "
                                                  "timing on Saturday forecast rows in exit windows; Friday rows identical "
                                                  "(public must be 0.734)"),
    # round 29 F1 (Friday, single-change uploads against sub_r22_fri_miss = 0.724; Saturday rows = the safe pick's)
    "sub_r29_fri_jum.csv": Spec(forecast="fc:R29JUM", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                purpose="FRIDAY (round 29 F1): sub_r22_fri_miss + the 13:07-cycle forecast rows from v2 with Fri 18's "
                                        "Jumu'ah clock moved to the onset observed before now (+6.19 min); (score - 0.724) x 4 = "
                                        "the Friday forecast change"),
    "sub_r29_fri_jum_hf.csv": Spec(forecast="fc:R29JUM", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:R29JUM",
                                   adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                   purpose="FRIDAY (round 29 F1b): sub_r29_fri_jum + the 13:07-cycle B/G hidden-future rows from AFR "
                                           "under the same moved clock; (score - score(sub_r29_fri_jum)) x 4 = the HF change"),
    "sub_r29_sat_m_imam.csv": Spec(forecast="fc:R28IMAM", missing="miss:X22S", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                   adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                   purpose="SATURDAY (round 29 S1, pick-1 twin, conditional): sub_r22_sat_m + the round 28 imam exit "
                                           "timing on Saturday forecast rows in exit windows; Friday rows identical (public must be 0.734)"),
    "probe_r29_fri_imam.csv": Spec(forecast="fc:R29F3", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                   adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                   purpose="FRIDAY PROBE (round 29 F3): sub_r22_fri_miss + Friday Asr exit-window forecast rows from v2 "
                                           "with the Asr clock moved +5.25 min (Al-Hudhaifi's Isha pace); (score - 0.724) x 4 = the "
                                           "forecast change"),
    "sub_r30_fri_fmhf.csv": Spec(missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:R30FM",
                                 adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                 purpose="FRIDAY (round 30 3c): sub_r22_fri_miss + Friday B/G hidden-future = 50/50 log blend of AFR "
                                         "and fine-tuned Chronos-2 (FT-HF5); (score - 0.724) x 4 = the HF change"),
    "sub_r30_fri_fmfc.csv": Spec(forecast="fc:R30FM", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                 adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                 purpose="FRIDAY (round 30 3c): sub_r22_fri_miss + Friday forecast A-H = 50/50 log blend of v2 and "
                                         "fine-tuned Chronos-2 (FT-F5); (score - 0.724) x 4 = the forecast change"),
    "sub_r32_fri_crowd.csv": Spec(forecast="fc:R32CROWDFRI", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                  adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                  purpose="FRIDAY MIRROR (round 32): sub_r22_fri_miss + Friday A/E/F forecast = one-crowd B2; "
                                          "(score - 0.724) x 4 = the Friday forecast change"),
    "sub_r32_sat_mh_crowd_hedge.csv": Spec(forecast="fc:R32CROWDSAT", missing="miss:X22S", hidden="H21SD", hidden_future="hf:AFRFRI",
                                           adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G) + ADJ_SAT_D_CAUSAL,
                                           purpose="SATURDAY (round 32): sub_r22_sat_mh_hedge + Saturday A/E/F forecast = one-crowd "
                                                   "B2; Friday rows identical (public must be exactly 0.734)"),
    "sub_r36_fri_a.csv": Spec(forecast="fc:R36AFRI", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                              adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                              purpose="FRIDAY MIRROR (round 36, interpretation (a)): sub_r22_fri_miss + Friday forecast = v2 "
                                      "blended with the per-recording curve; 13:07 cycle unchanged"),
    "sub_r36_sat_m_a.csv": Spec(forecast="fc:R36ASAT", missing="miss:X22S", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                purpose="SATURDAY (round 36, (a)): sub_r22_sat_m + Saturday forecast (a); Friday rows identical (0.734)"),
    "sub_r36_sat_mh_a_hedge.csv": Spec(forecast="fc:R36ASAT", missing="miss:X22S", hidden="H21SD", hidden_future="hf:AFRFRI",
                                       adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G) + ADJ_SAT_D_CAUSAL,
                                       purpose="SATURDAY (round 36, (a)): sub_r22_sat_mh_hedge + Saturday forecast (a); Friday rows "
                                               "identical (0.734)"),
    # round 39 (strict (b)): A/E/F crowd-momentum forecast in the after phase
    "sub_r39_fri_flow.csv": Spec(forecast="fc:R39FRI", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                 adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                 purpose="FRIDAY MIRROR (round 39, strict (b)): sub_r22_fri_miss + Friday forecast = v2 x "
                                         "exp(g x S3) in the after phase on A/E/F; 13:07 cycle unchanged"),
    "sub_r39_sat_m_flow.csv": Spec(forecast="fc:R39SAT", missing="miss:X22S", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                   adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                   purpose="SATURDAY (round 39, conditional pick 1): sub_r22_sat_m + Saturday forecast flow "
                                           "change; Friday rows identical (0.734)"),
    "sub_r39_sat_mh_flow_hedge.csv": Spec(forecast="fc:R39SAT", missing="miss:X22S", hidden="H21SD", hidden_future="hf:AFRFRI",
                                          adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G) + ADJ_SAT_D_CAUSAL,
                                          purpose="SATURDAY (round 39, conditional pick 2): sub_r22_sat_mh_hedge + Saturday "
                                                  "forecast flow change; Friday rows identical (0.734)"),
    # round 40: single-variable measurements against the r39 mirror (0.714) and the noIsha Saturday twins
    "sub_r40_fri_flow_noisha.csv": Spec(forecast="fc:R40NIFRI", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                 adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                 purpose="FRIDAY MIRROR (round 40): sub_r39_fri_flow without the Isha cycle (20:25 kept at "
                                         "v2); 13:07 unchanged"),
    "sub_r40_fri_flow_jum.csv": Spec(forecast="fc:R40JUMFRI", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                 adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                 purpose="FRIDAY MIRROR (round 40): sub_r39_fri_flow + F1 on the 13:07 Jumu'ah cycle"),
    "sub_r40_sat_m_flow_noisha.csv": Spec(forecast="fc:R40NISAT", missing="miss:X22S", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                          adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                          purpose="SATURDAY (round 40, conditional pick 1): sub_r22_sat_m + Saturday F1 without "
                                                  "the Isha cycle; Friday rows identical (0.734)"),
    "sub_r40_sat_mh_flow_noisha_hedge.csv": Spec(forecast="fc:R40NISAT", missing="miss:X22S", hidden="H21SD", hidden_future="hf:AFRFRI",
                                                 adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G) + ADJ_SAT_D_CAUSAL,
                                                 purpose="SATURDAY (round 40, conditional pick 2): sub_r22_sat_mh_hedge + Saturday "
                                                         "F1 without the Isha cycle; Friday rows identical (0.734)"),
    # round 41: Friday mirrors on top of sub_r40_fri_flow_noisha (0.711)
    "sub_r41_fri_flow_noisha_jum.csv": Spec(forecast="fc:R41JUMFRI", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                            adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                            purpose="FRIDAY MIRROR (round 41): sub_r40_fri_flow_noisha + F1 on the 13:07 Jumu'ah cycle"),
    "sub_r41_fri_flow_g15.csv": Spec(forecast="fc:R41G15FRI", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                     adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                     purpose="FRIDAY MIRROR (round 41): sub_r40_fri_flow_noisha with every F1 gain x 1.5 "
                                             "(13:07 and Isha kept at v2)"),
    "sub_r42_fri_flow_gopt.csv": Spec(forecast="fc:R42GOPTFRI", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                      adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                      purpose="FRIDAY MIRROR (round 42): sub_r40_fri_flow_noisha with every F1 gain x 3.0 "
                                              "(the cap; 13:07 and Isha kept at v2)"),
    "sub_r42_fri_im.csv": Spec(forecast="fc:R41G15FRI", missing="miss:R42IMF", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                               adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                               purpose="FRIDAY MIRROR (round 42 addendum 2): sub_r41_fri_flow_g15 with the 44 Friday cam_I..M "
                                       "missing rows = the straight line (I-M forecast kept at v2: nothing beat it on the I-M check)"),
    # round 44: single-change board tests on top of sub_r42_fri_flow_gopt (0.702); rules in the prediction log
    "sub_r44_fri_rest095.csv": Spec(forecast="fc:R44REST095F", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                    adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                    purpose="FRIDAY BOARD TEST 1 (round 44): gopt with every REST-class forecast row (all 13 cameras, "
                                            "not A/E/F after phase, not 13:07) x 0.95"),
    "sub_r44_fri_rest090.csv": Spec(forecast="fc:R44REST090F", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                    adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                    purpose="FRIDAY BOARD TEST 2a (round 44, only if test 1 <= 0.699): REST x 0.90"),
    "sub_r44_fri_rest105.csv": Spec(forecast="fc:R44REST105F", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                    adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                    purpose="FRIDAY BOARD TEST 2b (round 44, only if test 1 >= 0.704): REST x 1.05"),
    "sub_r44_fri_missnet_aef.csv": Spec(forecast="fc:R42GOPTFRI", missing="miss:R44NETAEFF", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                        adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                        purpose="FRIDAY BOARD TEST 3 (round 44): gopt with the Friday A/E/F missing rows = 50/50 X22 + "
                                                "camera-network fill"),
    "sub_r44_fri_hfg.csv": Spec(forecast="fc:R42GOPTFRI", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:R44HFGF",
                                adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                purpose="FRIDAY BOARD TEST 4 (round 44): gopt with the Friday B/G hidden-future rows x "
                                        "exp(0.75 x 1.5 x m1) (HF-g, direct)"),
    # round 46: Friday mirror of the own-growth level on HIDDEN rows (G only: B is already at that level, factor x1.002)
    "sub_r46_fri_hidog.csv": Spec(forecast="fc:R42GOPTFRI", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                  adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G, _HidOG(FRI, "cam_G")),
                                  purpose="FRIDAY BOARD TEST (round 46): gopt with the Friday G hidden rows outside the Jumu'ah window "
                                          "at the own-growth level (one day-level factor)"),
    "probe_r29_fri_ref1307.csv": Spec(forecast="fc:P29REF", missing="miss:X22F", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                      adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                      purpose="FRIDAY PROBE (round 29 P1, conditional): sub_r22_fri_miss with the 13:07-cycle "
                                              "forecast rows = the forecast reference; (score - 0.724) x 4 = v2's gain in that window"),
    # round 5 files, rebuilt by the same composer as a cross-check of the parts
    "sub_r5_hf.csv": Spec(hidden_future="C2", purpose="round 5: hidden-future = C2"),
    "sub_r5_full.csv": Spec(hidden="H6", hidden_future="C2", purpose="round 5: H6 + C2"),
}


# Round 44 base final pair (no board test accepted; written by methods/r44_final.py on Nov 19 with default flags), kept as fixed
# specs so it stays reproducible; the round-46 HF-OG pair sub_r46_final_pick1/2 (built outside compose, value-identical to
# r44_final.py --hfog shrunk) differs from it only on the 162 Saturday D hidden-future rows.
SOURCES.update({"fc:R44P1SAT": _f1_live41((SAT,), mult=1.5), "fc:R44P2SAT": _f1_live41((SAT,), mult=3.0),
                "miss:R44IMS": _r42_im_line("miss:X22S", (SAT,))})
SPECS.update({
    "sub_r44_final_pick1.csv": Spec(forecast="fc:R44P1SAT", missing="miss:R44IMS", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                                    adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G),
                                    purpose="ROUND 44 BASE PICK 1: F1 x1.5 + I-M missing line; D as round 22"),
    "sub_r44_final_pick2_hedge.csv": Spec(forecast="fc:R44P2SAT", missing="miss:R44IMS", hidden="H21SD", hidden_future="hf:AFRFRI",
                                          adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G) + ADJ_SAT_D_CAUSAL,
                                          purpose="ROUND 44 BASE PICK 2: F1 x3 + I-M missing line + D hedge"),
})


# >>> R44 FINAL (written by methods/r44_final.py; options: rest=none k=0.95 missnet=none hfg=none hfog=shrunk d1=1.08 d2=1.2 damp=p2 damp_d=0.3333)
from methods.hfog import HFOG  # noqa: E402
SOURCES.update({
    "fc:FIN1SAT0": _f1_live41((SAT,), mult=1.5),
    "miss:FIN1S0": _r42_im_line("miss:X22S", (SAT,)),
    "fc:FIN2SAT0": _f1_live41((SAT,), mult=3.0),
    "fc:FIN2SAT2": _r46_damp("fc:FIN2SAT0", (SAT,), 0.3333333333333333),
    "miss:FIN2S0": _r42_im_line("miss:X22S", (SAT,)),
})
SPECS.update({
    "sub_r46_pick1_final.csv": Spec(forecast="fc:FIN1SAT0", missing="miss:FIN1S0", hidden="H6LVALL", hidden_future="hf:AFRFRI",
                     adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G, LevelTo(SAT_D_HID, "H6LVALL", 1.08, "pick 1 hidden-D level x d1"), HFOG(SAT, "cam_D")),
                     purpose="FINAL PICK 1: F1 gains x 1.5 (noIsha); I-M missing = straight line; D hidden H6LVALL x 1.080; D HF v2; then HF-OG on the D hidden-future rows (own-growth level from this file's own HF values, K0 30, clip 0.30)"),
    "sub_r46_pick2_final.csv": Spec(forecast="fc:FIN2SAT2", missing="miss:FIN2S0", hidden="H21SD", hidden_future="hf:AFRFRI",
                     adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G, LevelTo(SAT_D_HID, "H6LVALL", 1.2, "pick 2 hidden-D level x d2 of pick 1's H6LVALL level"), ADJ_SAT_D_CAUSAL[1], HFOG(SAT, "cam_D")),
                     purpose="FINAL PICK 2: F1 gains x 3.0 (noIsha); I-M missing = straight line; Saturday Maghrib-cycle A/E/F forecast rises damped to 0.333; D hidden H21SD shape at x 1.200 of pick 1's H6LVALL level; D HF v2 x causal growth hedge; then HF-OG on the D hidden-future rows (own-growth level from this file's own HF values, K0 30, clip 0.30)"),
})
# <<< R44 FINAL


# Round 12 clean-up (reports/round_12_cleanup.md): never-uploaded, superseded files were deleted. Their
# recipes stay here for the record but are not checked; the round 7 ones need cache/r7_real_ts.pkl, which was
# deleted with them, so they can no longer be rebuilt.
RETIRED = ("sub_r5_h6_friB_satD.csv", "sub_r6_hedge_m4.csv", "sub_r6_hedge.csv", "sub_r7_safe.csv", "sub_r7_hedge.csv",
           "sub_r7_safe_noext.csv", "sub_r7_hedge_noext.csv", "probe_r7_fc_chronos2.csv", "sub_r12_combined.csv",
           "sub_r12_hedge.csv")
RETIRED_SPECS = {_n: SPECS.pop(_n) for _n in RETIRED}


# ---------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------
def check(names=None) -> pd.DataFrame:
    """Rebuild each spec and compare with the file on disk, byte for byte."""
    rows = []
    for name in names or SPECS:
        path = os.path.join(SUB_DIR, name)
        new = to_csv_bytes(compose(SPECS[name]))
        old = open(path, "rb").read() if os.path.exists(path) else b""
        a = compose(SPECS[name])
        b = pd.read_csv(path).set_index("id").people if old else None
        rows.append(dict(file=name, bytes_equal=new == old, n_bytes=len(new),
                         max_abs_diff=float((a - b.reindex(a.index)).abs().max()) if old else np.nan))
    return pd.DataFrame(rows)


def verify_sources() -> dict:
    """Recompute the cached sources from scratch: v2 from V2Algorithm, the `prayer` hidden family
    from HiddenAlgorithm (no partner forecasts needed). Slow (v2 fit: several minutes)."""
    from baselines import V2Algorithm
    from methods import hidden as H
    out = {}
    v2_new = ev.make_submission(lambda s: V2Algorithm(s), decimals=3)
    out["v2_bytes_equal"] = to_csv_bytes(v2_new.set_index("id").people) == open(
        os.path.join(SUB_DIR, "submission_v2.csv"), "rb").read()
    pr = ev.make_submission(lambda s: H.HiddenAlgorithm(s, hidden="prayer", partner_fc=False))
    pr = pr.set_index("id").people
    st = _real_store()
    h = holes()
    ids = h.id[h.kind == "hidden"].values
    out["prayer_max_abs_diff_vs_cache"] = float(np.max(np.abs(pr.reindex(ids).values -
                                                              np.array([st[i]["prayer"] for i in ids]))))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write", nargs="*", default=None)
    ap.add_argument("--verify-sources", action="store_true")
    a = ap.parse_args()
    if a.write is not None:
        for n in a.write:
            print("wrote", write(n))
    if a.check:
        print(check().to_string(index=False))
    if a.verify_sources:
        print(verify_sources())
