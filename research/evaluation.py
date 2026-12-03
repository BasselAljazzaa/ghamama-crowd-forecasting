"""
Local evaluation harness for the Madinah Ethical AI Competition.

It scores any algorithm the way the Kaggle leaderboard does: per-kind MAE ratio against
that kind's reference, mean of the four kinds, cameras A-H only. The real hole layouts of
the test days (Fri Sep 18 = public board, Sat Sep 19 = private board) are transplanted onto
fully observed training days, where the truth is known.

ALGORITHM INTERFACE
-------------------
An algorithm is any object with two methods:

    class MyAlgorithm:
        def fit(self, train: TrainSet) -> None:
            # train.full      dict name -> Recording, fully observed days (truth) allowed in this fold
            # train.released  dict name -> Recording, released-only views (test-like days, holes blank)
            # train.holes     DataFrame of the hole rows of the released recordings (no truth),
            #                 with a 'reference' column computed from released data only
            #                 (our implementation of the organizers' recipes; never the sample)
            # train.target_week  week index of the scored days (ev.week_of(day))
            ...
        def predict(self, rec: Recording, holes: pd.DataFrame) -> array-like:
            # rec    the released view of ONE recording. For forecast / hidden-future holes the
            #        harness passes rec.truncated(now): every value after `now` is removed.
            # holes  columns: id, recording, day, weekday, unit, minute_of_day, kind,
            #        now_minute_of_day, horizon, reference
            # return one finite prediction per hole row, in row order (or a Series indexed by id)
            ...

and you evaluate it with a factory that builds a fresh instance for a given seed:

    import evaluation as ev
    res = ev.evaluate(lambda seed: MyAlgorithm(seed=seed))   # default design: ev.CHOSEN_DESIGN
    res.table          # ratio per layout (Fri = public, Sat = private, All) x kind, plus score
    ev.bootstrap(res)  # uncertainty per kind, resampling the ~55-minute `now` cycles
    ev.compare(res, res_other)   # paired difference of two algorithms (use this to rank them)
    ev.compare_table(res, res_other, "mine", "v1")   # same, readable: kind x (Fri, Sat, All)
    ev.decide(res, res_other, kind="missing")   # the agreed adopt / reject rule
    ev.scramble_audit(lambda seed: MyAlgorithm(seed=seed))   # future rows must not matter
    ev.make_submission(lambda seed: MyAlgorithm(seed=seed), "submissions/my_file.csv")
    ev.log_prediction("my_file.csv", res, note="what changed")  # BEFORE uploading

Rules enforced by construction:
* Week gap: in a fold, fully observed days never come from the target week.
* Leakage guard: forecast / hidden-future holes are predicted from a view truncated at `now`.
* 'reference' (given to algorithms) is computed from released values only, with our own
  implementation of the organizers' recipes. sample_submission.csv is never read on the
  prediction path; load_sample() exists only to reverse-check the recipes.
* Scoring uses 'ref_score': the organizers' reference as the board computes it. Round 11 fix
  (host, forum): the hidden reference is built from RELEASED cells only: the scaled count of the
  best-matching visible camera at that minute, falling back to the next-best camera (each with
  its own ratio fitted on training days) when that cell is blank. The fallback order is the MAE
  ranking of fit_hidden_ranking (real test: D <- B, F, A, G...; B <- D, F, A, E...; G <- E, F, A,
  D...). Hidden-future = that value at `now`, held flat. Rounds 2-10 wrongly used the source's
  unreleased TRUE value (set HIDDEN_REF_SCORE = "truth" to reproduce those numbers). The
  'reference' column given to algorithms is unchanged (primary source, interpolated where blank)
  so that every earlier method and upload file rebuilds identically.
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import pickle
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
CACHE_DIR = os.path.join(ROOT, "cache")
LOG_PATH = os.path.join(ROOT, "submissions", "prediction_log.csv")

UNITS = [f"cam_{c}" for c in "ABCDEFGHIJKLM"]
UI = {u: i for i, u in enumerate(UNITS)}
SCORED_UNITS = list(UNITS)                      # round 42: ALL 13 cameras are scored (probe_r42_fri_im_x5 = 2.187 vs 0.706)
UNITS_AH = UNITS[:8]                            # the old (wrong) A-H scope; only methods/compose.py keeps it, so every file
                                                # built before round 42 rebuilds byte for byte
KINDS = ("forecast", "hidden", "hidden-future", "missing")
FORWARD_KINDS = ("forecast", "hidden-future")   # must not see rows after `now`
LAYOUTS = {"Fri": "20260918_1100", "Sat": "20260919_1100"}   # Fri = public board, Sat = private
HIDDEN_PLACES = {"cam_B": ("cam_B", "cam_G"), "cam_G": ("cam_B", "cam_G"), "cam_D": ("cam_D",)}
FORECAST_MAX_AGE = 5                            # forecast reference looks at most 5 min back
HOLE_COLUMNS = ["id", "recording", "day", "weekday", "unit", "minute_of_day", "kind",
                "now_minute_of_day", "horizon", "reference"]


# ----------------------------------------------------------------------------------------
# Prayer times (our own formula, no external data)
# ----------------------------------------------------------------------------------------
LAT, LON, TZ = 24.4672, 39.6112, 3   # Madinah, UTC+3


def prayer_times(day: str) -> dict:
    """Minute-of-day of Dhuhr, Asr (shadow factor 1), Maghrib, Isha (= Maghrib + 90 min) and
    Fajr (sun 18.5 degrees below the horizon, Umm al-Qura convention).

    Computed astronomically (no downloaded data): low-precision solar formulas (U.S. Naval
    Observatory) for declination and equation of time at local noon; Madinah 24.4672 N, 39.6112 E;
    UTC+3. Dhuhr = solar noon; Maghrib = sun altitude -0.833 deg. Same numbers as
    reference/v2/prayer.py."""
    y, m, d = map(int, day.split("-"))
    jd = dt.date(y, m, d).toordinal() + 1721424.5 - LON / 360 + 0.5
    n = jd - 2451545.0
    g = np.radians((357.529 + 0.98560028 * n) % 360)
    q = (280.459 + 0.98564736 * n) % 360
    L = np.radians((q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)) % 360)
    e = np.radians(23.439 - 0.00000036 * n)
    ra = np.degrees(np.arctan2(np.cos(e) * np.sin(L), np.cos(L))) / 15
    decl = np.arcsin(np.sin(e) * np.sin(L))
    eqt = ((q / 15 - (ra % 24)) + 12) % 24 - 12
    noon = 12 + TZ - LON / 15 - eqt
    la = np.radians(LAT)

    def ha(alt):
        return np.degrees(np.arccos((np.sin(np.radians(alt)) - np.sin(la) * np.sin(decl))
                                    / (np.cos(la) * np.cos(decl)))) / 15

    asr_alt = np.degrees(np.arctan(1 / (1 + np.tan(abs(la - decl)))))
    t = {"dhuhr": noon, "asr": noon + ha(asr_alt), "maghrib": noon + ha(-0.833)}
    t["isha"] = t["maghrib"] + 1.5
    t["fajr"] = noon - ha(-18.5)
    return {k: float(v * 60) for k, v in t.items()}


DAY_PRAYERS = ("dhuhr", "asr", "maghrib", "isha")   # the prayers inside the 11:00-21:14 recordings


def minutes_from_prayers(day: str, minute) -> pd.DataFrame:
    """Signed minutes from each prayer (negative = before), for one day and an array of minutes."""
    p = prayer_times(day)
    minute = np.asarray(minute, float)
    return pd.DataFrame({f"to_{k}": minute - v for k, v in p.items()})


# ----------------------------------------------------------------------------------------
# Data structures
# ----------------------------------------------------------------------------------------
def week_of(day: str) -> int:
    """Week index: Sep 4/5 -> 0, Sep 11/12 -> 1, Sep 18/19 -> 2."""
    return (dt.date.fromisoformat(day) - dt.date(2026, 9, 4)).days // 7


@dataclass(frozen=True)
class Recording:
    """One recording as a 1440 x 13 grid (minute_of_day x UNITS); NaN = not observed/released."""
    name: str
    day: str
    weekday: str
    values: np.ndarray
    now: int | None = None          # set on truncated views: nothing after `now` is present

    def __post_init__(self):
        v = np.array(self.values, float, copy=True)
        v.setflags(write=False)     # algorithms cannot modify harness data in place
        object.__setattr__(self, "values", v)

    @property
    def week(self) -> int:
        return week_of(self.day)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.values, columns=UNITS)

    def truncated(self, now: int) -> "Recording":
        v = self.values.copy()
        v[int(now) + 1:] = np.nan
        return Recording(self.name, self.day, self.weekday, v, now=int(now))

    def masked(self, mask: np.ndarray, name: str) -> "Recording":
        return Recording(name, self.day, self.weekday, np.where(mask, self.values, np.nan))

    def long(self) -> pd.DataFrame:
        """Long format like train.csv (one row per observed camera-minute)."""
        t, j = np.nonzero(np.isfinite(self.values))
        return pd.DataFrame({"recording": self.name, "day": self.day, "weekday": self.weekday,
                             "unit": np.array(UNITS)[j], "minute_of_day": t,
                             "people": self.values[t, j]})


@dataclass
class TrainSet:
    """Everything an algorithm may learn from in one fold."""
    full: dict
    released: dict
    holes: pd.DataFrame
    name: str = ""
    target_week: int | None = None   # week of the days being scored (full days never come from it)


@dataclass
class Target:
    """One recording to score: its released view and its holes (with truth `y`)."""
    view: Recording
    truth: Recording | None
    holes: pd.DataFrame
    layout: str
    sources: dict = field(default_factory=dict)   # hidden reference: unit -> (source, scale)
    rankings: dict = field(default_factory=dict)  # board hidden reference: unit -> [(cam, scale), ...]


@dataclass
class Fold:
    name: str
    train: TrainSet
    targets: list
    sources: dict = field(default_factory=dict)   # target name -> hidden reference sources


def _grid(df: pd.DataFrame) -> np.ndarray:
    v = np.full((1440, len(UNITS)), np.nan)
    v[df.minute_of_day.values, df.unit.map(UI).values] = df.people.values
    return v


@lru_cache(maxsize=1)
def load_data():
    """Full training recordings, released test recordings, test holes.

    The holes' 'reference' column is computed from released data only (released_references,
    hidden sources fitted on train.csv). sample_submission.csv is NOT read here."""
    tr = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    te = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    full = {r: Recording(r, g.day.iloc[0], g.weekday.iloc[0], _grid(g)) for r, g in tr.groupby("recording")}
    rel = te[te.id.isna()]
    released = {r: Recording(r, g.day.iloc[0], g.weekday.iloc[0], _grid(g)) for r, g in rel.groupby("recording")}
    holes = te[te.id.notna()].drop(columns=["people", "now"]).copy()
    holes["reference"] = np.nan
    holes = holes[HOLE_COLUMNS].reset_index(drop=True)
    sources = organizer_sources(full)
    for r, idx in holes.groupby("recording").groups.items():
        holes.loc[idx, "reference"] = released_references(holes.loc[idx], released[r], sources)
    return full, released, holes


def load_sample() -> pd.Series:
    """sample_submission.csv as a Series id -> people. ONLY for reverse-checking our reference
    recipes (check_references); never used for prediction or features."""
    return pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv")).set_index("id")["people"]


# ----------------------------------------------------------------------------------------
# References (organizers' recipes, reverse-checked against sample_submission.csv)
# ----------------------------------------------------------------------------------------
def last_value(col: np.ndarray, now: int, max_age: int):
    """Last finite value at or before `now`, at most `max_age` minutes back; (value, age)."""
    for age in range(0, max_age + 1):
        t = now - age
        if t >= 0 and np.isfinite(col[t]):
            return col[t], age
    return np.nan, np.nan


def interp(col: np.ndarray, t):
    ix = np.flatnonzero(np.isfinite(col))
    return np.interp(t, ix, col[ix]) if len(ix) else np.full(np.shape(t), np.nan)


def fit_hidden_source(full_recs, target: str, visible: list, min_overlap: int = 60):
    """Best single visible camera x scale, fitted on fully observed days.

    scale = sum(target) / sum(source) over minutes where both are observed; the source is the
    camera with the lowest MAE of scale x source. This reproduces the organizers' choices
    (cam_B = 0.8581 x cam_D, cam_G = 0.0312 x cam_E, cam_D = 1.1654 x cam_B) on train.csv.
    """
    V = np.vstack([r.values for r in full_recs])
    y = V[:, UI[target]]
    best = None
    for c in visible:
        if c in HIDDEN_PLACES[target]:
            continue
        x = V[:, UI[c]]
        ok = np.isfinite(y) & np.isfinite(x)
        if ok.sum() < min_overlap:
            continue
        k = y[ok].sum() / x[ok].sum()
        mae = np.abs(y[ok] - k * x[ok]).mean()
        if best is None or mae < best[2]:
            best = (c, float(k), float(mae))
    return best[:2]


def fit_hidden_ranking(full_recs, target: str, visible: list, min_overlap: int = 60) -> list:
    """All visible cameras ranked by the MAE of scale x camera on fully observed days, each with its
    own scale = sum(target) / sum(camera). The first entry is fit_hidden_source's choice. This is
    the organizers' fallback order (round 11: it reproduces sample_submission.csv on all 1,849
    scored hidden and hidden-future rows, to rounding)."""
    V = np.vstack([r.values for r in full_recs])
    y = V[:, UI[target]]
    out = []
    for c in visible:
        if c in HIDDEN_PLACES[target]:
            continue
        x = V[:, UI[c]]
        ok = np.isfinite(y) & np.isfinite(x)
        if ok.sum() < min_overlap:
            continue
        k = y[ok].sum() / x[ok].sum()
        out.append((float(np.abs(y[ok] - k * x[ok]).mean()), c, float(k)))
    return [(c, k) for _, c, k in sorted(out)]


def fallback_value(V: np.ndarray, t: int, ranking: list) -> float:
    """Board hidden reference at minute t: scale x the first camera of `ranking` released at t
    (NaN if none is)."""
    for c, k in ranking:
        v = V[int(t), UI[c]]
        if np.isfinite(v):
            return k * v
    return np.nan


# "fallback": the board's recipe (round 11, host-confirmed). "truth": rounds 2-10 (wrong).
HIDDEN_REF_SCORE = "fallback"
N_NO_FALLBACK: dict = {}         # target -> hidden/hidden-future holes where no ranked camera is released


def organizer_rankings(full: dict) -> dict:
    """Board fallback ranking per hidden camera, fitted on all train.csv days."""
    recs = list(full.values())
    return {u: fit_hidden_ranking(recs, u, UNITS) for u in HIDDEN_PLACES}


def board_references(holes: pd.DataFrame, view: Recording, rankings: dict) -> np.ndarray:
    """The board's hidden / hidden-future reference from released cells only (NaN for other kinds)."""
    V = view.values
    ref = np.full(len(holes), np.nan)
    for i, x in enumerate(holes.itertuples(index=False)):
        if x.kind == "hidden":
            ref[i] = fallback_value(V, int(x.minute_of_day), rankings[x.unit])
        elif x.kind == "hidden-future":
            ref[i] = fallback_value(V, int(x.now_minute_of_day), rankings[x.unit])
    return ref


def check_fallback_references() -> pd.DataFrame:
    """Round 11 sanity check: board_references against sample_submission.csv on the real test,
    cameras A-H, by recording, camera, kind and the camera actually used. Reads the sample
    (reverse-check only, never a prediction input)."""
    full, released, holes = load_data()
    sample = load_sample()
    rk = organizer_rankings(full)
    h = holes[holes.unit.isin(SCORED_UNITS) & holes.kind.isin(["hidden", "hidden-future"])].copy()
    used, fb = [], []
    for x in h.itertuples(index=False):
        t = int(x.minute_of_day) if x.kind == "hidden" else int(x.now_minute_of_day)
        V = released[x.recording].values
        used.append(next((c for c, _ in rk[x.unit] if np.isfinite(V[t, UI[c]])), "none"))
        fb.append(fallback_value(V, t, rk[x.unit]))
    h["used"], h["fallback"] = used, fb
    h["sample"] = h.id.map(sample).values
    h["d_new"] = (h.fallback - h["sample"]).abs()
    h["d_old"] = (h.reference - h["sample"]).abs()
    return h.groupby(["recording", "unit", "kind", "used"]).agg(
        n=("id", "size"), max_diff_fallback=("d_new", "max"),
        n_over_0p01_fallback=("d_new", lambda d: int((d > 0.01).sum())),
        max_diff_round10=("d_old", "max"), n_over_0p01_round10=("d_old", lambda d: int((d > 0.01).sum())))


def organizer_sources(full: dict) -> dict:
    """Hidden reference source and scale per hidden camera, fitted on all train.csv days."""
    recs = list(full.values())
    return {u: fit_hidden_source(recs, u, UNITS) for u in HIDDEN_PLACES}


def released_references(holes: pd.DataFrame, view: Recording, sources: dict) -> np.ndarray:
    """The organizers' reference recipes computed from RELEASED values only:
      forecast       last released value of the camera at or before `now` (<= 5 min back)
      missing        linear interpolation of the camera's released values
      hidden         scale x source camera at that minute; interpolated where the source is
                     not released
      hidden-future  scale x the source camera's last released value at or before `now`
                     (<= 120 min back): nothing after `now` is used.
    This is what algorithms receive as 'reference', in the folds and on the real test."""
    V = view.values
    ref = np.full(len(holes), np.nan)
    for i, x in enumerate(holes.itertuples(index=False)):
        j, t = UI[x.unit], int(x.minute_of_day)
        if x.kind == "forecast":
            ref[i] = last_value(V[:, j], int(x.now_minute_of_day), FORECAST_MAX_AGE)[0]
        elif x.kind == "missing":
            ref[i] = interp(V[:, j], t)
        else:
            src, k = sources[x.unit]
            s = V[:, UI[src]]
            if x.kind == "hidden":
                v = s[t] if np.isfinite(s[t]) else interp(s, t)
            else:
                v = last_value(s, int(x.now_minute_of_day), 120)[0]
            ref[i] = k * v
    return ref


def check_references() -> pd.DataFrame:
    """Reverse-check of released_references against sample_submission.csv on the real test
    (cameras A-H), split by kind and by whether the hidden source camera is released at the
    minute the recipe needs. This is the only place the sample is read."""
    full, released, holes = load_data()
    sample = load_sample()
    h = holes[holes.unit.isin(SCORED_UNITS)].copy()
    h["sample"] = h.id.map(sample).values
    src = organizer_sources(full)
    rel = []
    for x in h.itertuples(index=False):
        if x.kind in ("hidden", "hidden-future"):
            t = int(x.minute_of_day) if x.kind == "hidden" else int(x.now_minute_of_day)
            rel.append(bool(np.isfinite(released[x.recording].values[t, UI[src[x.unit][0]]])))
        else:
            rel.append(True)
    h["source_released"] = rel
    h["abs_diff"] = (h.reference - h["sample"]).abs()
    return h.groupby(["kind", "source_released"]).abs_diff.agg(
        n="size", max="max", n_over_0p01=lambda d: int((d > 0.01).sum()))


def add_references(holes: pd.DataFrame, view: Recording, truth: Recording, sources: dict,
                   rankings: dict | None = None) -> pd.DataFrame:
    """Two reference columns per hole:
    * 'reference'  released data only (released_references): what algorithms may see.
    * 'ref_score'  what the board divides by. Round 11: hidden / hidden-future use the board's
                   fallback recipe on the RELEASED view (board_references with `rankings`).
                   With HIDDEN_REF_SCORE = "truth" (rounds 2-10; wrong, see the module docstring)
                   they use the source camera's TRUE value where it is not released."""
    V, T = view.values, truth.values
    ref = np.full(len(holes), np.nan)
    for i, x in enumerate(holes.itertuples(index=False)):
        j, t = UI[x.unit], int(x.minute_of_day)
        if x.kind == "forecast":
            ref[i] = last_value(V[:, j], int(x.now_minute_of_day), FORECAST_MAX_AGE)[0]
        elif x.kind == "missing":
            ref[i] = interp(V[:, j], t)
        else:
            src, k = sources[x.unit]
            s = T[:, UI[src]]
            tt = t if x.kind == "hidden" else int(x.now_minute_of_day)
            if x.kind == "hidden-future" and not np.isfinite(s[tt]):
                v = last_value(s, tt, 120)[0]
            else:
                v = s[tt] if np.isfinite(s[tt]) else interp(s, tt)
            ref[i] = k * v
    if HIDDEN_REF_SCORE == "fallback" and rankings:
        hid = holes.kind.isin(["hidden", "hidden-future"]).values
        fb = board_references(holes, view, rankings)
        ok = hid & np.isfinite(fb)
        N_NO_FALLBACK[view.name] = int((hid & ~np.isfinite(fb)).sum())
        ref[ok] = fb[ok]                 # no ranked camera released (bench only): keep the old value
    out = holes.copy()
    out["ref_score"] = ref
    out["reference"] = released_references(holes, view, sources)
    return out


# ----------------------------------------------------------------------------------------
# Transplanting the real test layouts onto fully observed days
# ----------------------------------------------------------------------------------------
def _cycles(nows, minutes):
    """Cycle id per minute: the first `now` at or after it (minutes after the last now -> last)."""
    nows = np.sort(np.asarray(nows, int))
    k = np.searchsorted(nows, np.asarray(minutes, int))
    return nows[np.minimum(k, len(nows) - 1)]


def prayer_warp(from_day: str, to_day: str, minute):
    """Map minutes of `from_day` to the same position relative to the prayers on `to_day`:
    piecewise linear between Dhuhr, Asr, Maghrib and Isha, constant shift outside them."""
    a = np.array([prayer_times(from_day)[k] for k in DAY_PRAYERS])
    b = np.array([prayer_times(to_day)[k] for k in DAY_PRAYERS])
    m = np.asarray(minute, float)
    shift = np.interp(m, a, b - a)          # np.interp holds the end values outside [Dhuhr, Isha]
    return m + shift


def layout_shifts(layout: str, to_day: str, align: str = "prayer", jitter: int = 0) -> dict:
    """Integer shift (minutes) per `now` cycle when moving a test layout onto `to_day`,
    plus a constant `jitter` (used to average over plausible alignments)."""
    _, released, holes = load_data()
    lay_name = LAYOUTS[layout]
    nows = np.sort(holes[holes.recording == lay_name].now_minute_of_day.dropna().unique().astype(int))
    if align == "clock":
        return {int(n): int(jitter) for n in nows}
    day = released[lay_name].day
    return {int(n): int(np.round(prayer_warp(day, to_day, n) - n)) + int(jitter) for n in nows}


def transplant(src: Recording, layout: str, align: str = "prayer", jitter: int = 0):
    """Apply the hole layout of test day `layout` ('Fri' or 'Sat') to a fully observed recording.

    align="clock"   every cell keeps its clock minute.
    align="prayer"  each ~55-minute cycle (released block, `now`, 30 blank minutes) is moved by
                    the prayer-time offset between the test day and `src` at its `now`, so every
                    forecast window sits at the same place relative to the prayers as on the
                    test day (e.g. Sep 18 -> Sep 11: +3 min around Dhuhr, +7 min around Maghrib).
    Released cells = released on the test day AND observed on `src`. Holes keep their camera,
    kind and horizon; only holes on cameras A-H with known truth are kept. Forecast holes are
    kept only if the camera has a released value within 5 minutes before `now` (on the test day
    this holds for every forecast hole: all ages are 0-2 minutes).
    """
    _, released, holes = load_data()
    lay_name = LAYOUTS[layout]
    lay_rel = released[lay_name]
    name = f"{src.name}@{layout}" + (f"{jitter:+d}" if jitter else "")
    shifts = layout_shifts(layout, src.day, align, jitter)
    nows = np.array(sorted(shifts))
    # cycle of every layout minute: cycle k spans (now_{k-1} + 30, now_k + 30]
    cyc = nows[np.minimum(np.searchsorted(nows + 30, np.arange(1440)), len(nows) - 1)]
    shift_of_minute = np.array([shifts[int(c)] for c in cyc])
    mask = np.zeros((1440, len(UNITS)), bool)
    t_lay, j_lay = np.nonzero(np.isfinite(lay_rel.values))
    t_new = t_lay + shift_of_minute[t_lay]
    ok = (t_new >= 0) & (t_new < 1440)
    mask[t_new[ok], j_lay[ok]] = True
    view = src.masked(mask & np.isfinite(src.values), name)

    h = holes[holes.recording == lay_name].copy()
    h = h[h.unit.isin(SCORED_UNITS)]
    sh = np.array([shifts[int(n)] if np.isfinite(n) else shift_of_minute[int(t)]
                   for n, t in zip(h.now_minute_of_day, h.minute_of_day)])
    h["minute_of_day"] = h.minute_of_day + sh
    h["now_minute_of_day"] = h.now_minute_of_day + sh
    h = h[(h.minute_of_day >= 0) & (h.minute_of_day < 1440)]
    h["recording"], h["day"], h["weekday"] = name, src.day, src.weekday
    hhmm = (h.minute_of_day // 60).astype(int).map("{:02d}".format) + (h.minute_of_day % 60).astype(int).map("{:02d}".format)
    h["id"] = name + "_" + h.unit + "_" + hhmm
    h["y"] = src.values[h.minute_of_day.values.astype(int), h.unit.map(UI).values]
    h = h[np.isfinite(h.y)]
    fc = h.kind == "forecast"
    age_ok = [np.isfinite(last_value(view.values[:, UI[u]], int(n), FORECAST_MAX_AGE)[0])
              for u, n in zip(h.unit[fc], h.now_minute_of_day[fc])]
    keep = np.ones(len(h), bool)
    keep[np.flatnonzero(fc.values)] = age_ok
    h = h[keep]
    new_nows = nows + np.array([shifts[int(n)] for n in nows])
    h["cycle"] = np.where(h.kind.isin(FORWARD_KINDS), h.now_minute_of_day, _cycles(new_nows, h.minute_of_day))
    h["layout"] = layout
    return view, h.reset_index(drop=True)


# ----------------------------------------------------------------------------------------
# Fold designs
# ----------------------------------------------------------------------------------------
# Each design lists folds. A fold: fully observed days allowed for training, released views
# allowed for training, and target (day, layout) pairs to score.
#   "mirror_week"        Sep 11 <- Fri layout, Sep 12 <- Sat layout. Full days: Sep 4/5 (one week
#                        earlier). Released: real Sep 18/19 + the transplanted target views
#                        (mirrors the real test, where models train on test released rows).
#   "mirror_week_strict" as above but the target views are NOT training data.
#   "next_day"           (rule-breaking, for comparison) target Sep 11 trains on full Sep 12 and
#                        vice versa: what the old simulator did.
#   "early_week"         Sep 4 <- Fri layout, Sep 5 (midday, evening) <- Sat layout. Full days:
#                        Sep 11/12 (rich training, like reality); only partial coverage.
#   "cross_layout"       Sep 11 <- Sat layout, Sep 12 <- Fri layout (weekday mismatch).
#   "both_weeks"         mirror_week + early_week folds pooled.
#   "<design>_clock"     same folds, layout kept at clock time instead of prayer-aligned.
TRAIN_FULL_DAYS = ("2026-09-04", "2026-09-05", "2026-09-11", "2026-09-12")
DESIGNS = {
    "mirror_week": dict(folds=[dict(full_week=0, targets=[("20260911_1100", "Fri"), ("20260912_1100", "Sat")])]),
    "mirror_week_strict": dict(folds=[dict(full_week=0, targets=[("20260911_1100", "Fri"), ("20260912_1100", "Sat")],
                                           train_on_targets=False)]),
    "next_day": dict(folds=[dict(full_days=("2026-09-04", "2026-09-05", "2026-09-12"), targets=[("20260911_1100", "Fri")],
                                 train_on_targets=False, allow_same_week=True),
                            dict(full_days=("2026-09-04", "2026-09-05", "2026-09-11"), targets=[("20260912_1100", "Sat")],
                                 train_on_targets=False, allow_same_week=True)]),
    "early_week": dict(folds=[dict(full_week=1, targets=[("20260904_1105", "Fri"), ("20260905_1124", "Sat"),
                                                         ("20260905_1900", "Sat")])]),
    "cross_layout": dict(folds=[dict(full_week=0, targets=[("20260911_1100", "Sat"), ("20260912_1100", "Fri")])]),
}
DESIGNS["both_weeks"] = dict(folds=DESIGNS["mirror_week"]["folds"] + DESIGNS["early_week"]["folds"])
# every design is prayer-aligned by default; "<name>_clock" keeps the test layout's clock minutes;
# "<name>_j<J>" shifts the layout by J extra minutes; "<name>_jit" pools jitters -2..+2, one fold
# per jitter (a day cannot be a released training view under two layouts at once).
for _name in list(DESIGNS):
    DESIGNS[_name + "_clock"] = dict(folds=[dict(f, align="clock") for f in DESIGNS[_name]["folds"]])
    for _j in range(-3, 4):
        DESIGNS[f"{_name}_j{_j:+d}"] = dict(folds=[dict(f, jitter=_j) for f in DESIGNS[_name]["folds"]])
    DESIGNS[_name + "_jit"] = dict(folds=[dict(f, jitter=_j) for _j in range(-2, 3) for f in DESIGNS[_name]["folds"]])

# Hidden reference fitting modes:
#   "fold_full"  fit on the fold's fully observed days (same recipe as the organizers: train days)
#   "fold_all"   fold's full days + released rows of other weeks
#   "organizer"  the organizers' own sources and scales (fitted on all train days, incl. target week)
REF_MODES = ("fold_full", "fold_all", "organizer")
N_NO_RELEASED_REF: dict = {}     # target -> holes dropped because no released-only reference exists

# Round 1-2 default: both_weeks_jit (chosen on v1's four public numbers, reports/round_01_report.md).
# Round 3 default: "recommended" = per kind, the component that tracked the board best among the
# designs written down before scoring (reports/round_03_designs.md, design D6):
#   forecast, missing        -> "testweek" (holes simulated inside the test days' released blocks)
#   hidden, hidden-future    -> "both_weeks_jit" (the real layouts transplanted, board's cameras hidden)
ROUND2_DESIGN = "both_weeks_jit"
RECOMMENDED = {"forecast": "testweek", "missing": "testweek",
               "hidden": "both_weeks_jit", "hidden-future": "both_weeks_jit"}
CHOSEN_DESIGN = "recommended"


@lru_cache(maxsize=None)
def build_folds(design: str = "mirror_week", ref_mode: str = "fold_full"):
    if design == "testweek":
        return build_testweek_folds()
    if design == "recommended":          # for inspection only; evaluate() splits the kinds
        return tuple(build_folds(ROUND2_DESIGN, ref_mode)) + tuple(build_testweek_folds())
    full, released, holes = load_data()
    folds = []
    for spec in DESIGNS[design]["folds"]:
        tgt_names = [r for r, _ in spec["targets"]]
        tgt_week = {full[r].week for r in tgt_names}
        assert len(tgt_week) == 1
        tgt_week = tgt_week.pop()
        if "full_days" in spec:
            fdays = spec["full_days"]
        else:
            fdays = [d for d in TRAIN_FULL_DAYS if week_of(d) == spec["full_week"]]
        tr_full = {r: rec for r, rec in full.items() if rec.day in fdays and r not in tgt_names}
        if not spec.get("allow_same_week", False):
            assert all(rec.week != tgt_week for rec in tr_full.values()), "week-gap rule broken"
        # released views: real test days unless they are in the target week
        tr_rel = {r: rec for r, rec in released.items() if rec.week != tgt_week}
        tr_holes = [holes[holes.recording.isin(tr_rel)]]
        targets = []
        for r, lay in spec["targets"]:
            view, h = transplant(full[r], lay, spec.get("align", "prayer"), spec.get("jitter", 0))
            targets.append(Target(view, full[r], h, lay))
        # hidden reference sources, fitted per fold with one recipe
        if ref_mode == "organizer":
            fit_recs = list(full.values())
        elif ref_mode == "fold_all":
            fit_recs = list(tr_full.values()) + [v for v in tr_rel.values()]
        else:
            fit_recs = list(tr_full.values())
        for t in targets:
            vis = [u for u in UNITS if np.isfinite(t.view.values[:, UI[u]]).any()]
            hid = t.holes[t.holes.kind == "hidden"].unit.unique()
            t.sources = {u: fit_hidden_source(fit_recs, u, vis) for u in hid}
            t.rankings = {u: fit_hidden_ranking(fit_recs, u, vis) for u in hid}
            t.holes = add_references(t.holes, t.view, t.truth, t.sources, t.rankings)
            # a hole without a reference cannot be scored (only happens at the very start of
            # the short Sep 4/5 recordings, where the source camera has no value before `now`)
            t.holes = t.holes[np.isfinite(t.holes.ref_score)].reset_index(drop=True)
            # the released-only reference can be missing where ref_score exists (a hidden-future
            # source with no released value in the 120 min before `now`); such holes are dropped
            # and counted in N_NO_RELEASED_REF
            bad = ~np.isfinite(t.holes.reference)
            N_NO_RELEASED_REF[t.view.name] = int(bad.sum())
            t.holes = t.holes[~bad].reset_index(drop=True)
        if spec.get("train_on_targets", True):
            for t in targets:
                tr_rel[t.view.name] = t.view
                tr_holes.append(t.holes[HOLE_COLUMNS])
        tr = TrainSet(tr_full, tr_rel, pd.concat(tr_holes, ignore_index=True)[HOLE_COLUMNS],
                      name=f"{design}:{'+'.join(tgt_names)}", target_week=tgt_week)
        folds.append(Fold(tr.name, tr, targets, {t.view.name: t.sources for t in targets}))
    return folds


# ----------------------------------------------------------------------------------------
# Test-week component (round 3): holes simulated INSIDE the released blocks of the test days
# ----------------------------------------------------------------------------------------
# The transplanted folds score on Sep 4/5/11/12, a week or two before the test. This component
# scores on the test days themselves (Sep 18 = public board day, Sep 19 = private board day),
# using only their released rows as truth. Per day and replicate, one fold:
#   static  replicate: TW_HIDDEN cameras removed for the whole day (hidden holes at all their
#           released minutes) + up to 2 missing gaps per released block (lengths drawn from the
#           real test gaps, cameras A-H, released at both ends).
#   forward replicate: in every block a `now` is drawn (>= 3 minutes into the block, leaving 15
#           minutes when the block allows), everything after `now` in the block is blanked (as
#           the real test blanks the 30 minutes after `now`), and forecast (visible cameras) and
#           hidden-future (TW_HIDDEN cameras) holes are scored at horizons 1-15 inside the block.
# Training: all train.csv days, the other test day's released view and the target's own masked
# view (exactly what the real test allows). References are the released-only recipes, which on
# these holes coincide with the organizers' (sources are released at the needed minutes).
# Layout labels: Sep 18 -> "Fri", Sep 19 -> "Sat". Hidden cameras are NOT the board's: on
# Sep 18 cam_D is hidden (B, G have no truth that day), on Sep 19 cam_B + cam_G.
TW_HIDDEN = {"Fri": ("cam_D",), "Sat": ("cam_B", "cam_G")}
TW_REPS = 3
TW_SEED = 0
TW_MAX_H = 15


def released_blocks(rec: Recording) -> list:
    """Runs of consecutive minutes where at least one camera is released."""
    t = np.flatnonzero(np.isfinite(rec.values).any(1))
    return [b for b in np.split(t, np.flatnonzero(np.diff(t) > 1) + 1) if len(b)]


def real_gap_lengths() -> np.ndarray:
    """Lengths of the real missing gaps (hole layout only, no values)."""
    _, _, holes = load_data()
    m = holes[holes.kind == "missing"].sort_values(["recording", "unit", "minute_of_day"])
    run = (m.groupby(["recording", "unit"]).minute_of_day.diff() != 1).cumsum()
    return m.groupby(run).size().values


def _tw_target(rec: Recording, layout: str, mode: str, k: int, rng, full: dict) -> Target:
    hid = TW_HIDDEN[layout]
    T = rec.values
    V = T.copy()
    for u in hid:
        V[:, UI[u]] = np.nan
    rows = []
    blocks = released_blocks(rec)
    if mode == "S":
        for u in hid:
            for t in np.flatnonzero(np.isfinite(T[:, UI[u]])):
                rows.append((u, int(t), "hidden", np.nan, np.nan, int(np.searchsorted([b[0] for b in blocks], t, "right") - 1)))
        lengths = real_gap_lengths()
        cams = [u for u in SCORED_UNITS if u not in hid]
        for bi, b in enumerate(blocks):
            used = set()
            for _ in range(2):
                for _try in range(30):
                    u = cams[rng.integers(len(cams))]
                    L = int(rng.choice(lengths))
                    if u in used or L > len(b) - 2:
                        continue
                    a = int(rng.integers(b[0], b[-1] - L))
                    g = np.arange(a + 1, a + L + 1)
                    col = V[:, UI[u]]
                    if not (np.isfinite(col[a]) and np.isfinite(col[a + L + 1]) and np.isfinite(col[g]).all()):
                        continue
                    V[g, UI[u]] = np.nan
                    used.add(u)
                    rows += [(u, int(t), "missing", np.nan, np.nan, bi) for t in g]
                    break
    else:
        for bi, b in enumerate(blocks):
            s0, e0 = int(b[0]), int(b[-1])
            lo, hi = s0 + 3, e0 - TW_MAX_H
            now = int(rng.integers(lo, hi + 1)) if hi >= lo else lo
            if now >= e0:
                continue
            V[now + 1:e0 + 1, :] = np.nan
            for h in range(1, TW_MAX_H + 1):
                t = now + h
                if t > e0:
                    break
                for u in SCORED_UNITS:
                    if not np.isfinite(T[t, UI[u]]):
                        continue
                    if u in hid:
                        rows.append((u, t, "hidden-future", now, h, bi))
                    elif np.isfinite(last_value(V[:, UI[u]], now, FORECAST_MAX_AGE)[0]):
                        rows.append((u, t, "forecast", now, h, bi))
    name = f"{rec.name}#{mode}+{k}"
    view = Recording(name, rec.day, rec.weekday, V)
    h = pd.DataFrame(rows, columns=["unit", "minute_of_day", "kind", "now_minute_of_day", "horizon", "cycle"])
    h["recording"], h["day"], h["weekday"], h["layout"] = name, rec.day, rec.weekday, layout
    hhmm = (h.minute_of_day // 60).map("{:02d}".format) + (h.minute_of_day % 60).map("{:02d}".format)
    h["id"] = name + "_" + h.unit + "_" + hhmm
    h["y"] = T[h.minute_of_day.values, h.unit.map(UI).values]
    vis = [u for u in UNITS if np.isfinite(V[:, UI[u]]).any()]
    sources = {u: fit_hidden_source(list(full.values()), u, vis) for u in hid}
    rankings = {u: fit_hidden_ranking(list(full.values()), u, vis) for u in hid}
    h["reference"] = released_references(h, view, sources)
    h["ref_score"] = h["reference"]
    if HIDDEN_REF_SCORE == "fallback":       # round 11: the board's fallback recipe
        fb = board_references(h, view, rankings)
        ok = h.kind.isin(["hidden", "hidden-future"]).values & np.isfinite(fb)
        h.loc[ok, "ref_score"] = fb[ok]
    h = h[np.isfinite(h.reference)].reset_index(drop=True)
    return Target(view, rec, h, layout, sources, rankings)


@lru_cache(maxsize=1)
def build_testweek_folds():
    full, released, holes = load_data()
    rng = np.random.default_rng(TW_SEED)
    folds = []
    for layout, r in LAYOUTS.items():
        other = [x for x in LAYOUTS.values() if x != r][0]
        for mode in ("S", "F"):
            for k in range(TW_REPS):
                t = _tw_target(released[r], layout, mode, k, rng, full)
                tr_rel = {other: released[other], t.view.name: t.view}
                tr_holes = pd.concat([holes[holes.recording == other], t.holes[HOLE_COLUMNS]], ignore_index=True)
                tr = TrainSet(dict(full), tr_rel, tr_holes[HOLE_COLUMNS], name=f"testweek:{t.view.name}", target_week=2)
                folds.append(Fold(tr.name, tr, [t], {t.view.name: t.sources}))
    return folds


def real_fold() -> Fold:
    """The actual competition: all training days, released test days, released-only reference."""
    full, released, holes = load_data()
    tr = TrainSet(dict(full), dict(released), holes.copy(), name="real", target_week=2)
    targets = [Target(released[r], None, holes[holes.recording == r].reset_index(drop=True), lay)
               for lay, r in LAYOUTS.items()]
    return Fold("real", tr, targets)


# ----------------------------------------------------------------------------------------
# Running an algorithm (with the leakage guard) and scoring
# ----------------------------------------------------------------------------------------
def _as_array(pred, holes):
    if isinstance(pred, pd.Series) and not pred.index.equals(holes.index) and set(holes.id) <= set(pred.index):
        pred = pred.reindex(holes.id.values)
    p = np.asarray(pred, float).ravel()
    if len(p) != len(holes):
        raise ValueError(f"algorithm returned {len(p)} predictions for {len(holes)} holes")
    return p


def predict_target(algo, target: Target, view_fn=None) -> np.ndarray:
    """Hidden + missing holes see the whole released view; forecast + hidden-future holes see
    view.truncated(now) (or view_fn(view, now) in the scramble audit)."""
    h = target.holes[HOLE_COLUMNS]
    pred = np.full(len(h), np.nan)
    static = np.flatnonzero(~h.kind.isin(FORWARD_KINDS).values)
    if len(static):
        pred[static] = _as_array(algo.predict(target.view, h.iloc[static]), h.iloc[static])
    fwd = h[h.kind.isin(FORWARD_KINDS)]
    for now, g in fwd.groupby("now_minute_of_day", sort=True):
        view = target.view.truncated(int(now)) if view_fn is None else view_fn(target.view, int(now))
        pos = h.index.get_indexer(g.index)
        pred[pos] = _as_array(algo.predict(view, g), g)
    bad = ~np.isfinite(pred)
    if bad.any():
        raise ValueError(f"{bad.sum()} non-finite predictions on {target.view.name}")
    return pred


def _ref_col(df: pd.DataFrame) -> pd.Series:
    """Scoring reference: 'ref_score' (results from round 2 on); older cached results only
    have 'reference', which then held the same truth-based values."""
    return df["ref_score"] if "ref_score" in df else df["reference"]


@lru_cache(maxsize=None)
def _board_ref_map(designs: tuple = ("both_weeks_jit", "testweek")) -> pd.Series:
    """id -> board ref_score of every hidden / hidden-future bench hole (round 11 recipe)."""
    parts = []
    for d in designs:
        for f in build_folds(d):
            for t in f.targets:
                h = t.holes[t.holes.kind.isin(["hidden", "hidden-future"])]
                parts.append(h.set_index("id").ref_score)
    s = pd.concat(parts)
    return s[~s.index.duplicated()]


def rescore(df: pd.DataFrame, designs: tuple = ("both_weeks_jit", "testweek")) -> pd.DataFrame:
    """A copy of a (cached) bench table with the hidden / hidden-future 'ref_score' replaced by the
    board's fallback reference (round 11). Rows not found in `designs` keep their old value
    (attribute n_rescored / n_missing on the result's .attrs)."""
    out = df.copy()
    m = out.kind.isin(["hidden", "hidden-future"]).values
    new = _board_ref_map(designs).reindex(out.id[m]).values
    ok = np.isfinite(new)
    col = "ref_score" if "ref_score" in out else "reference"
    vals = out[col].values.astype(float).copy()
    idx = np.flatnonzero(m)[ok]
    vals[idx] = new[ok]
    out[col] = vals
    out.attrs["n_rescored"], out.attrs["n_missing"] = int(ok.sum()), int((~ok).sum())
    return out


def score(df: pd.DataFrame, pred_col: str = "pred") -> pd.Series:
    """Competition metric on a table with kind, y, ref_score, pred: ratio per kind and mean."""
    out = {}
    for k in KINDS:
        g = df[df.kind == k]
        out[k] = np.abs(g.y - g[pred_col]).mean() / np.abs(g.y - _ref_col(g)).mean() if len(g) else np.nan
    out["score"] = np.mean([out[k] for k in KINDS])
    return pd.Series(out)


def score_table(df: pd.DataFrame, pred_col: str = "pred") -> pd.DataFrame:
    rows = {lay: score(df[df.layout == lay], pred_col) for lay in ("Fri", "Sat") if (df.layout == lay).any()}
    rows["All"] = score(df, pred_col)
    return pd.DataFrame(rows).T[list(KINDS) + ["score"]]


@dataclass
class Result:
    table: pd.DataFrame
    holes: pd.DataFrame
    design: str
    seed: int
    ref_mode: str

    def __repr__(self):
        return f"Result({self.design}, ref={self.ref_mode}, seed={self.seed})\n{self.table.round(3)}"


def evaluate(factory, design: str | None = None, seed: int = 0, ref_mode: str = "fold_full",
             cache_key: str | None = None) -> Result:
    """Fit a fresh algorithm on each fold, predict the transplanted holes, score them.
    If cache_key is given, the result is stored in cache/ and reused on the next call."""
    design = design or CHOSEN_DESIGN
    if design == "recommended":
        parts = {d: evaluate(factory, d, seed, ref_mode, cache_key) for d in set(RECOMMENDED.values())}
        return combine_kinds({k: parts[d] for k, d in RECOMMENDED.items()}, "recommended")
    path = None
    if cache_key:
        os.makedirs(CACHE_DIR, exist_ok=True)
        path = os.path.join(CACHE_DIR, f"{cache_key}__{design}__{ref_mode}__s{seed}.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return pickle.load(f)
    rows = []
    for fold in build_folds(design, ref_mode):
        algo = factory(seed)
        algo.fit(fold.train)
        for t in fold.targets:
            h = t.holes.copy()
            h["pred"] = predict_target(algo, t)
            h["fold"] = fold.name
            rows.append(h)
    df = pd.concat(rows, ignore_index=True)
    res = Result(score_table(df), df, design, seed, ref_mode)
    if path:
        with open(path, "wb") as f:
            pickle.dump(res, f)
    return res


def combine_kinds(by_kind: dict, design: str = "combined") -> Result:
    """One Result from several: kind -> Result whose holes of that kind are used. Used for the
    "recommended" design, and to score files that take each kind from a different algorithm."""
    hs = [r.holes[r.holes.kind == k] for k, r in by_kind.items()]
    h = pd.concat(hs, ignore_index=True)
    any_r = next(iter(by_kind.values()))
    return Result(score_table(h), h, design, any_r.seed, any_r.ref_mode)


def _boot_draws(df: pd.DataFrame, pred_cols, n: int, seed: int) -> dict:
    """Bootstrap draws of every ratio for each prediction column, all on the SAME resampled cycles.
    Unit of resampling: a `now` cycle of a base day (all jitter copies of that cycle move together,
    since they share the same crowd events). Cycles are resampled within each base day."""
    rng = np.random.default_rng(seed)
    base = df.recording.str.replace(r"[+-]\d+$", "", regex=True).values
    rank = df.groupby("recording").cycle.rank(method="dense").astype(int).values
    key, uniq = pd.factorize(pd.Series(base) + "|" + pd.Series(rank).astype(str))
    base_of_key = np.array([u.split("|")[0] for u in uniq])
    cell_names = [(lay, k) for lay in ("Fri", "Sat") for k in KINDS]
    cell = np.array([cell_names.index((l, k)) for l, k in zip(df.layout, df.kind)])
    nk, nc = len(uniq), len(cell_names)
    R = np.zeros((nk, nc)); np.add.at(R, (key, cell), np.abs(df.y - _ref_col(df)).values)
    P = {}
    for c in pred_cols:
        P[c] = np.zeros((nk, nc)); np.add.at(P[c], (key, cell), np.abs(df.y - df[c]).values)
    keys_by_base = [np.flatnonzero(base_of_key == b) for b in np.unique(base_of_key)]
    W = np.zeros((n, nk))
    for i in range(n):
        for ks in keys_by_base:
            np.add.at(W[i], rng.choice(ks, len(ks)), 1)
    out = {}
    r_sum = W @ R
    for c in pred_cols:
        p_sum = W @ P[c]
        cols = {}
        for lay in ("Fri", "Sat", "All"):
            ratios = []
            for k in KINDS:
                idx = [cell_names.index((l, k)) for l in ("Fri", "Sat") if lay in ("All", l)]
                with np.errstate(invalid="ignore", divide="ignore"):
                    rr = p_sum[:, idx].sum(1) / r_sum[:, idx].sum(1)
                cols[(lay, k)] = rr
                ratios.append(rr)
            cols[(lay, "score")] = np.mean(ratios, axis=0)
        S = pd.DataFrame(cols)
        out[c] = S.loc[:, S.notna().all()]
    return out


def _summ(S: pd.DataFrame) -> pd.DataFrame:
    tab = pd.DataFrame({"mean": S.mean(), "std": S.std(), "p05": S.quantile(.05), "p95": S.quantile(.95)})
    tab.index = pd.MultiIndex.from_tuples(tab.index, names=["layout", "kind"])
    return tab


def bootstrap(res: Result, n: int = 2000, seed: int = 0, pred_col: str = "pred") -> pd.DataFrame:
    """Uncertainty of each ratio by resampling `now` cycles (with replacement) inside each day.
    Returns mean, std, 5% and 95% per layout x kind."""
    return _summ(_boot_draws(res.holes, [pred_col], n, seed)[pred_col])


def compare(res_a: Result, res_b: Result, n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Paired bootstrap of ratio(a) - ratio(b) on the same holes and the same resampled cycles.
    Also returns the share of draws where a is better (lower). Both results: same design."""
    h = res_a.holes.copy()
    h["pred_b"] = res_b.holes.set_index("id").pred.reindex(h.id).values
    assert np.isfinite(h.pred_b).all(), "results are not on the same holes"
    D = _boot_draws(h, ["pred", "pred_b"], n, seed)
    diff = D["pred"] - D["pred_b"]
    tab = _summ(diff)
    point = score_table(h) - score_table(h, "pred_b")
    tab.insert(0, "diff", [point.loc[l, k] for l, k in tab.index])
    tab["P(a better)"] = (diff < 0).mean().values
    return tab


# Decision rule agreed in round 2: a change is adopted when it is better on All with a
# high probability, and rejected when it is clearly worse on the Saturday layout (private board).
P_ADOPT = 0.90          # P(new better) on All needed to adopt
P_SAT_WORSE = 0.90      # P(new worse) on Sat at which a change is rejected


def compare_table(res_a: Result, res_b: Result, a: str = "a", b: str = "b", n: int = 2000,
                  seed: int = 0) -> pd.DataFrame:
    """Readable paired comparison: one row per kind (and the score), one column per layout
    (Fri = public board, Sat = private board, All). Each cell reads
        diff +- std   P(a better)
    where diff = ratio(a) - ratio(b) (negative = a is better), std is its bootstrap standard
    deviation over resampled `now` cycles, and P(a better) the share of draws where a wins."""
    t = compare(res_a, res_b, n, seed)
    cells = {}
    for (lay, k), r in t.iterrows():
        cells.setdefault(lay, {})[k] = f"{r['diff']:+.3f} ± {r['std']:.3f}   P={r['P(a better)']:.2f}"
    out = pd.DataFrame(cells)[["Fri", "Sat", "All"]].reindex(list(KINDS) + ["score"])
    out.columns = [f"{c} ({'public' if c == 'Fri' else 'private' if c == 'Sat' else 'both'})" for c in out.columns]
    out.index.name = f"{a} - {b}"
    return out


def decide(res_new: Result, res_base: Result, kind: str = "score", n: int = 2000, seed: int = 0) -> dict:
    """Apply the agreed rule to one kind (or the overall score): adopt when P(new better on All)
    >= P_ADOPT and the Saturday layout is not clearly worse (P(new worse on Sat) < P_SAT_WORSE)."""
    t = compare(res_new, res_base, n, seed)
    p_all = float(t.loc[("All", kind), "P(a better)"])
    p_sat_worse = 1.0 - float(t.loc[("Sat", kind), "P(a better)"])
    adopt = p_all >= P_ADOPT and p_sat_worse < P_SAT_WORSE
    return dict(kind=kind, diff_all=float(t.loc[("All", kind), "diff"]), P_better_all=p_all,
                diff_sat=float(t.loc[("Sat", kind), "diff"]), P_worse_sat=p_sat_worse, adopt=adopt)


# ----------------------------------------------------------------------------------------
# Leakage audit
# ----------------------------------------------------------------------------------------
def scramble_audit(factory, design: str = "mirror_week", seed: int = 0, real: bool = False,
                   rng_seed: int = 0) -> pd.DataFrame:
    """Give the algorithm the UNtruncated view with every value after `now` scrambled (x U(0.2, 5),
    and 10% of them removed). Forecast / hidden-future predictions must equal the guarded ones.
    The harness truncates anyway; this audit checks that the algorithm's own code is causal, so
    it stays safe when used outside the harness. Returns max |change| per target."""
    rng = np.random.default_rng(rng_seed)
    folds = [real_fold()] if real else build_folds(design)

    def scrambled(view, now):
        v = view.values.copy()
        tail = v[now + 1:]
        tail *= rng.uniform(0.2, 5, tail.shape)
        tail[rng.random(tail.shape) < 0.1] = np.nan
        v[now + 1:] = tail
        return Recording(view.name, view.day, view.weekday, v)

    def full_view(view, now):
        return view

    rows = []
    for fold in folds:
        algo = factory(seed)
        algo.fit(fold.train)
        for t in fold.targets:
            fwd = t.holes.kind.isin(FORWARD_KINDS).values
            if not fwd.any():            # e.g. test-week static folds: nothing forward to audit
                continue
            a = predict_target(algo, t)[fwd]
            b = predict_target(algo, t, view_fn=scrambled)[fwd]
            c = predict_target(algo, t, view_fn=full_view)[fwd]
            rows.append(dict(target=t.view.name, n=int(fwd.sum()),
                             max_change_scrambled=float(np.abs(a - b).max()),
                             max_change_full_view=float(np.abs(a - c).max())))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# Real submission and the predict-before-submit log
# ----------------------------------------------------------------------------------------
def make_submission(factory, path: str | None = None, seed: int = 0, decimals: int | None = None) -> pd.DataFrame:
    """Fit on all training days + released test rows, predict all 4,457 holes with the same
    guarded protocol, validate the format, optionally write `path` (header id,people).
    decimals: round the predictions (v1 and v2 wrote 3 decimals)."""
    fold = real_fold()
    algo = factory(seed)
    algo.fit(fold.train)
    parts = []
    for t in fold.targets:
        parts.append(pd.DataFrame({"id": t.holes.id.values, "people": predict_target(algo, t)}))
    sub = pd.concat(parts, ignore_index=True)
    _, _, holes = load_data()
    sub = sub.set_index("id").loc[holes.id].reset_index()
    assert len(sub) == 4457 and sub.id.is_unique and np.isfinite(sub.people).all()
    if decimals is not None:
        sub["people"] = sub.people.round(decimals)
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        sub.to_csv(path, index=False, lineterminator="\n")   # LF, as v1/v2 wrote their files
    return sub


LOG_FIELDS = ["date", "file", "harness_friday", "harness_saturday", "harness_overall",
              "public_score", "error", "note"]


def log_prediction(file: str, res: Result | dict, note: str = "", public_score=None,
                   path: str = LOG_PATH, date: str | None = None) -> dict:
    """Append one row to submissions/prediction_log.csv. Call BEFORE uploading `file`;
    fill public_score (and error = public - harness_friday) once the board answers."""
    if isinstance(res, Result):
        nums = dict(harness_friday=res.table.loc["Fri", "score"], harness_saturday=res.table.loc["Sat", "score"],
                    harness_overall=res.table.loc["All", "score"])
    else:
        nums = dict(res)
    row = dict(date=date or dt.date.today().isoformat(), file=file,
               **{k: round(float(v), 4) for k, v in nums.items()},
               public_score="" if public_score is None else public_score,
               error="" if public_score is None else round(float(public_score) - float(nums["harness_friday"]), 4),
               note=note)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row
