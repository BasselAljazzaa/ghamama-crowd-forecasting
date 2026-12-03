"""
The composer, trimmed to the two selected files (sub_r46_pick1_final.csv and sub_r46_pick2_final.csv).

This is a copy of the project's methods/compose.py restricted to what the two selected files use. The adjustment classes
(Rows, Scale, LevelTo, CausalGrowthHedge, WindowRows), the composition (compose, validate, to_csv_bytes), the source
recipes (including the round 21 / 22 mixes with the fresh model) and the two Spec entries are unchanged. What differs
from the project file:
  * the other files' sources and specs are removed;
  * sources are registered by build.py, which computes them from data/ (the project read some of them from cached
    pickles written by earlier rounds);
  * v2's file values are read from build.py's work folder, not from submissions/.

A submission is assembled in three steps:
  1. PARTS. Each of the four kinds (forecast, missing, hidden, hidden-future) is taken from a named source, rounded to
     3 decimals (as v2 wrote its file).
  2. ADJUSTMENTS, applied in order to chosen rows (recording, kind, camera):
       Scale(rows, factor)            new = round(old x factor, 3)
       LevelTo(rows, source, mult)    new = round(old x k, 3), k = mult x sum(source) / sum(old) over those rows
       CausalGrowthHedge(rows, w)     Saturday D hidden-future x m(now), from rows allowed at `now` only
  3. VALIDATION: 4,457 unique ids in test.csv order, finite, non-negative; LF line ends, header id,people.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

WORK_DIR = os.path.join(ev.ROOT, "work")
FRI, SAT = ev.LAYOUTS["Fri"], ev.LAYOUTS["Sat"]
DECIMALS = 3

# Documented level factors. build.py recomputes FRI_B_FACTOR and the Jumu'ah factors from data and asserts these values.
FRI_B_FACTOR = 0.9274   # round 5's level-matched Friday B factor 0.92737, rounded to 4 decimals
SAT_D_MULT = 1.07       # judgement hedge for D's Saturday growth: about halfway (in log) between
                        # v2's ~0% and D's own-growth rule (+16%)
JUMUA_B_FACTOR = 1.0451  # round 14 task D: Friday B hidden level in the Jumu'ah window (computed 1.045061)
JUMUA_G_FACTOR = 1.1174  # round 14 task D: Friday G (computed 1.117406)


def holes():
    return ev.load_data()[2]


# ---------------------------------------------------------------------------------------
# Sources (registered by build.py)
# ---------------------------------------------------------------------------------------
SOURCES: dict = {}
_cache: dict = {}


def register(name: str, fn):
    SOURCES[name] = fn
    _cache.pop(name, None)


def source(name: str) -> pd.Series:
    if name not in _cache:
        _cache[name] = SOURCES[name]()
    return _cache[name]


def _v2() -> pd.Series:
    """v2's file (3 decimals), written by build.py from V2Algorithm (= submissions/submission_v2.csv in the project)."""
    return pd.read_csv(os.path.join(WORK_DIR, "submission_v2.csv")).set_index("id").people


def h6_from(prayer: pd.Series) -> pd.Series:
    """H6: 0.5 x the `prayer` hidden family (methods/hidden.py) + 0.5 x v2, the round 4/5 accepted hidden method."""
    h = holes()
    ids = h.id[h.kind == "hidden"].values
    v2 = source("v2")
    return 0.5 * prayer.reindex(ids) + 0.5 * v2.reindex(ids)


def _m_cdh() -> pd.Series:
    """Round 9: M4 (50/50 of v2's missing and group), except on cameras C, D and H where group's prediction equals the
    straight line (no strong partner released): there v2's missing value alone."""
    g = source("miss:group")
    v2 = source("v2").reindex(g.index)
    h = holes().set_index("id")
    ref = h.reference.reindex(g.index)
    cdh = h.unit.reindex(g.index).isin(["cam_C", "cam_D", "cam_H"]) & ((g - ref).abs() < 1e-6)
    return (0.5 * v2 + 0.5 * g).where(~cdh, v2)


def _h6_lv_all() -> pd.Series:
    """Round 11: H6 with LV-CL's block level on every hidden camera (methods/r10_level.py)."""
    from methods import r10_level as LV
    h6 = source("H6")
    R = LV.run_hidden_real(h6)
    out = h6.copy()
    out.loc[R.id.values] = R["LV-CL"].values
    return out


def hf_afr_fri_from(A: pd.DataFrame) -> pd.Series:
    """Round 13b: hidden-future = v2, except on the FRIDAY cam_B / cam_G rows: AFR = exp(0.5 log v2 + 0.5 log AFR_x)
    (methods/afr.py). A: DataFrame id, v2, AFR_x, AFR (as cache/r13b_afr_real.pkl in the project)."""
    v2 = source("v2")
    h = holes()
    ids = h.id[h.kind == "hidden-future"].values
    out = v2.reindex(ids).astype(float).copy()
    A = A.set_index("id")
    fri = h.id[(h.kind == "hidden-future") & (h.recording == FRI) & h.unit.isin(["cam_B", "cam_G"])].values
    assert set(A.index) == set(fri), "AFR must cover exactly the Friday B/G hidden-future rows"
    assert (A.v2.reindex(fri) - v2.reindex(fri)).abs().max() < 5e-4, "AFR built on another v2"
    out.loc[fri] = A.AFR.reindex(fri).values
    return out


# ---------------------------------------------------------------------------------------
# Rounds 20-22: the independent "fresh" model and the two mixes used by the selected files (unchanged recipes)
# ---------------------------------------------------------------------------------------
# FRESH20 = fresh/pred_fresh.csv, written by fresh/build.py from data/train.csv and data/test.csv only (build.py runs it
# as a separate process; its own causality audit runs with --audit).
R20_FRESH = os.path.join(ev.ROOT, "fresh", "pred_fresh.csv")
JUMUAH_WIN = (-90, 90)          # target minute from Dhuhr: the Jumu'ah window (round 13)
R21_W = {"shape": 0.35}         # round 21: weight of the fresh model in the Saturday D hidden shape mix
R22_W = {"ae": 0.50, "other": 0.20}   # round 22: weight of the fresh model in the missing mix
R22_TWINS = ("cam_A", "cam_E")        # twin views: the fresh model fills one from the other
_SCORED_UNITS = [f"cam_{c}" for c in "ABCDEFGH"]


def _fresh20() -> pd.Series:
    f = pd.read_csv(R20_FRESH).set_index("id").people
    assert f.index.is_unique and len(f) == 4457 and np.isfinite(f.values).all()
    return f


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


def _r21_shape_mix(recording: str, units: tuple):
    """Shape-only mix (round 21, "H21SD" for Saturday cam_D): per camera, FRESH20 is rescaled to the base's sums inside
    and outside the Dhuhr window, then mixed (1 - w) base + w fresh; the two window sums of the result equal the base's."""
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


def _r22_missing_mix(recording: str):
    """Round 22 ("miss:X22S" for Saturday): miss:CDH with the missing rows of cams A-H of one test day mixed with FRESH20,
    weight 0.5 on cam_A / cam_E and 0.2 on the other cameras."""
    def fn() -> pd.Series:
        out = source("miss:CDH").copy()
        h = holes()
        g = h[(h.recording == recording) & (h.kind == "missing") & h.unit.isin(_SCORED_UNITS)]
        ids = g.id.values
        w = np.where(g.unit.isin(R22_TWINS).values, R22_W["ae"], R22_W["other"])
        out.loc[ids] = (1 - w) * out.reindex(ids).round(DECIMALS).values + w * source("FRESH20").reindex(ids).values
        return out
    return fn


# ---------------------------------------------------------------------------------------
# Adjustments (unchanged from the project's compose.py)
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


# ---------------------------------------------------------------------------------------
# Composition (unchanged)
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


# ---------------------------------------------------------------------------------------
# The two files (the same specs as the project's compose.py)
# ---------------------------------------------------------------------------------------
FRI_B_HID = Rows(FRI, "hidden", "cam_B")
SAT_D_HID = Rows(SAT, "hidden", "cam_D")
SAT_D_HF = Rows(SAT, "hidden-future", "cam_D")

ADJ_FRI_B = Scale(FRI_B_HID, FRI_B_FACTOR, "Friday B level: B did not grow with D in the test week "
                                           "(board-confirmed by probe_r5_friB_level, hidden -0.028)")
ADJ_JUMUA_B = Scale(WindowRows(FRI, "hidden", "cam_B"), JUMUA_B_FACTOR, "Friday B hidden, Jumu'ah window: SR level (task D)")
ADJ_JUMUA_G = Scale(WindowRows(FRI, "hidden", "cam_G"), JUMUA_G_FACTOR, "Friday G hidden, Jumu'ah window: SR level (task D)")
ADJ_SAT_D_CAUSAL = (LevelTo(SAT_D_HID, "v2", SAT_D_MULT, "Saturday D level hedge: mean = v2 x 1.07, H6's shape"),
                    CausalGrowthHedge(SAT_D_HF, 0.5, "Saturday D hidden-future: causal per-cycle growth hedge"))

# >>> F1 forecast and final changes (rounds 44-46; options: rest=none k=0.95 missnet=none hfg=none hfog=shrunk d1=1.08 d2=1.2 damp=p2 damp_d=0.3333)
from methods.hfog import HFOG  # noqa: E402
# Saturday forecast = v2 x exp(g x S3) (methods/flow_f1.py; strict (b): inputs from rows <= now only); the first pick uses the
# gains x 1.5, the second x 3.0; both leave the Isha cycle at v2.
F1_MULTS = {"fc:FIN1SAT0": 1.5, "fc:FIN2SAT0": 3.0}


def _f1_sat(mult):
    def fn() -> pd.Series:
        from methods import flow_f1 as F1M
        out = source("v2").copy()
        g = {k: mult * v for k, v in F1M.F1_GAINS.items()}
        p = F1M.predict(source("v2"), [SAT], gains=g, skip_isha=True)
        out.loc[p.index] = p.values
        return out
    return fn


def _f1_kws():
    """the options of every F1 source of the two picks (build.py step 7c audits each)"""
    from methods import flow_f1 as F1M
    return {n: dict(gains={k: m * v for k, v in F1M.F1_GAINS.items()}, skip_isha=True) for n, m in F1_MULTS.items()}


def _f1_class(h: pd.DataFrame) -> np.ndarray:
    from methods import flow_f1 as F1M
    ph = np.array([F1M.phase_of(d, w, int(t)) for d, w, t in zip(h.day, h.weekday, h.minute_of_day)])
    return (h.unit.isin(list(F1M.UP)).values & (ph == "after"))


def _rest(base, k):
    """REST-class Saturday forecast rows (not cameras A/E/F in the after phase), all 13 cameras, x k (round 44 test 1)."""
    def fn() -> pd.Series:
        out = source(base).copy()
        h = holes()
        g = h[(h.recording == SAT) & (h.kind == "forecast")]
        ids = g.id.values[~_f1_class(g)]
        out.loc[ids] = out.loc[ids].values * k
        return out
    return fn


def _im_line(base):
    """Saturday missing rows of cameras I-M = the straight line (the organizers' missing recipe, from released values)."""
    def fn() -> pd.Series:
        out = source(base).copy()
        h = holes()
        g = h[(h.recording == SAT) & (h.kind == "missing") & ~h.unit.isin(_SCORED_UNITS)]
        assert np.isfinite(g.reference).all() and set(g.id) <= set(out.index)
        out.loc[g.id.values] = g.reference.values
        return out
    return fn


def _missnet_aef(base, lam=0.5):
    """Saturday missing rows of cams A/E/F = (1 - lam) x base + lam x the camera-network fill (methods/netfill.py)."""
    def fn() -> pd.Series:
        from methods import netfill as NF
        out = source(base).copy()
        full, rel, h = ev.load_data()
        g = h[(h.recording == SAT) & (h.kind == "missing") & h.unit.isin(NF.AEF)].reset_index(drop=True)
        line, net = NF.net_fill(g, rel[SAT].values)
        assert np.abs(line - g.reference.values).max() < 1e-6
        out.loc[g.id.values] = (1 - lam) * out.loc[g.id.values].values + lam * net
        return out
    return fn


def _hfg_factor(view, g):
    from methods import flow_f1 as F1M
    R = F1M.frame(view, g)
    gain = np.array([F1M.F1_GAINS.get(("cam_A", p, hb), 0.0) for p, hb in zip(R.phase, R.hb)])
    skip = np.array([F1M.is_isha_now(view.day, int(n)) for n in R.now_minute_of_day])
    return np.exp(0.75 * 1.5 * np.where(skip, 0.0, gain * R.S3.values))


def _hfg(base):
    """Saturday D hidden-future rows x exp(0.75 x 1.5 x m1), m1 = F1's log move at gain x 1 read at `now` (round 44 test 4)."""
    def fn() -> pd.Series:
        out = source(base).copy()
        full, rel, h = ev.load_data()
        g = h[(h.recording == SAT) & (h.kind == "hidden-future") & (h.unit == "cam_D")].reset_index(drop=True)
        out.loc[g.id.values] = out.loc[g.id.values].values * _hfg_factor(rel[SAT], g)
        return out
    return fn


def _damp(base, d):
    """Saturday Maghrib cycle (now 1119): forecast rows of cameras A/E/F whose prediction is above the last released value
    (the forecast reference, read at now) move to last x (1 + (pred / last - 1) x d)."""
    def fn() -> pd.Series:
        from methods import flow_f1 as F1M
        out = source(base).copy()
        h = holes()
        g = h[(h.recording == SAT) & (h.kind == "forecast") & h.unit.isin(list(F1M.UP)) & (h.now_minute_of_day == 1119)]
        last = g.reference.values
        p = out.loc[g.id.values].values
        up = np.isfinite(last) & (last > 0) & (p > last)
        out.loc[g.id.values[up]] = last[up] * (1 + (p[up] / last[up] - 1) * d)
        return out
    return fn


HFG_USED = False
HFOG_USED = True
SOURCES["fc:FIN1SAT0"] = _f1_sat(1.5)
SOURCES["miss:FIN1S0"] = _im_line("miss:X22S")
SOURCES["fc:FIN2SAT0"] = _f1_sat(3.0)
SOURCES["fc:FIN2SAT2"] = _damp("fc:FIN2SAT0", 0.3333333333333333)
SOURCES["miss:FIN2S0"] = _im_line("miss:X22S")
# <<< F1 forecast and final changes


SPECS = {
    "sub_r46_pick1_final.csv": Spec(forecast="fc:FIN1SAT0", missing="miss:FIN1S0", hidden="H6LVALL", hidden_future="hf:AFRFRI",
              adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G, LevelTo(SAT_D_HID, "H6LVALL", 1.08, "pick 1 hidden-D level x d1"), HFOG(SAT, "cam_D")),
              purpose="FIRST PICK: F1 gains x 1.5 (noIsha); I-M missing = straight line; D hidden H6LVALL x 1.080; D HF v2; then HF-OG on the D hidden-future rows (own-growth level from this file's own HF values, K0 30, clip 0.30)"),
    "sub_r46_pick2_final.csv": Spec(forecast="fc:FIN2SAT2", missing="miss:FIN2S0", hidden="H21SD", hidden_future="hf:AFRFRI",
              adjustments=(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G, LevelTo(SAT_D_HID, "H6LVALL", 1.2, "pick 2 hidden-D level x d2 of pick 1's H6LVALL level"), ADJ_SAT_D_CAUSAL[1], HFOG(SAT, "cam_D")),
              purpose="SECOND PICK: F1 gains x 3.0 (noIsha); I-M missing = straight line; Saturday Maghrib-cycle A/E/F forecast rises damped to 0.333; D hidden H21SD shape at x 1.200 of pick 1's H6LVALL level; D HF v2 x causal growth hedge; then HF-OG on the D hidden-future rows (own-growth level from this file's own HF values, K0 30, clip 0.30)"),
}
# Intermediate file (not written): the base of the Jumu'ah factors (round 14 computed them on sub_r13b_fri_hf.csv).
# Its Friday rows are those of both selected files before the two Jumu'ah factors.
BASE_FOR_JUMUA = Spec(missing="miss:CDH", hidden="H6LVALL", hidden_future="hf:AFRFRI", adjustments=(ADJ_FRI_B,))
