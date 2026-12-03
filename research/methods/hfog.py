"""
HF-OG: hidden-future rows of the all-day hidden camera rescaled, per cycle, to the own-growth level (round 46; ported from
the fresh-eyes session's incoming/fresh/hfog.py + build_hfog.py, board-tested on Friday: shrunk 0.696, full 0.697).
Self-contained (imports evaluation only), so the final package can copy it unchanged.

For a hidden-future cycle `now` = n of camera u on test day d (u hidden all day on d, released on the other test day o):
  growth g_Y(day, <= n)  median over released minutes m <= n of smooth5(Y on day)(m) / smooth5(Y on the same weekday one week
                         earlier)(warp(m)), earlier smooth >= 1, at least 20 minutes; smooth5 = centred 5-minute mean of the
                         released values (min 2); on the target day the values after n are blanked BEFORE smoothing
  gap(n)                 median over Y in {A, C, E, F, H} of log g_Y(Sat 19) - log g_Y(Fri 18); the target day up to n, the
                         other test day in full (both are released rows; on Saturday the other day is Friday 18, an earlier day)
  EG_u(n)                g_u(o) x exp(-gap) on Friday, x exp(+gap) on Saturday
  B_u(n)                 sum of the file's own hidden-future values of u over the non-Jumu'ah rows with now <= n / sum of
                         own-history (smooth5 of u one week earlier at the warped minute) over the same rows
  f_u(n)                 exp(clip(log(EG_u / B_u) x k / (k + K0), -CLIP, +CLIP)), k = non-Jumu'ah rows of u with now <= n
  new value              round(old x f_u(n), 3); Friday Jumu'ah-window rows (Dhuhr +-90, target minute) unchanged
Defaults K0 = 30, CLIP = 0.30 (the board kept the shrunk version: 0.696 vs 0.697 without shrinkage).
Prayer anchors: our prayer times (evaluation.prayer_times) rounded to 0.1 minute, as in the board-tested build;
warp = piecewise linear on Dhuhr, Asr, Maghrib, Isha (extended +-600 minutes).
Inputs of cycle n: the target day's released rows <= n, the file's own hidden-future values of cycles <= n, the training
days, the other test day's released rows. Nothing of the target day after n (audit()).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

K0, CLIP = 30.0, 0.30
PR = ("dhuhr", "asr", "maghrib", "isha")
GAPCAMS = ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H")
DAYS = {"2026-09-18": "Fri", "2026-09-19": "Sat"}
OTHER = {"2026-09-18": "2026-09-19", "2026-09-19": "2026-09-18"}
EARLY = {"2026-09-18": "2026-09-11", "2026-09-19": "2026-09-12"}


def ptime(day, p):
    return round(float(ev.prayer_times(day)[p]), 1)


def warp(m, day_from, day_to):
    a = np.array([ptime(day_from, p) for p in PR])
    b = np.array([ptime(day_to, p) for p in PR])
    a = np.r_[a[0] - 600, a, a[-1] + 600]
    b = np.r_[b[0] - 600, b, b[-1] + 600]
    return np.interp(m, a, b)


def sm5(s: pd.Series) -> pd.Series:
    return s.rolling(5, center=True, min_periods=2).mean()


def _frame(values) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(values, float), columns=list(ev.UNITS))


class Data:
    """grids (minute x camera) of the two test days' released rows and of the two week-2 training days"""

    def __init__(self):
        full, rel, holes = ev.load_data()
        self.holes = holes
        self.rel = {}
        for r in rel.values():
            if r.day in DAYS:
                self.rel[r.day] = _frame(r.values)
        self.early = {}
        for r in full.values():
            if r.day in EARLY.values():
                assert r.day not in self.early, "one full recording per early day expected"
                self.early[r.day] = _frame(r.values)
        assert set(self.rel) == set(DAYS) and set(self.early) == set(EARLY.values())


_D = {}


def data() -> Data:
    if "d" not in _D:
        _D["d"] = Data()
    return _D["d"]


def jum_mask(day, mins):
    mins = np.asarray(mins, float)
    if DAYS[day] != "Fri":
        return np.zeros(len(mins), bool)
    d = ptime(day, "dhuhr")
    return (mins >= d - 90) & (mins <= d + 90)


def growth(day, Y, G, upto=None):
    T = data().early[EARLY[day]]
    s = G[Y] if upto is None else G[Y].where(G.index <= upto)
    sm = sm5(s)
    m = s.dropna().index.values
    w = np.round(warp(m.astype(float), day, EARLY[day])).astype(int)
    a = sm.reindex(m).values
    e = sm5(T[Y]).reindex(w).values
    ok = np.isfinite(a) & np.isfinite(e) & (e >= 1)
    return float(np.median(a[ok] / e[ok])) if ok.sum() >= 20 else np.nan


def own_hist(day, u, mins):
    T = data().early[EARLY[day]]
    w = np.round(warp(np.asarray(mins, float), day, EARLY[day])).astype(int)
    return sm5(T[u]).reindex(w).values


def factors(values: pd.Series, day: str, u: str, k0=K0, clip=CLIP, Gt=None, Go=None):
    """values: Series id -> the file's own prediction (at least its hidden-future rows of u on `day`).
    Returns (Series id -> new rounded value for those rows, DataFrame per cycle). Gt / Go: target / other day grids (audits)."""
    D = data()
    h = D.holes
    od = OTHER[day]
    Gt = D.rel[day] if Gt is None else Gt
    Go = D.rel[od] if Go is None else Go
    x = h[(h.day == day) & (h.unit == u) & (h.kind == "hidden-future")].copy()
    x["people"] = values.reindex(x.id).values.astype(float)
    assert np.isfinite(x.people).all()
    x["now"] = x.now_minute_of_day.astype(int)
    x["hst"] = own_hist(day, u, x.minute_of_day.values)
    x["jum"] = jum_mask(day, x.minute_of_day.values)
    g_other_u = growth(od, u, Go)
    g_other = {Y: growth(od, Y, Go) for Y in GAPCAMS}
    out = pd.Series(x.people.values.copy(), index=x.id.values)      # a copy: B_u must read the file's own values
    info = []
    fri = DAYS[day] == "Fri"
    for n in sorted(x.now.unique()):
        rows = (x.now == n).values
        if x.jum.values[rows].all():
            info.append(dict(now=n, gap=np.nan, EG=np.nan, B=np.nan, raw=1.0, k=0, f=1.0))
            continue
        g_t = {Y: growth(day, Y, Gt, upto=n) for Y in GAPCAMS}
        diffs = [(np.log(g_other[Y]) - np.log(g_t[Y])) if fri else (np.log(g_t[Y]) - np.log(g_other[Y]))
                 for Y in GAPCAMS if np.isfinite(g_t[Y]) and np.isfinite(g_other[Y])]
        gap = float(np.median(diffs)) if diffs else 0.0
        EG = g_other_u * np.exp(-gap if fri else gap)
        past = (x.now <= n).values & ~x.jum.values & np.isfinite(x.hst.values)
        Bn = x.people.values[past].sum() / x.hst.values[past].sum()
        raw = EG / Bn
        k = int(((x.now <= n).values & ~x.jum.values).sum())
        f = float(np.exp(np.clip(np.log(raw) * k / (k + k0), -clip, clip)))
        sel = rows & ~x.jum.values
        out[x.id.values[sel]] = np.round(x.people.values[sel] * f, 3)
        info.append(dict(now=n, gap=gap, EG=EG, B=Bn, raw=raw, k=k, f=f))
    return out, pd.DataFrame(info)


class HFOG:
    """compose adjustment: the hidden-future rows of `unit` on the day of `recording`, rescaled by HF-OG computed from the
    composed file's OWN values (so it acts on top of every earlier part / adjustment, e.g. pick 2's growth hedge)."""

    def __init__(self, recording, unit, k0=K0, clip=CLIP, why=""):
        self.recording, self.unit, self.k0, self.clip, self.why = recording, unit, k0, clip, why

    def day(self):
        h = data().holes
        return h.day[h.recording == self.recording].iloc[0]

    def apply(self, s: pd.Series) -> pd.Series:
        new, _ = factors(s, self.day(), self.unit, self.k0, self.clip)
        s.loc[new.index] = new.values
        return s


def audit(values: pd.Series, day: str, u: str, k0=K0, clip=CLIP, seed=7):
    """for every cycle n: the target day's cells at minutes > n (every camera, released or not) -> U(0, 500), the file's
    hidden-future values of cycles > n (every camera of that day) -> U(0, 100); cycle n must not move. Returns
    (rows checked, worst |diff|, other-day sanity |diff|)."""
    D = data()
    h = D.holes
    rng = np.random.default_rng(seed)
    ref, _ = factors(values, day, u, k0, clip)
    x = h[(h.day == day) & (h.unit == u) & (h.kind == "hidden-future")]
    worst, n_rows = 0.0, 0
    for n in sorted(x.now_minute_of_day.unique().astype(int)):
        Gt = D.rel[day].copy()
        after = Gt.index > n
        Gt.loc[after, :] = rng.uniform(0, 500, Gt.loc[after, :].shape)
        v = values.copy()
        m = ((h.day == day) & (h.kind == "hidden-future") & (h.now_minute_of_day > n)).values
        v.loc[h.id.values[m]] = rng.uniform(0, 100, m.sum())
        alt, _ = factors(v, day, u, k0, clip, Gt=Gt)
        ids = x.id[x.now_minute_of_day == n].values
        worst = max(worst, float(np.max(np.abs(alt.reindex(ids).values - ref.reindex(ids).values))))
        n_rows += len(ids)
    Go = D.rel[OTHER[day]] * rng.uniform(0.5, 2, D.rel[OTHER[day]].shape)
    a, _ = factors(values, day, u, k0, clip, Go=Go)
    sanity = float(np.max(np.abs(a.values - ref.reindex(a.index).values)))
    return n_rows, worst, sanity


class HidOG:
    """compose adjustment (round 46 section 2, Friday mirror only): the HIDDEN rows of `unit` on the day of `recording`, outside
    the Friday Jumu'ah window, x one day-level factor = expected own growth / (file level / own-history). Expected own growth =
    the camera's growth on the other test day x exp(-+gap), gap from both test days in full (hidden holes may use the whole
    released table). The same rule as the board-confirmed Friday B factor 0.9274 (which it reproduces: B factor x1.002)."""

    def __init__(self, recording, unit, why=""):
        self.recording, self.unit, self.why = recording, unit, why

    def factor(self, s: pd.Series) -> float:
        D = data()
        h = D.holes
        day = h.day[h.recording == self.recording].iloc[0]
        od = OTHER[day]
        gap = float(np.median([np.log(growth("2026-09-19", Y, D.rel["2026-09-19"])) - np.log(growth("2026-09-18", Y, D.rel["2026-09-18"]))
                               for Y in GAPCAMS]))
        EG = growth(od, self.unit, D.rel[od]) * np.exp(-gap if DAYS[day] == "Fri" else gap)
        x = h[(h.recording == self.recording) & (h.unit == self.unit) & (h.kind == "hidden")]
        hst = own_hist(day, self.unit, x.minute_of_day.values)
        ok = ~jum_mask(day, x.minute_of_day.values) & np.isfinite(hst)
        return float(EG / (s.reindex(x.id.values[ok]).sum() / hst[ok].sum()))

    def apply(self, s: pd.Series) -> pd.Series:
        h = data().holes
        x = h[(h.recording == self.recording) & (h.unit == self.unit) & (h.kind == "hidden")]
        day = x.day.iloc[0]
        ids = x.id.values[~jum_mask(day, x.minute_of_day.values)]
        f = self.factor(s)
        s.loc[ids] = (s.loc[ids] * f).round(3)
        return s
