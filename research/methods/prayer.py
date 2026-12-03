"""
Prayer curves (round 3): how the crowd at each camera changes around each adhan.

PRAYER TIMES USED (external input, stated for the forum thread). The adhan minutes come from
evaluation.prayer_times, which computes them astronomically (no downloaded timetable, no API):
  * low-precision solar formulas (U.S. Naval Observatory / Astronomical Almanac) for declination and
    equation of time; accuracy about one minute;
  * Madinah, latitude 24.4672 N, longitude 39.6112 E, time zone UTC+3;
  * Umm al-Qura convention: Dhuhr = solar noon; Asr = shadow factor 1; Maghrib = sunset (sun altitude
    -0.833 deg); Isha = Maghrib + 90 minutes; Fajr = sun 18.5 deg below the horizon.
The same formula is in reference/v2/prayer.py (v2's copy; identical numbers).

For a camera, a weekday type (Fri / Sat) and a prayer (fajr, dhuhr, asr, maghrib, isha), the
curve gives the expected MULTIPLICATIVE change of the count at `m` minutes from the adhan
(m in [-60, +90]) relative to the level just before the adhan (the mean over m = -10..-1):

    curve = 1.0  -> same level as just before the adhan
    curve = 0.6  -> 40% fewer people
    curve = 2.0  -> twice as many

How it is learned (plain words). Every recording that covers part of a prayer window gives,
per camera, a series of log counts against minutes-from-adhan. Days differ in level (busier
weeks, Friday vs Saturday), so each day is allowed its own constant: log x(day, m) =
day level + shape(m). The shape is the average over days after removing each day's level
(an alternating-means fit, which also works when a day only covers part of the window, as the
released rows of the test days do). The shape is then smoothed over 5 minutes and shifted so
that it is 0 (curve = 1) just before the adhan.

`PrayerCurves().fit(recordings)` learns only from the recordings it is given, so inside the
harness it is fitted on the fold's allowed data (train.full + train.released) and never sees
a target's hidden truth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluation as ev

PRAYERS = ("fajr", "dhuhr", "asr", "maghrib", "isha")
WIN = np.arange(-60, 91)              # minutes from adhan
PRE = (WIN >= -10) & (WIN <= -1)       # "just before the adhan"
SMOOTH = 5
MIN_POINTS = 20                        # minutes a day must cover in a window to contribute


def wd_type(weekday: str) -> str:
    return "Fri" if weekday.startswith("Fri") else "Sat"


def day_windows(rec, prayers=PRAYERS):
    """Yield (prayer, log-count matrix len(WIN) x 13) for every prayer window the recording touches."""
    P = ev.prayer_times(rec.day)
    for p in prayers:
        t = np.rint(P[p] + WIN).astype(int)
        ok = (t >= 0) & (t < 1440)
        L = np.full((len(WIN), len(ev.UNITS)), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            L[ok] = np.log(np.where(rec.values[t[ok]] > 0, rec.values[t[ok]], np.nan))
        if np.isfinite(L).sum() >= MIN_POINTS:
            yield p, L


def two_way_shape(series: list, iters: int = 20):
    """series: list of 1-D arrays over WIN (NaN = no data). Fit log x = c_day + shape(m).
    Returns (shape normalised to 0 just before the adhan, number of days)."""
    X = np.vstack(series)
    ok = np.isfinite(X)
    c = np.zeros(len(X))
    shape = np.zeros(X.shape[1])
    for _ in range(iters):
        with np.errstate(invalid="ignore"):
            shape = np.nanmean(np.where(ok, X - c[:, None], np.nan), 0)
            c = np.nanmean(np.where(ok, X - shape[None, :], np.nan), 1)
    have = np.isfinite(shape)
    if have.sum() < 2:
        return None, 0
    shape = np.interp(WIN, WIN[have], shape[have])
    shape = pd.Series(shape).rolling(SMOOTH, center=True, min_periods=1).mean().values
    shape = shape - shape[PRE].mean()
    return shape, len(X)


class PrayerCurves:
    """Learn curves from a list of Recording objects; query them with curve() or change()."""

    def __init__(self, prayers=PRAYERS):
        self.prayers = prayers

    def fit(self, recs):
        data = {}
        for r in recs:
            w = wd_type(r.weekday)
            for p, L in day_windows(r, self.prayers):
                for j, u in enumerate(ev.UNITS):
                    if np.isfinite(L[:, j]).sum() >= MIN_POINTS:
                        for key in ((u, w, p), (u, "all", p)):
                            data.setdefault(key, []).append(L[:, j])
        self.shapes, self.n_days = {}, {}
        for key, series in data.items():
            s, n = two_way_shape(series)
            if s is not None:
                self.shapes[key], self.n_days[key] = s, n
        return self

    def fit_train(self, train):
        """Fit on everything a harness fold allows (full days + released views)."""
        return self.fit(list(train.full.values()) + list(train.released.values()))

    def shape(self, camera, weekday_type, prayer):
        for key in ((camera, weekday_type, prayer), (camera, "all", prayer)):
            if key in self.shapes:
                return self.shapes[key]
        return None

    def curve(self, camera: str, weekday_type: str, prayer: str, minutes_from_adhan) -> np.ndarray:
        """Expected multiplicative change relative to the level just before the adhan
        (1.0 where unknown or outside [-60, +90])."""
        s = self.shape(camera, weekday_type, prayer)
        m = np.asarray(minutes_from_adhan, float)
        if s is None:
            return np.ones_like(m)
        inside = (m >= WIN[0]) & (m <= WIN[-1])
        return np.where(inside, np.exp(np.interp(m, WIN, s)), 1.0)

    def change(self, camera: str, day: str, weekday: str, t0, t1) -> np.ndarray:
        """Expected multiplicative change of `camera` from minute t0 to minute t1 of `day`.
        Uses the prayer whose window [-60, +90] contains both minutes (if two do, the one whose
        adhan is closest to t1); 1.0 if none does."""
        t0 = np.broadcast_to(np.asarray(t0, float), np.shape(t1)).astype(float)
        t1 = np.asarray(t1, float)
        P = ev.prayer_times(day)
        w = wd_type(weekday)
        out = np.ones(np.shape(t1))
        best = np.full(np.shape(t1), np.inf)
        for p in self.prayers:
            s = self.shape(camera, w, p)
            if s is None:
                continue
            m0, m1 = t0 - P[p], t1 - P[p]
            ok = (m0 >= WIN[0]) & (m0 <= WIN[-1]) & (m1 >= WIN[0]) & (m1 <= WIN[-1]) & (np.abs(m1) < best)
            if ok.any():
                c = np.exp(np.interp(m1, WIN, s) - np.interp(m0, WIN, s))
                out = np.where(ok, c, out)
                best = np.where(ok, np.abs(m1), best)
        return out


class PrayerCurveForecast:
    """Quick usefulness check (no tuning): forecast = last value x prayer-curve change from
    `now` to the target minute; hidden-future = reference x the hidden camera's own curve
    change. Every other hole gets its reference."""

    def __init__(self, seed: int = 0, kinds=("forecast", "hidden-future"), strict: bool = True):
        """strict=True: the curves used on a day are fitted WITHOUT any recording of that day, so
        no released row after `now` of the target day can shape them. strict=False fits on
        everything the fold allows (the rules allow training on any released row, but the
        target day's later blocks then inform its own earlier forecasts)."""
        self.kinds, self.strict = kinds, strict

    def fit(self, train):
        self.recs = list(train.full.values()) + list(train.released.values())
        self._pc = {}
        return self

    def curves_for(self, day):
        key = day if self.strict else None
        if key not in self._pc:
            use = [r for r in self.recs if not (self.strict and r.day == day)]
            self._pc[key] = PrayerCurves().fit(use)
        return self._pc[key]

    def predict(self, rec, holes):
        pred = holes["reference"].values.astype(float).copy()
        pc = self.curves_for(rec.day)
        for i, x in enumerate(holes.itertuples(index=False)):
            if x.kind in self.kinds and np.isfinite(x.now_minute_of_day):
                pred[i] *= float(pc.change(x.unit, rec.day, rec.weekday, x.now_minute_of_day, x.minute_of_day))
        return pred
