"""
Round 5: camera-specific week-to-week growth, and the hidden / hidden-future methods built on it.

Growth of a camera between two days of the same weekday, one week apart
    g = median over matched minutes of  smooth(later day) / smooth(earlier day)
  * matched minutes: each minute of the later day is mapped to the same position relative to
    the prayers on the earlier day (ev.prayer_warp), so the 2-7 minute prayer shift between
    weeks does not look like growth;
  * smooth: the mean of the released values within +-2 minutes (5-minute window), because the
    counter is noisy (about 10% per minute on B and D, 22% on G);
  * only minutes where the later day's own value is released count (no extrapolation);
  * median, not mean: robust to a few crowd events (one surge cannot set a camera's growth).
We work with log growth (log g) so that "Saturday = Friday minus a gap" is additive.

Hidden method "own history x own growth" (reports/round_05_designs.md):
    estimate(cam, t) = smooth(cam on the same weekday one week earlier, at the prayer-aligned
                       minute) x expected growth of cam on this day
    expected log growth on Saturday  = own Friday log growth + gap
    expected log growth on Friday    = own Saturday log growth - gap
    gap = median over the cameras seen on both days of (Saturday log growth - Friday log growth)
The camera's own growth on the other weekday of the same week is needed. On the real test this
works for D on Saturday (D is visible on Friday Sep 18) and for B and G on Friday (both visible on
Saturday Sep 19). That reads the other test day for a hidden hole, which the rules allow
("Hidden and missing holes may use the whole released table").

Hidden-future (causal): the same, but the target day is read only up to `now` and the other
weekday of the same week only if it is EARLIER (Friday before Saturday). On Friday the camera's
own growth is therefore unknown, and the level factor is 1 (no change).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluation as ev
from methods import hidden as H

SMOOTH = 2               # +-2 minutes: 5-minute smoothing for growth measurement
MIN_LEVEL = 1.0          # ignore matched minutes where the earlier day's smoothed level is < 1 person
GAP_CAMS = ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H")   # never hidden on a test day


def smooth(V: np.ndarray, half: int = SMOOTH) -> np.ndarray:
    return H.window_means(V, -half, half)


def day_grid(recs) -> dict:
    """day -> (weekday, 1440 x 13 grid) combining every recording of that day (they never
    overlap; where two would, the first wins)."""
    out = {}
    for r in recs:
        if r.day in out:
            wd, V = out[r.day]
            out[r.day] = (wd, np.where(np.isfinite(V), V, r.values))
        else:
            out[r.day] = (r.weekday, np.array(r.values, float))
    return out


def matched(Vx: np.ndarray, day_x: str, Vh: np.ndarray, day_h: str, cam: str, upto: int | None = None,
            half: int = SMOOTH, min_level: float = MIN_LEVEL):
    """Matched minutes of camera `cam`: (t on day x, ratio smooth_x / smooth_h). If `upto` is
    given, day x is cut after that minute BEFORE smoothing (nothing later is read)."""
    j = ev.UI[cam]
    X = Vx[:, [j]].copy()
    if upto is not None:
        X[upto + 1:] = np.nan
    Sx = smooth(X, half)[:, 0]
    Sh = smooth(Vh[:, [j]], half)[:, 0]
    t = np.flatnonzero(np.isfinite(X[:, 0]))
    th = np.rint(ev.prayer_warp(day_x, day_h, t)).astype(int)
    ok = (th >= 0) & (th < 1440)
    t, th = t[ok], th[ok]
    sx, sh = Sx[t], Sh[th]
    ok = np.isfinite(sx) & np.isfinite(sh) & (sh >= min_level) & (sx > 0)
    return t[ok], sx[ok] / sh[ok]


def log_growth(Vx, day_x, Vh, day_h, cam, upto=None, half=SMOOTH):
    """(median log ratio, number of matched minutes); (nan, 0) without overlap."""
    t, r = matched(Vx, day_x, Vh, day_h, cam, upto, half)
    if len(r) == 0:
        return np.nan, 0
    return float(np.log(np.median(r))), int(len(r))


# ---------------------------------------------------------------------------------------
# Which days pair with which (inside a harness fold, or on the real test)
# ---------------------------------------------------------------------------------------
class DayBook:
    """All days an algorithm may read, as day grids: `hist` = fully observed days (train.full),
    `rel` = released views (train.released, which in a harness fold includes the transplanted
    targets, and on the real test the two test days)."""

    def __init__(self, train):
        self.hist = day_grid(train.full.values())
        self.rel = {}
        for r in train.released.values():
            wk = self.rel.setdefault(ev.week_of(r.day), {})
            wd = r.weekday[:3]
            if wd in wk and wk[wd][0] == r.day:          # two recordings of one day (Sep 5)
                wk[wd] = (r.day, np.where(np.isfinite(wk[wd][1]), wk[wd][1], r.values))
            elif wd not in wk:
                wk[wd] = (r.day, np.array(r.values, float))

    def history_day(self, day: str, weekday: str, cam: str):
        """The fully observed day of the same weekday closest in time (another week) on which
        `cam` is observed: (day, grid) or None."""
        best = None
        for d, (wd, V) in self.hist.items():
            if wd[:3] != weekday[:3] or d == day or not np.isfinite(V[:, ev.UI[cam]]).any():
                continue
            gap = abs((pd.Timestamp(d) - pd.Timestamp(day)).days)
            if best is None or gap < best[0]:
                best = (gap, d, V)
        return None if best is None else (best[1], best[2])

    def other_weekday(self, day: str, weekday: str):
        """The released view of the other weekday of the same week: (day, grid) or None."""
        other = "Sat" if weekday.startswith("Fri") else "Fri"
        return self.rel.get(ev.week_of(day), {}).get(other)


def expected_log_growth(book: DayBook, day: str, weekday: str, V: np.ndarray, cam: str,
                        source: str = "own", upto: int | None = None, causal: bool = False) -> dict:
    """Expected log growth of `cam` on (day, weekday) relative to its history day.

    source
      "own"    own growth on the other weekday of the same week +- the gap (the main method)
      "G"/"B"/"D"  growth of that camera measured on the target day itself (a partner)
      "all"    median growth of every camera measured on the target day (crowd-wide)
      "mix"    mean of "own" and "all" (log)
    V      the target day's released view (the hidden camera is blank on it)
    upto   read the target day only up to this minute (hidden-future)
    causal never read a later day: the other weekday is used only if it is earlier
    Returns dict(g=..., n=..., gap=..., parts=...) (g = nan when it cannot be computed)."""
    h = book.history_day(day, weekday, cam)
    out = dict(g=np.nan, gap=np.nan, own_other=np.nan, hist_day=None if h is None else h[0])
    if h is None:
        return out
    hd, Vh = h
    # growth of every camera on the target day (relative to the same weekday a week away)
    day_g = {}
    for c in ev.SCORED_UNITS:
        if c == cam:
            continue
        hc = book.history_day(day, weekday, c)
        if hc is None or hc[0] != hd:
            continue
        g, n = log_growth(V, day, Vh, hd, c, upto)
        if n >= 10:
            day_g[c] = g
    out["day_growth"] = day_g
    if source in ("G", "B", "D"):
        out["g"] = day_g.get(f"cam_{source}", np.nan)
        return out
    g_all = float(np.median(list(day_g.values()))) if day_g else np.nan
    if source == "all":
        out["g"] = g_all
        return out
    # own growth on the other weekday of the same week, then the weekday gap
    other = book.other_weekday(day, weekday)
    if other is None:
        return out
    od, Vo = other
    if causal and od > day:
        return out
    ho = book.history_day(od, "Sat" if weekday.startswith("Fri") else "Fri", cam)
    if ho is None:
        return out
    g_own, n_own = log_growth(Vo, od, ho[1], ho[0], cam)
    if n_own < 10:
        return out
    diffs = []
    for c in GAP_CAMS:
        if c not in day_g:
            continue
        hoc = book.history_day(od, "Sat" if weekday.startswith("Fri") else "Fri", c)
        if hoc is None or hoc[0] != ho[0]:
            continue
        go, n = log_growth(Vo, od, hoc[1], hoc[0], c)
        if n >= 10:
            # gap = (this weekday's growth) - (other weekday's growth), per camera
            diffs.append(day_g[c] - go)
    gap = float(np.median(diffs)) if diffs else 0.0
    out.update(own_other=g_own, gap=gap, n_gap=len(diffs))
    g = g_own + gap
    out["g"] = g if source == "own" else 0.5 * (g + g_all)
    return out


# ---------------------------------------------------------------------------------------
# The algorithm (harness interface). Forecast and missing holes: the reference.
# ---------------------------------------------------------------------------------------
HIDDEN_VARIANTS = {          # name -> (mode, growth source, history smoothing half-width)
    "G1": ("own", "own", 3), "G1s": ("own", "own", 7), "G2": ("own", "G", 3), "G3": ("own", "all", 3),
    "G4": ("own", "mix", 3), "L1": ("level", "own", 3), "L3": ("level", "all", 3), "M1": ("geo", "own", 3),
}
HF_VARIANTS = ("base", "C1", "C0")


class GrowthHidden:
    """Hidden and hidden-future holes from "own history x own growth" (reports/round_05_designs.md).

    hidden   one of HIDDEN_VARIANTS, or "base"
             own    history(aligned t, smoothed) x exp(expected growth)
             level  base(t) x L, L = sum(own) / sum(base) over the day's hidden minutes where own
                    exists: the base's minute-to-minute shape with own history's day level
             geo    geometric mean of own and base
    hf       "base" (the hidden-future base unchanged), "C1" (base x L_now) or "C0" (own at now+h)
    base     hidden base: dict hole id -> prediction (v2), or an algorithm object (fit/predict)
    hf_base  hidden-future base: dict or algorithm object (round 4's partner move, F2)
    Every variant falls back to the base where own history does not exist.
    Rows read: hidden holes read the whole released table (target day, the other test day, all
    training days). Hidden-future holes read the target day up to `now` only, the other weekday
    of the same week only if it is EARLIER, and the fully observed training days.
    """

    def __init__(self, base, hidden: str = "L1", hf: str = "base", hf_base=None, log: list | None = None):
        self.base, self.hidden, self.hf = base, hidden, hf
        self.hf_base = hf_base if hf_base is not None else base
        self.log = log

    def fit(self, train):
        self.book = DayBook(train)
        for b in {id(self.base): self.base, id(self.hf_base): self.hf_base}.values():
            if not isinstance(b, dict):
                b.fit(train)
        return self

    @staticmethod
    def _base_values(base, rec, holes, idx):
        if isinstance(base, dict):
            return np.array([base[i] for i in holes.id.values[idx]], float)
        return np.asarray(base.predict(rec, holes.iloc[idx]), float)

    def own_curve(self, day, weekday, cam, t, g, half=3):
        """history(aligned t) x exp(g), history smoothed +-half; NaN where it has no value."""
        h = self.book.history_day(day, weekday, cam)
        if h is None or not np.isfinite(g):
            return np.full(len(t), np.nan)
        hd, Vh = h
        S = smooth(Vh[:, [ev.UI[cam]]], half)[:, 0]
        th = np.rint(ev.prayer_warp(day, hd, np.asarray(t))).astype(int)
        ok = (th >= 0) & (th < 1440)
        out = np.full(len(t), np.nan)
        out[ok] = S[th[ok]] * np.exp(g)
        return out

    def target_day(self, rec):
        """The whole released day of the target (both recordings of Sep 5 together); hidden only."""
        d = self.book.rel.get(ev.week_of(rec.day), {}).get(rec.weekday[:3])
        if d is not None and d[0] == rec.day:
            return np.where(np.isfinite(rec.values), rec.values, d[1])
        return np.array(rec.values, float)

    def predict(self, rec, holes):
        pred = holes["reference"].values.astype(float).copy()
        hid = (holes.kind == "hidden").values
        if hid.any():
            V = self.target_day(rec)
            for u in holes.unit[hid].unique():
                idx = np.flatnonzero(hid & (holes.unit == u).values)
                b = self._base_values(self.base, rec, holes, idx)
                if self.hidden == "base":
                    pred[idx] = b
                    continue
                mode, src, half = HIDDEN_VARIANTS[self.hidden]
                t = holes.minute_of_day.values[idx].astype(int)
                eg = expected_log_growth(self.book, rec.day, rec.weekday, V, u, src)
                own = self.own_curve(rec.day, rec.weekday, u, t, eg["g"], half)
                ok = np.isfinite(own)
                L = own[ok].sum() / b[ok].sum() if ok.any() and b[ok].sum() > 0 else 1.0
                if self.log is not None:
                    self.log.append(dict(rec=rec.name, unit=u, kind="hidden", variant=self.hidden,
                                         g=eg["g"], gap=eg.get("gap"), own_other=eg.get("own_other"),
                                         L=L, cover=float(ok.mean()), hist_day=eg.get("hist_day")))
                if mode == "own":
                    p = np.where(ok, own, b)
                elif mode == "geo":
                    p = np.where(ok, np.sqrt(np.maximum(own, 0) * np.maximum(b, 0)), b)
                else:
                    p = b * L
                pred[idx] = p
        hf = (holes.kind == "hidden-future").values
        if hf.any():
            for (u, now), g in holes[hf].groupby(["unit", "now_minute_of_day"]):
                idx = holes.index.get_indexer(g.index)
                now = int(now)
                b = self._base_values(self.hf_base, rec, holes, idx)
                if self.hf == "base":
                    pred[idx] = b
                    continue
                V = np.array(rec.values, float)
                V[now + 1:] = np.nan                     # never read past `now`
                eg = expected_log_growth(self.book, rec.day, rec.weekday, V, u, "own", upto=now, causal=True)
                t = g.minute_of_day.values.astype(int)
                own = self.own_curve(rec.day, rec.weekday, u, t, eg["g"])
                ok = np.isfinite(own)
                if self.log is not None:
                    self.log.append(dict(rec=rec.name, unit=u, kind="hidden-future", variant=self.hf,
                                         now=now, g=eg["g"], gap=eg.get("gap"), cover=float(ok.mean())))
                if not ok.any():                          # Friday (own growth unknowable) or no history
                    pred[idx] = b
                elif self.hf == "C1":
                    pred[idx] = b * (own[ok].sum() / max(b[ok].sum(), 1e-9))
                else:
                    pred[idx] = np.where(ok, own, b)
        return np.clip(pred, 0, None)
