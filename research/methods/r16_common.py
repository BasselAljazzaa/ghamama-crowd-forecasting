"""
Round 16: shared helpers (reports/round_16_designs.md).

clock(shifts)        context manager: the prayer clock of chosen days moved by delta minutes per prayer, for every
                     component at once (evaluation.prayer_times, used by the H6 correction bins, LV-CL's warp and
                     our windows; and v2's own reference/v2 prayer.times, used by its profiles and d_* features).
                     Used only while PREDICTING the target day; training is untouched.
exit_priors(full)    leaders' (A/E/F) mean onset delay after the adhan per prayer class on the given full days
                     (Isha by weekday, falling back to all Isha), the round 15 A4 prior.
day_deltas(...)      delta_p = observed delay (round 15 A3 template fit on the released minutes, optionally only
                     minutes <= now) - prior, for the usable ordinary prayers (designs 1.3).
partner_lags(full)   whole-minute lag of each group partner behind each group target (onset_partner - onset_target),
                     ordinary prayers and Jumu'ah separately (designs B2), from full days only.
"""
from __future__ import annotations

import contextlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402,F401  (data cache)
import evaluation as ev  # noqa: E402
from methods import r15_delays as D15  # noqa: E402
from methods import r12_surge as SS  # noqa: E402

_ORIG_PT = ev.prayer_times
USABLE = {"Sat": ("dhuhr", "maghrib", "isha"), "Fri": ("maghrib", "isha")}   # designs 1.3: no Asr, no Jumu'ah
MAX_DELTA = 10.0
MIN_LEAD = 3          # forward kinds: the fitted onset must be <= now - 3


def wdk(wd: str) -> str:
    return "Fri" if wd.startswith("Fri") else "Sat"


def _v2lib():
    import baselines as B
    return B._import_code(B.V2_DIR)["lib"]


@contextlib.contextmanager
def clock(shifts: dict | None):
    """shifts: day -> {prayer: delta minutes}. Inside the block every prayer-time lookup of those days is moved."""
    if not shifts or not any(any(abs(v) > 0 for v in d.values()) for d in shifts.values()):
        yield
        return
    lib = _v2lib()
    orig_v2 = lib._ptimes

    def pt(day):
        out = dict(_ORIG_PT(day))
        for p, d in shifts.get(day, {}).items():
            out[p] = out[p] + d
        return out

    def pt_v2(day):
        out = dict(orig_v2(day))
        for p, d in shifts.get(day, {}).items():
            if p in out:
                out[p] = out[p] + d
        return out

    def clear():
        for day in shifts:
            lib._OFF.pop(day, None)
            for k in [k for k in lib._DP if k[1] == day]:
                lib._DP.pop(k, None)

    clear()
    ev.prayer_times = pt
    lib._ptimes = pt_v2
    try:
        yield
    finally:
        ev.prayer_times = _ORIG_PT
        lib._ptimes = orig_v2
        clear()


@contextlib.contextmanager
def clock_fixref(shifts: dict | None):
    """As clock(), but v2's alignment offset of a shifted day is computed against the UNSHIFTED reference day
    (reference/v2 lib.REFDAY = Fri 11). Needed when the shifted day is REFDAY itself (J Fri 11 folds): clock() moves
    both ends of that day's offset and the shift cancels in v2's profiles. For any other day it equals clock()."""
    lib = _v2lib()
    orig_pt = lib._ptimes
    with clock(shifts):
        patched = lib._ptimes
        orig_off = lib.offset

        def off(d):
            if d not in lib._OFF:
                a = np.array([patched(d)[k] for k in lib._PK])
                r = np.array([orig_pt(lib.REFDAY)[k] for k in lib._PK])
                lib._OFF[d] = np.rint(np.interp(np.arange(1440), a, r - a)).astype(int) if lib.ALIGN else np.zeros(1440, int)
            return lib._OFF[d]
        lib.offset = off
        for day in (shifts or {}):
            lib._OFF.pop(day, None)
            for k in [k for k in lib._DP if k[1] == day]:
                lib._DP.pop(k, None)
        try:
            yield
        finally:
            lib.offset = orig_off


_PRI: dict = {}


def exit_priors(full: dict) -> dict:
    """(class, 'Fri' | 'Sat' | 'all') -> leaders' mean onset delay (minutes after our adhan) on these full days."""
    key = tuple(sorted(full))
    if key in _PRI:
        return _PRI[key]
    X = D15.true_exits(full)
    G = D15.group_table(X)
    G = G[G.grp == "AEF"]
    out = {}
    for c, q in G.groupby("c"):
        out[(c, "all")] = float(q.d_on.mean())
        for w, qq in q.groupby("wd"):
            out[(c, wdk(w))] = float(qq.d_on.mean())
    _PRI[key] = out
    return out


_TM: dict = {}


def templates(full: dict) -> SS.Templates:
    key = tuple(sorted(full))
    if key not in _TM:
        _TM[key] = SS.Templates(full)
    return _TM[key]


def prior_of(pri: dict, c: str, wd: str) -> float:
    if c == "isha":
        return pri.get(("isha", wdk(wd)), pri.get(("isha", "all"), np.nan))
    return pri.get((c, "all"), np.nan)


def day_deltas(view, full: dict, upto: int | None = None, diag: list | None = None) -> dict:
    """{prayer: delta} for the usable ordinary prayers of this view (only minutes <= upto if given)."""
    tm, pri = templates(full), exit_priors(full)
    P = _ORIG_PT(view.day)
    E = {p: P[p] + SS.R8F.EXP_END[SS.pclass(p, view.weekday)] for p in ev.DAY_PRAYERS}
    out = {}
    for p in USABLE[wdk(view.weekday)]:
        c = SS.pclass(p, view.weekday)
        if upto is not None and not (E[p] - 30 <= upto <= E[p] + 75):
            continue
        f = D15.fit_exit(view.values, E[p], c, tm, view.weekday, upto=upto)
        pr = prior_of(pri, c, view.weekday)
        rec = dict(view=view.name, day=view.day, prayer=p, upto=upto, onset=np.nan if f is None else f[0],
                   prior=pr, delta=np.nan, used=False)
        if f is not None and np.isfinite(pr):
            d = float(f[0] - P[p] - pr)
            rec["delta"] = d
            ok = abs(d) <= MAX_DELTA and (upto is None or f[0] <= upto - MIN_LEAD)
            if ok:
                out[p] = d
                rec["used"] = True
        if diag is not None:
            diag.append(rec)
    return out


def partner_lags(full: dict) -> dict:
    """(target, partner, 'ord' | 'jum') -> whole-minute median of onset(partner) - onset(target) over the exits of
    these full days where both are recorded."""
    X = D15.true_exits(full)
    out = {}
    grp = ("cam_B", "cam_D", "cam_G")
    for jum in (False, True):
        q = X[(X.c == "jumuah") == jum]
        piv = q.pivot_table(index=["day", "prayer"], columns="unit", values="onset")
        for u in grp:
            for c in grp:
                if c == u or u not in piv or c not in piv:
                    continue
                d = (piv[c] - piv[u]).dropna()
                if len(d):
                    out[(u, c, "jum" if jum else "ord")] = int(np.round(np.median(d)))
    return out


def shift_col(x: np.ndarray, lag: int) -> np.ndarray:
    """y[t] = x[t + lag] (NaN beyond the ends)."""
    y = np.full_like(x, np.nan)
    if lag == 0:
        return x.copy()
    if lag > 0:
        y[:-lag] = x[lag:]
    else:
        y[-lag:] = x[:lag]
    return y
