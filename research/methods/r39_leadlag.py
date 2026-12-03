"""
Round 39, task 2: who moves first, by phase.
Signal: d_u(t) = ls_u(t) - ls_u(t-1), ls_u = 5-minute centred mean of log(count + 1) (analysis only, not causal).
Phases (per day, each prayer's adhan a, Friday dhuhr = Jumu'ah, Fajr only on Sep 5):
  before = [a-45, a], after = [a+10, a+60], quiet = minutes outside every [a-45, a+60].
Cross-correlation for a pair (u, v) at lag L: corr(d_u(t), d_v(t+L)) over t in the phase set, both finite, pooled over the
days of a subset from per-unit sufficient statistics. L* = argmax over L in [-10, 10]; sub-minute L by a parabola through
L*-1, L*, L*+1. L* > 0: u moves first (v follows L* minutes later).
Units for the bootstrap (400 draws): one prayer window (day x prayer) for before / after, one 30-minute chunk for quiet.
SE = sd of the bootstrap L (sub-minute) and of corr(L*).
Subsets: all train days (Sep 4, 5, 11, 12), W1 (Sep 4/5), W2 (Sep 11/12), Fri (Sep 4/11), Sat (Sep 5/12),
TW = the released blocks of Fri 18 / Sat 19 (test week; a lag pair counts only inside one block).
    python methods/r39_leadlag.py -> reports/figures/round39_leadlag.txt, cache/r39/leadlag.pkl
"""
from __future__ import annotations

import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r14_common  # noqa: E402,F401
from methods.r39_fingerprints import day_values, recordings  # noqa: E402

warnings.simplefilter("ignore")
LAGS = np.arange(-10, 11)
CAMS = [f"cam_{c}" for c in "ABCDEFGH"]
ALLC = [f"cam_{c}" for c in "ABCDEFGHIJKLM"]
SUBSETS = {"all": ("2026-09-04", "2026-09-05", "2026-09-11", "2026-09-12"), "W1": ("2026-09-04", "2026-09-05"),
           "W2": ("2026-09-11", "2026-09-12"), "Fri": ("2026-09-04", "2026-09-11"), "Sat": ("2026-09-05", "2026-09-12"),
           "TW": ("2026-09-18", "2026-09-19")}
OUT = os.path.join(ev.CACHE_DIR, "r39")
FIG = os.path.join(ev.ROOT, "reports", "figures")
NB = 400


def signals(D, blockmask=None):
    """d[u] per day (1440), NaN where undefined; for test days, no smoothing / difference crosses a block edge."""
    out = {}
    for d, V in D.items():
        S = {}
        for u in ALLC:
            x = V[:, ev.UI[u]]
            l = np.log(np.clip(x, 0, None) + 1)
            ls = pd.Series(l).rolling(5, center=True, min_periods=3).mean().values
            dd = np.r_[np.nan, np.diff(ls)]
            if blockmask is not None and d in blockmask:
                bid = blockmask[d]
                same = np.r_[False, bid[1:] == bid[:-1]] & (bid >= 0)
                dd = np.where(same, dd, np.nan)
            S[u] = dd
        out[d] = S
    return out


def phase_units(d, wd):
    """list of (phase, unit id, minute array)."""
    P = ev.prayer_times(d)
    fri = wd.startswith("Fri")
    used = np.zeros(1440, bool)
    res = []
    for p in ("fajr", "dhuhr", "asr", "maghrib", "isha"):
        a = int(round(P[p]))
        cls = "jumuah" if (p == "dhuhr" and fri) else p
        res.append(("before", f"{d}:{cls}", np.arange(a - 45, a + 1), cls))
        res.append(("after", f"{d}:{cls}", np.arange(a + 10, a + 61), cls))
        used[max(a - 45, 0):min(a + 61, 1440)] = True
    q = np.flatnonzero(~used)
    for k in range(0, 1440, 30):
        m = q[(q >= k) & (q < k + 30)]
        if len(m):
            res.append(("quiet", f"{d}:q{k}", m, "quiet"))
    return res


def unit_stats(du, dv, t):
    """sufficient statistics per lag: array (len(LAGS), 6) = n, sx, sy, sxx, syy, sxy."""
    out = np.zeros((len(LAGS), 6))
    for i, L in enumerate(LAGS):
        tt = t[(t + L >= 0) & (t + L < 1440) & (t >= 0)]
        x, y = du[tt], dv[tt + L]
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        out[i] = (len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum())
    return out


def corr_from(S):
    n, sx, sy, sxx, syy, sxy = S.T
    with np.errstate(all="ignore"):
        cov = sxy / n - sx * sy / n ** 2
        vx = sxx / n - (sx / n) ** 2
        vy = syy / n - (sy / n) ** 2
        return cov / np.sqrt(vx * vy), n


def peak(c):
    if not np.isfinite(c).any():
        return np.nan, np.nan
    i = int(np.nanargmax(c))
    L = float(LAGS[i])
    if 0 < i < len(c) - 1 and np.isfinite(c[i - 1]) and np.isfinite(c[i + 1]):
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        if den < 0:
            L += 0.5 * (c[i - 1] - c[i + 1]) / den
    return L, float(c[i])


def main():
    recs, full, released = recordings()
    D = day_values(recs)
    wd = {r.day: r.weekday for r in recs}
    bm = {}
    for lay, rn in ev.LAYOUTS.items():
        R = released[rn]
        bid = np.full(1440, -1)
        for k, b in enumerate(ev.released_blocks(R)):
            bid[np.asarray(b, int)] = k
        bm[R.day] = bid
    SG = signals(D, bm)
    rng = np.random.default_rng(39)
    # per (pair, unit) stats
    units = {d: phase_units(d, wd[d]) for d in D}
    rows = []
    curves = {}
    pairs = list(itertools.combinations(ALLC, 2))
    for u, v in pairs:
        for sub, days in SUBSETS.items():
            if sub != "TW" and (u[-1] in "IJKLM" or v[-1] in "IJKLM"):
                continue
            for ph in ("before", "after", "quiet"):
                st = []
                for d in days:
                    if d not in SG:
                        continue
                    for (p, uid, t, cls) in units[d]:
                        if p != ph:
                            continue
                        s = unit_stats(SG[d][u], SG[d][v], t)
                        if s[10, 0] >= 5:
                            st.append(s)
                if not st:
                    continue
                st = np.array(st)
                c, n = corr_from(st.sum(0))
                L, cm = peak(c)
                if not np.isfinite(L):
                    continue
                bl, bc = [], []
                for _ in range(NB):
                    k = rng.integers(0, len(st), len(st))
                    cb, _ = corr_from(st[k].sum(0))
                    lb, cbm = peak(cb)
                    bl.append(lb), bc.append(cbm)
                rows.append(dict(u=u[-1], v=v[-1], subset=sub, phase=ph, lag=L, corr=cm, corr0=float(c[10]),
                                 n=int(n[10]), units=len(st), lag_se=float(np.nanstd(bl)), corr_se=float(np.nanstd(bc)),
                                 lag_int=int(LAGS[int(np.nanargmax(c))])))
                curves[(u[-1], v[-1], sub, ph)] = c
    R = pd.DataFrame(rows)
    R.to_pickle(os.path.join(OUT, "leadlag.pkl"))
    pd.to_pickle(curves, os.path.join(OUT, "leadlag_curves.pkl"))
    report(R)


def fmt(r):
    if r is None:
        return "-"
    return f"{r.lag:+5.1f}±{r.lag_se:3.1f} c{r.cc:.2f}±{r.corr_se:.2f} n{r.n}"


def report(R):
    R = R.rename(columns={'corr': 'cc'})
    L = []
    say = lambda *a: (print(*a), L.append(" ".join(str(x) for x in a)))  # noqa: E731
    say("# Round 39, task 2: who moves first (methods/r39_leadlag.py)")
    say("# entry = lag (min; > 0: the FIRST camera of the pair moves first) ± bootstrap SE, peak corr ± SE, n = minute "
        "pairs at lag 0")
    say("# corr0 = correlation at lag 0. Signal: minute change of the 5-min centred mean of log(count+1).")
    K = R.set_index(["u", "v", "subset", "phase"])
    for ph in ("after", "before", "quiet"):
        say(f"\n## phase = {ph}")
        say(f"{'pair':5s} | " + " | ".join(f"{s:31s}" for s in SUBSETS))
        for (u, v), _ in R.groupby(["u", "v"]):
            if u in "IJKLM" or v in "IJKLM":
                continue
            cells = []
            for s in SUBSETS:
                k = (u, v, s, ph)
                cells.append(f"{fmt(K.loc[k]) if k in K.index else '-':31s}")
            say(f"{u}-{v}   | " + " | ".join(cells))
    say("\n## I-M (test week only), phase = all available")
    for ph in ("after", "before", "quiet"):
        g = R[(R.subset == "TW") & (R.phase == ph) & (R.u.isin(list("IJKLM")) | R.v.isin(list("IJKLM")))]
        g = g[g.n >= 30]
        if len(g):
            say(f"  {ph}: " + "; ".join(f"{a.u}-{a.v} {a.lag:+.1f} c{a.cc:.2f} n{a.n}" for a in g.itertuples()))
    # flips
    say("\n## Order flips between before and after (all train days; both |corr| >= 0.15, lags of opposite sign, |lag| >= 0.5)")
    A = R[R.subset == "all"].set_index(["u", "v", "phase"])
    for (u, v), _ in R[R.subset == "all"].groupby(["u", "v"]):
        try:
            a, b = A.loc[(u, v, "after")], A.loc[(u, v, "before")]
        except KeyError:
            continue
        flag = (a.cc >= 0.15 and b.cc >= 0.15 and np.sign(a.lag) != np.sign(b.lag) and abs(a.lag) >= 0.5
                and abs(b.lag) >= 0.5)
        say(f"  {u}-{v}: after {a.lag:+.1f} (c{a.cc:.2f}) | before {b.lag:+.1f} (c{b.cc:.2f})"
            + ("  <-- FLIP" if flag else ""))
    # camera order relative to A
    say("\n## Each camera relative to A (lag of X after A, minutes; positive = X later than A), per subset")
    for ph in ("after", "before", "quiet"):
        say(f"  {ph}:")
        for c in "BCDEFGH":
            parts = []
            for s in SUBSETS:
                k = ("A", c, s, ph)
                if k in K.index:
                    r = K.loc[k]
                    parts.append(f"{s} {r.lag:+.1f}±{r.lag_se:.1f} (c{r.cc:.2f})")
            say(f"    {c}: " + " | ".join(parts))
    open(os.path.join(FIG, "round39_leadlag.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
