"""Validation harness: test-layout simulation on train days + test-week checks."""
import numpy as np
import pandas as pd
from core import *

SHIFTS = [-24, -12, 0, 12, 24]
LAYOUT_OF = {"Fri": "2026-09-18", "Sat": "2026-09-19"}


def sim_sets(days, te, vdays=TRAIN_DAYS, shifts=SHIFTS):
    """Yield (vday, shift, R, H, sources) with references attached."""
    out = []
    for v in vdays:
        hid = HIDDEN[WEEKDAY[v]]
        others = {d: days[d] for d in TRAIN_DAYS if d != v}
        rk = {c: hidden_ranking(list(others.values()), c) for c in hid}
        for s in shifts:
            R, H = simulate(days[v], te, LAYOUT_OF[WEEKDAY[v]], s, hid, v)
            H["ref"] = references(R, H, rk)
            H["shift"] = s
            out.append((v, s, R, H, others, rk))
    return out


def test_week_sets(days, te):
    """Pseudo holes inside released windows of the test days (truth known).
    forecast: pseudo now = window start + 9, horizons 1..15 inside the window.
    hidden / hidden-future: hide the cams that are visible on this test day but
    hidden on the other test day (Fri: D, Sat: B, G)."""
    out = []
    for v in TEST_DAYS:
        T = days[v]
        lay = test_layout(te, v)
        rel = released_mask(te, v)
        wd = WEEKDAY[v]
        hid_real = HIDDEN[wd]
        pseudo_hid = HIDDEN["Sat" if wd == "Fri" else "Fri"]
        vis = [c for c in SCORED if c not in hid_real]
        anyrel = rel[:, [CI[c] for c in vis]].any(1)
        # windows of released minutes
        mins = np.where(anyrel)[0]
        wins = []
        st = mins[0]
        for a, b in zip(mins[:-1], mins[1:]):
            if b - a > 3:
                wins.append((st, a)); st = b
        wins.append((st, mins[-1]))
        srcs = {d: days[d] for d in TRAIN_DAYS}
        if v == "2026-09-19":
            srcs["2026-09-18"] = days["2026-09-18"]
        for off in (9, 6):
            R = T.copy()
            rows = []
            for (a, b) in wins:
                n = a + off
                if b - n < 10:
                    continue
                for m in range(n + 1, min(n + 15, b) + 1):
                    for c in vis:
                        if c in pseudo_hid:
                            continue
                        y = T[m, CI[c]]
                        if not np.isnan(y):
                            rows.append((c, m, "forecast", n, y))
                    for c in pseudo_hid:
                        y = T[m, CI[c]]
                        if not np.isnan(y):
                            rows.append((c, m, "hidden-future", n, y))
                R[n + 1: b + 1, :] = np.nan
            for (a, b) in wins:
                for m in range(a, b + 1):
                    for c in pseudo_hid:
                        y = T[m, CI[c]]
                        if not np.isnan(y) and m <= a + off:
                            rows.append((c, m, "hidden", np.nan, y))
            for c in pseudo_hid:
                R[:, CI[c]] = np.nan
            H = pd.DataFrame(rows, columns=["cam", "m", "kind", "now_m", "y"])
            H["day"] = v
            H["horizon"] = np.where(H.now_m.notna(), H.m - H.now_m, np.nan)
            rk = {c: hidden_ranking(list({d: days[d] for d in TRAIN_DAYS}.values()), c) for c in pseudo_hid}
            # hidden ranking must skip cams hidden on this day: drop them
            rk = {c: [(x, s) for x, s in r if x not in pseudo_hid] for c, r in rk.items()}
            H["ref"] = references(R, H, rk)
            H["shift"] = off
            out.append((v, off, R, H, srcs, rk))
    return out


def missing_week_sets(days, te, seed=0):
    """Pseudo missing gaps (5-20 min) inside test-day released windows."""
    rng = np.random.default_rng(seed)
    out = []
    for v in TEST_DAYS:
        T = days[v]
        wd = WEEKDAY[v]
        vis = [c for c in SCORED if c not in HIDDEN[wd]]
        for rep in range(10):
            R = T.copy()
            rows = []
            busy = np.zeros(NM, bool)   # minutes already inside another cam's gap
            for c in rng.permutation(vis):
                j = CI[c]
                col = T[:, j]
                ok = np.where(~np.isnan(col))[0]
                # candidate gap starts where 22 consecutive minutes observed
                starts = [m for m in ok if m + 21 < NM and (~np.isnan(col[m:m + 22])).all()]
                rng.shuffle(starts)
                used = []
                for st in starts[:80]:
                    L = int(rng.integers(5, 21))
                    a = st + 1
                    if any(abs(a - u) < 40 for u in used) or busy[a - 1:a + L + 1].any():
                        continue
                    used.append(a)
                    busy[a:a + L] = True
                    for m in range(a, a + L):
                        rows.append((c, m, "missing", np.nan, col[m]))
                    R[a:a + L, j] = np.nan
                    if len(used) >= 4:
                        break
            H = pd.DataFrame(rows, columns=["cam", "m", "kind", "now_m", "y"])
            H["day"] = v
            H["horizon"] = np.nan
            H["ref"] = references(R, H, {})
            H["shift"] = rep
            out.append((v, rep, R, H, {d: days[d] for d in TRAIN_DAYS}, {}))
    return out


def report(allH, col="pred", by=("day",)):
    rows = []
    for key, g in allH.groupby(list(by)):
        s = score(g, col)
        s.update(dict(zip(by, key if isinstance(key, tuple) else (key,))))
        rows.append(s)
    s = score(allH, col); s["day"] = "ALL"
    rows.append(s)
    return pd.DataFrame(rows)


def hidden_week_sets(days, te):
    """Test-week hidden check: hide, on each test day, the cams that are hidden on
    the other test day (Fri: D; Sat: B, G), at all released minutes."""
    out = []
    for v in TEST_DAYS:
        T = days[v]
        wd = WEEKDAY[v]
        ph = HIDDEN["Sat" if wd == "Fri" else "Fri"]
        R = T.copy()
        rows = []
        vis = [c for c in SCORED if c not in HIDDEN[wd] + ph]
        anyrel = (~np.isnan(T[:, [CI[c] for c in vis]])).any(1)
        for c in ph:
            for m in np.where(anyrel & ~np.isnan(T[:, CI[c]]))[0]:
                rows.append((c, m, "hidden", np.nan, T[m, CI[c]]))
            R[:, CI[c]] = np.nan
        H = pd.DataFrame(rows, columns=["cam", "m", "kind", "now_m", "y"])
        H["day"] = v; H["horizon"] = np.nan
        rk = {c: [(x, s) for x, s in hidden_ranking([days[d] for d in TRAIN_DAYS], c)
                  if x not in ph and x not in HIDDEN[wd]] for c in ph}
        H["ref"] = references(R, H, rk)
        H["shift"] = 0
        srcs = {d: days[d] for d in TRAIN_DAYS}
        if v == "2026-09-19":
            srcs["2026-09-18"] = days["2026-09-18"]
        out.append((v, 0, R, H, srcs, rk))
    return out
