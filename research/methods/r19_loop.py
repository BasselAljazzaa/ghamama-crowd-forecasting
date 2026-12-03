"""
Round 19 improvement loop, Friday side (reports/round_19_designs.md, sections 2-3).

Bench tables (truth known; Sep 4 = held-out day, removed before every decision):
  hidden          cache/r17_hidden__{J,T}.pkl            HJ-Fri (Sep 11), HT-BG19 (Sep 19)      base LV
  hidden-future   cache/r13_hf_parts.pkl  B[J, D, T]      J-Fri, FBR+-Fri (Sep 11), T-Sat (Sep 19) base AFR
  forecast        cache/r9_fh__{both_weeks_jit,testweek}.pkl (v2_raw, b)  J-Fri (Sep 11), T-Fri (Sep 18) base v2
  missing         cache/r14_ideas.pkl  TX / J / T          TX-Fri (Sep 19), J-Fri (Sep 11), T-Fri (Sep 18) base CDH
Views around the holes: methods/r19_views.py (cache/r19/views.pkl).

Usage: python methods/r19_loop.py <step> ...   -> reports/figures/round19_loop.txt (appended), cache/r19/loop_<step>.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import r8_stats as S  # noqa: E402
from methods import r9_models as M9  # noqa: E402
from methods import r19_views as VW  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round19_loop.txt")
R19 = os.path.join(ev.CACHE_DIR, "r19")
HOLD = "2026-09-04"
TEST_WEEK = ("2026-09-18", "2026-09-19")


def base_rec(s: pd.Series) -> pd.Series:
    return s.str.replace(r"@.*$", "", regex=True).str.replace(r"#.*$", "", regex=True)


# ------------------------------------------------------------------------------------------------ tables
def hidden_tabs(keep_hold=False):
    out = {}
    for b, lay, nm in (("J", "Fri", "HJ-Fri"), ("T", "Sat", "HT-BG19")):
        d = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r17_hidden__{b}.pkl"))
        d = d[d.unit.isin(["cam_B", "cam_G"]) & np.isfinite(d.y) & (d.layout == lay)].copy()
        if not keep_hold:
            d = d[d.day != HOLD]
        d["cycle"] = d.blk.astype(int)
        d["kind"] = "hidden"
        d["ev"] = base_rec(d.recording) + "|" + d.unit + "|" + d.blk.astype(int).astype(str)
        out[nm] = d.sort_values(["recording", "unit", "minute_of_day"]).reset_index(drop=True)
    return out


def hf_tabs(keep_hold=False):
    HP = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl"))["B"]
    out = {}
    for b, lay, nm in (("J", "Fri", "J-Fri"), ("D", "Fri", "FBR+-Fri"), ("T", "Sat", "T-Sat")):
        d = HP[b]
        d = d[d.unit.isin(["cam_B", "cam_G"]) & np.isfinite(d.y) & (d.layout == lay)].copy()
        if not keep_hold:
            d = d[d.day != HOLD]
        if not len(d):
            continue
        rank = d.groupby("recording").now_minute_of_day.rank(method="dense").astype(int).astype(str)
        d["ev"] = base_rec(d.recording) + "|" + rank
        out[nm] = d.reset_index(drop=True)
    return out


def fc_tabs(keep_hold=False):
    out = {}
    for f, b, nm in (("both_weeks_jit", "J", "J-Fri"), ("testweek", "T", "T-Fri")):
        d = M9.finish(pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r9_fh__{f}.pkl")))
        d = d[(d.kind == "forecast") & d.unit.isin(ev.SCORED_UNITS) & np.isfinite(d.y) & (d.layout == "Fri")].copy()
        if not keep_hold:
            d = d[d.day != HOLD]
        d["bench"] = b
        rank = d.groupby("recording").now_minute_of_day.rank(method="dense").astype(int).astype(str)
        d["ev"] = base_rec(d.recording) + "|" + rank
        out[nm] = d.reset_index(drop=True)
    return out


def miss_tabs(keep_hold=False):
    I = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r14_ideas.pkl"))
    out = {}
    for b, nm, lay in (("TX", "TX-Fri", "Fri"), ("J", "J-Fri", "Fri"), ("T", "T-Fri", "Fri")):
        d = I[b]
        d = d[d.unit.isin(ev.SCORED_UNITS) & np.isfinite(d.y) & (d.layout == lay)].copy()
        if not keep_hold:
            d = d[d.day != HOLD]
        d["bench"] = b
        d["cycle"] = pd.to_numeric(d.cycle, errors="coerce").fillna(-1).astype(int)
        d["ev"] = base_rec(d.recording) + "|" + d.unit + "|" + d.cluster.astype(str)
        out[nm] = d.reset_index(drop=True)
    return out


# ------------------------------------------------------------------------------------------------ judging
def own_day(q, a, b):
    out = {}
    for day, g in q.groupby("day"):
        if (np.abs(g[a] - g[b]) > 1e-6).any():
            out[day] = float((np.abs(g.y - g[a]) - np.abs(g.y - g[b])).sum() / np.abs(g.y - g.ref_score).sum())
    return out


def judge(tabs: dict, a: str, b: str, say, label: str, shape=False, source_ok=True):
    res = {"per": {}, "days": {}, "harm": []}
    parts = []
    for nm, q in tabs.items():
        q = q[np.isfinite(q[a]) & np.isfinite(q[b])].reset_index(drop=True)
        if not len(q):
            continue
        p = S.paired(q, a, b)
        nch = int((np.abs(q[a] - q[b]) > 1e-6).sum())
        od = own_day(q, a, b)
        res["per"][nm] = p
        if S.harm(p) and nch:
            res["harm"].append(nm)
        say(f"    {nm:9s} {S.fmt(p)}  changed {nch:5d}/{len(q):5d}  own-day "
            + ", ".join(f"{k[5:]} {v:+.4f}" for k, v in od.items()))
        for k, v in od.items():
            res["days"].setdefault(k, []).append(v)
        parts.append(q.assign(recording=nm + "|" + q.recording, _ev=nm + "|" + q.ev))
    pool = pd.concat(parts, ignore_index=True)
    pp = S.paired(pool, a, b)
    den = np.abs(pool.y - pool.ref_score).sum()
    pe = (pd.Series(np.abs(pool.y - pool[a]) - np.abs(pool.y - pool[b])).groupby(pool._ev.values).sum() / den)
    best = float(pe.min()) if len(pe) else 0.0
    wo = pp[1] - best
    # day vote: a day counts once; its value = the mean over the benches that hold it
    days = {k: float(np.mean(v)) for k, v in res["days"].items()}
    c1 = pp[1] <= -0.010 and pp[1] < -pp[2]
    c2 = len(days) >= 2 and all(v <= 0 for v in days.values()) and any(k in TEST_WEEK for k in days)
    c3 = wo <= 0
    c5 = not res["harm"]
    c6 = (not shape) or source_ok
    ok = c1 and c2 and c3 and c5 and c6
    est = float(np.mean(list(days.values()))) if days else 0.0
    say(f"    pool: {S.fmt(pp)}; best event {best:+.4f}, without it {wo:+.4f}; days "
        + ", ".join(f"{k[5:]} {v:+.4f}" for k, v in days.items()))
    say(f"    -> 1 gain {'ok' if c1 else 'NO'} | 2 every day {'ok' if c2 else 'NO'} | 3 not one event "
        f"{'ok' if c3 else 'NO'} | 5 no harm {'ok' if c5 else 'NO ' + str(res['harm'])} | 6 source "
        f"{'ok' if c6 else 'NO'}  => {label}: {'ACCEPTED' if ok else 'rejected'}; day-mean change {est:+.4f}"
        f"{' (x0.5 for shape: %+.4f)' % (0.5 * est) if shape else ''}")
    res.update(pool=pp, best=best, wo_best=wo, ok=ok, est=est * (0.5 if shape else 1.0), days=days)
    return res


# ------------------------------------------------------------------------------------------------ ideas
def smooth_blocks(q: pd.DataFrame, col: str, w: int) -> np.ndarray:
    """Centred w-minute moving average of col inside each (recording, unit, block) run of consecutive minutes,
    then rescaled so that the run's sum is unchanged."""
    p = q[col].values.astype(float)
    out = p.copy()
    key = (q.recording + "|" + q.unit + "|" + q.blk.astype(int).astype(str)).values
    m = q.minute_of_day.values.astype(int)
    h = w // 2
    for k in pd.unique(key):
        i = np.flatnonzero(key == k)
        i = i[np.argsort(m[i])]
        # split into runs of consecutive minutes
        runs = np.split(i, np.flatnonzero(np.diff(m[i]) != 1) + 1)
        for r in runs:
            if len(r) < 3:
                continue
            x = p[r]
            s = np.array([x[max(0, j - h): j + h + 1].mean() for j in range(len(x))])
            if s.sum() > 0:
                out[r] = s * x.sum() / s.sum()
    return out


def step_h5(say):
    T = hidden_tabs()
    say("\n## H5: hidden B/G minute shape smoothed inside each block (centred moving average, block sums kept); base LV")
    res = {}
    for w in (5, 3, 9):
        for q in T.values():
            q[f"H5_{w}"] = smooth_blocks(q, "LV", w)
        say(f"\n### H5 window {w}{' (primary)' if w == 5 else ' (sensitivity, not selectable)'}")
        res[w] = judge(T, f"H5_{w}", "LV", say, f"H5 w{w}", shape=True)
    for nm, q in T.items():
        for u, qu in q.groupby("unit"):
            say(f"      {nm} {u}: LV {S.ratio(qu, 'LV'):.4f}  H5_5 {S.ratio(qu, 'H5_5'):.4f}")
    return res


def step_hf(say):
    T = hf_tabs()
    say("\n## HF1 (h1-5: 0.5 AFR + 0.5 reference recipe at now) and HF3 (AFR x block-anchor level at now); base AFR")
    for q in T.values():
        okb = np.isfinite(q.b) & (q.horizon <= 5)
        q["HF1"] = np.where(okb, 0.5 * q.AFR + 0.5 * q.b, q.AFR)
        key = q.recording + "|" + q.unit + "|" + q.now_minute_of_day.astype(int).astype(str)
        a3 = q.AFR.where(q.horizon <= 3).groupby(key).transform("mean")
        ok = np.isfinite(q.lvb_L) & (a3 > 0)
        q["HF3"] = np.where(ok, q.AFR * np.exp(0.5 * (q.lvb_L - np.log(a3.clip(1e-6)))), q.AFR)
        say(f"      {q.day.iloc[0]}..: b == reference recipe at now: max |b - reference| "
            f"{np.nanmax(np.abs(q.b - q.reference)):.4f}; HF3 coverage {ok.mean():.2f}")
    res = {}
    say("\n### HF1")
    res["HF1"] = judge(T, "HF1", "AFR", say, "HF1")
    say("\n### HF3")
    res["HF3"] = judge(T, "HF3", "AFR", say, "HF3")
    return res


def step_f2(say):
    T = fc_tabs()
    V = VW.load()
    say("\n## F2: v2 with its 0.2 last-value part taken from the mean of the last 3 released minutes up to now; base v2")
    for nm, q in T.items():
        m3 = []
        for x in q.itertuples(index=False):
            day, wd, vals = V[x.bench][x.recording]
            col = vals[:, ev.UI[x.unit]]
            now = int(x.now_minute_of_day)
            w = col[max(0, now - 2): now + 1]
            m3.append(np.nanmean(w) if np.isfinite(w).any() else np.nan)
        q["m3"] = m3
        q["F2"] = np.where(np.isfinite(q.m3) & np.isfinite(q.v2_raw), np.clip(0.8 * q.v2_raw + 0.2 * q.m3, 0, None), q.v2)
        say(f"      {nm}: rows {len(q)}, mean |m3 - b| / b {np.nanmean(np.abs(q.m3 - q.b) / q.b.clip(1)):.3f}")
    return {"F2": judge(T, "F2", "v2", say, "F2")}


def gap_runs(q: pd.DataFrame):
    """(recording, unit) -> list of (first, last) minutes of consecutive missing-hole runs."""
    out = {}
    for (r, u), g in q.groupby(["recording", "unit"]):
        m = np.sort(g.minute_of_day.values.astype(int))
        runs = np.split(m, np.flatnonzero(np.diff(m) != 1) + 1)
        out[(r, u)] = [(int(x[0]), int(x[-1])) for x in runs]
    return out


def edge_line(col, a, e, k):
    """Line through the means of up to k released minutes before a and after e (stopping at the first blank),
    each placed at its mean minute; None if a side has no released minute."""
    L = [t for t in range(a - 1, a - 1 - k, -1) if t >= 0 and np.isfinite(col[t])]
    L2 = []
    for t in range(a - 1, a - 1 - k, -1):
        if t < 0 or not np.isfinite(col[t]):
            break
        L2.append(t)
    R2 = []
    for t in range(e + 1, e + 1 + k):
        if t >= len(col) or not np.isfinite(col[t]):
            break
        R2.append(t)
    if not L2 or not R2:
        return None
    del L
    tl, vl = np.mean(L2), np.mean(col[L2])
    tr, vr = np.mean(R2), np.mean(col[R2])
    return tl, vl, tr, vr


def step_m1(say):
    T = miss_tabs()
    V = VW.load()
    say("\n## M1: missing, CDH + (L_k - L_1): the line between the means of k released edge minutes minus the "
        "single-minute line; base CDH")
    res = {}
    for k in (3, 5):
        for nm, q in T.items():
            runs = gap_runs(q)
            shift = np.zeros(len(q))
            for i, x in enumerate(q.itertuples(index=False)):
                vb = "TX" if x.bench == "TX" else x.bench
                day, wd, vals = V[vb][x.recording]
                col = vals[:, ev.UI[x.unit]]
                t = int(x.minute_of_day)
                a, e = next((a, e) for a, e in runs[(x.recording, x.unit)] if a <= t <= e)
                l1 = edge_line(col, a, e, 1)
                lk = edge_line(col, a, e, k)
                if l1 is None or lk is None:
                    continue
                f1 = l1[1] + (l1[3] - l1[1]) * (t - l1[0]) / (l1[2] - l1[0])
                fk = lk[1] + (lk[3] - lk[1]) * (t - lk[0]) / (lk[2] - lk[0])
                shift[i] = fk - f1
            q[f"M1_{k}"] = np.clip(q.CDH + shift, 0, None)
            if k == 3:
                chk = np.nanmax(np.abs(q.reference - q.ref_score))
                say(f"      {nm}: rows {len(q)}; mean |shift| {np.mean(np.abs(shift)):.3f}; |reference - ref_score| max {chk:.4f}")
        say(f"\n### M1 k={k}{' (primary)' if k == 3 else ' (sensitivity, not selectable)'}")
        res[k] = judge(T, f"M1_{k}", "CDH", say, f"M1 k{k}")
    return res


def hf_cols(q: pd.DataFrame):
    """HF1r (h1-5: 0.5 x + 0.5 the released-only reference recipe at now, column `reference`) and HF3, on any base."""
    key = q.recording + "|" + q.unit + "|" + q.now_minute_of_day.astype(int).astype(str)

    def hf3(col):
        a3 = q[col].where(q.horizon <= 3).groupby(key).transform("mean")
        ok = np.isfinite(q.lvb_L) & (a3 > 0)
        return np.where(ok, q[col] * np.exp(0.5 * (q.lvb_L - np.log(a3.clip(1e-6)))), q[col])

    def hf1(col):
        ok = np.isfinite(q.reference) & (q.horizon <= 5)
        return np.where(ok, 0.5 * q[col] + 0.5 * q.reference, q[col])

    q["HF1r"] = hf1("AFR")
    q["HF3"] = hf3("AFR")
    q["HF3+HF1r"] = hf1("HF3")


def step_hf2(say):
    T = hf_tabs()
    say("\n## HF1 as registered (reference = the released-only recipe at now, column `reference`; the first run used v2's "
        "internal baseline b, which differs by up to 3.5) and the cumulative HF3 + HF1r")
    for q in T.values():
        hf_cols(q)
    res = {"HF1r": None, "cum": None}
    say("\n### HF1r vs AFR")
    res["HF1r"] = judge(T, "HF1r", "AFR", say, "HF1r")
    say("\n### HF1r on top of HF3 (cumulative step) vs HF3")
    res["cum"] = judge(T, "HF3+HF1r", "HF3", say, "HF1r after HF3")
    for nm, q in T.items():
        for u, qu in q.groupby("unit"):
            say(f"      {nm} {u}: AFR {S.ratio(qu, 'AFR'):.3f}  HF3 {S.ratio(qu, 'HF3'):.3f}  HF3+HF1r {S.ratio(qu, 'HF3+HF1r'):.3f}"
                f"  level AFR/truth {qu.AFR.sum() / qu.y.sum():.3f} HF3/truth {qu.HF3.sum() / qu.y.sum():.3f}")
    return res


def in_wd(day, minute, lo=-90, hi=90):
    dh = np.array([ev.prayer_times(d)["dhuhr"] for d in day])
    return (minute >= dh + lo) & (minute < dh + hi)


def two_window_rescale(q: pd.DataFrame, col: str, base: str) -> np.ndarray:
    """col rescaled per (recording, unit) so that its sums inside and outside W-D equal base's."""
    out = q[col].values.astype(float).copy()
    w = in_wd(q.day.values, q.minute_of_day.values)
    key = (q.recording + "|" + q.unit).values
    for k in pd.unique(key):
        for side in (True, False):
            i = np.flatnonzero((key == k) & (w == side))
            s = out[i].sum()
            if len(i) and s > 0:
                out[i] = out[i] * q[base].values[i].sum() / s
    return out


def step_h8(say):
    T = hidden_tabs()
    say("\n## H8: Friday B/G block level from same-weekday anchor ratios (LV-WD), sums inside / outside W-D kept = LV's")
    for q in T.values():
        q["H8"] = two_window_rescale(q, "LVWD", "LV")
    res = {"H8": judge(T, "H8", "LV", say, "H8")}
    say("    diagnostic, raw LV-WD (day sum = H6's):")
    res["raw"] = judge(T, "LVWD", "LV", lambda *a: say("   ", *a), "LV-WD raw")
    for nm, q in T.items():
        for u, qu in q.groupby("unit"):
            say(f"      {nm} {u}: LV {S.ratio(qu, 'LV'):.4f}  H8 {S.ratio(qu, 'H8'):.4f}  LVWD {S.ratio(qu, 'LVWD'):.4f}")
    return res


def step_h5b(say, base="LV"):
    T = hidden_tabs()
    say(f"\n## H5b: 9-minute smoothing (post-hoc, amendment 1) on base {base}")
    for q in T.values():
        if base == "H8":
            q["H8"] = two_window_rescale(q, "LVWD", "LV")
        q["H5b"] = smooth_blocks(q, base, 9)
    return {"H5b": judge(T, "H5b", base, say, f"H5b on {base}", shape=True)}


def step_m2(say):
    T = miss_tabs()
    V = VW.load()
    say("\n## M2: missing, the fill's deviation from the straight line smoothed (centred 5-minute mean) inside each gap")
    for nm, q in T.items():
        runs = gap_runs(q)
        q["line"] = q.reference.values
        out = q.CDH.values.astype(float).copy()
        key = (q.recording + "|" + q.unit).values
        m = q.minute_of_day.values.astype(int)
        for (r, u), rr in runs.items():
            for a, e in rr:
                i = np.flatnonzero((key == r + "|" + u) & (m >= a) & (m <= e))
                i = i[np.argsort(m[i])]
                if len(i) < 3:
                    continue
                dev = q.CDH.values[i] - q.line.values[i]
                s = np.array([dev[max(0, j - 2): j + 3].mean() for j in range(len(dev))])
                out[i] = np.clip(q.line.values[i] + s, 0, None)
        q["M2"] = out
    return {"M2": judge(T, "M2", "CDH", say, "M2", shape=True)}


def step_f1(say):
    """designs F1: per camera group, cycles with now in Dhuhr -90..+90 x the median (over the window's cycles on the OTHER
    Fridays) of sum(truth) / sum(v2). Sources: J-Fri cycles of Sep 4 and Sep 11 (training Fridays)."""
    T = fc_tabs()
    A = fc_tabs(keep_hold=True)["J-Fri"]

    def prep(q):
        q = q.copy()
        q["grp"] = np.where(q.unit.isin(["cam_A", "cam_E", "cam_F"]), "AEF", "rest")
        dh = np.array([ev.prayer_times(d)["dhuhr"] for d in q.day])
        q["inwin"] = (q.now_minute_of_day.values >= dh - 90) & (q.now_minute_of_day.values <= dh + 90)
        q["cyc"] = base_rec(q.recording) + "|" + q.ev
        return q

    A = prep(A)
    say("\n## F1: forecast level factor per camera group in the Jumu'ah window, from the other training Fridays")
    for nm, q in T.items():
        q2 = prep(q)
        fac = {}
        for grp in ("AEF", "rest"):
            src = A[(A.day != q2.day.iloc[0]) & A.inwin & (A.grp == grp)]
            r = src.groupby("cyc").apply(lambda g: g.y.sum() / g.v2.sum())
            fac[grp] = float(np.median(r)) if len(r) else 1.0
        f = np.where(q2.inwin, q2.grp.map(fac).values, 1.0)
        q["F1"] = q.v2.values * f
        say(f"      {nm} ({q2.day.iloc[0]}): factors " + ", ".join(f"{k} {v:.3f}" for k, v in fac.items())
            + f"; rows in window {int(q2.inwin.sum())}")
    return {"F1": judge(T, "F1", "v2", say, "F1")}


def step_hf6(say):
    T = hf_tabs()
    say("\n## HF6 (amendment 2, post-hoc): 0.8 HF3 + 0.2 reference recipe at now, all horizons; base HF3")
    for q in T.values():
        hf_cols(q)
        q["HF6"] = np.where(np.isfinite(q.reference), 0.8 * q.HF3 + 0.2 * q.reference, q.HF3)
    res = {"HF6": judge(T, "HF6", "HF3", say, "HF6 on HF3")}
    for nm, q in T.items():
        for u, qu in q.groupby("unit"):
            say(f"      {nm} {u}: HF3 {S.ratio(qu, 'HF3'):.3f}  HF6 {S.ratio(qu, 'HF6'):.3f}")
    return res


SRC_OF = None


def ref_mean5(q: pd.DataFrame, bench_of: dict) -> np.ndarray:
    """scale x mean of the hidden-reference source camera's released minutes now-4..now (released-only recipe's
    source and scale; NaN where none)."""
    global SRC_OF
    if SRC_OF is None:
        full, _, _ = ev.load_data()
        SRC_OF = ev.organizer_sources(full)
    V = VW.load()
    out = np.full(len(q), np.nan)
    for i, x in enumerate(q.itertuples(index=False)):
        vb = bench_of[x.benchname]
        if x.recording not in V[vb]:
            continue
        vals = V[vb][x.recording][2]
        src, k = SRC_OF[x.unit]
        now = int(x.now_minute_of_day)
        w = vals[now - 4: now + 1, ev.UI[src]]
        if np.isfinite(w).any():
            out[i] = k * np.nanmean(w)
    return out


def step_hf7(say):
    T = hf_tabs()
    say("\n## HF7: HF6 with the 20% reference part = scale x 5-minute mean of the source at now-4..now; base HF6")
    bench_of = {"J-Fri": "J", "T-Sat": "T"}
    for nm, q in T.items():
        hf_cols(q)
        q["HF6"] = np.where(np.isfinite(q.reference), 0.8 * q.HF3 + 0.2 * q.reference, q.HF3)
        q["benchname"] = nm
        r5 = ref_mean5(q, bench_of)
        q["HF7"] = np.where(np.isfinite(r5), 0.8 * q.HF3 + 0.2 * r5, q.HF6)
        say(f"      {nm}: coverage {np.isfinite(r5).mean():.2f}; check at-now recipe vs reference column: n/a")
    return {"HF7": judge(T, "HF7", "HF6", say, "HF7 on HF6")}


GROUPS = {"cam_A": ("cam_E", "cam_F"), "cam_E": ("cam_A", "cam_F"), "cam_F": ("cam_A", "cam_E"),
          "cam_B": ("cam_D", "cam_G"), "cam_D": ("cam_B", "cam_G"), "cam_G": ("cam_B", "cam_D"),
          "cam_C": ("cam_H",), "cam_H": ("cam_C",)}


def fx_col(q: pd.DataFrame, V: dict, units=None) -> np.ndarray:
    """FX on the rows of `units` (all if None); v2 elsewhere."""
    q = q.copy()
    q["key"] = q.recording + "|" + q.now_minute_of_day.astype(int).astype(str) + "|" + q.horizon.astype(int).astype(str)
    piv = q.pivot_table(index="key", columns="unit", values="v2")
    fx = q.v2.values.astype(float).copy()
    mcache = {}
    for i, x in enumerate(q.itertuples(index=False)):
        if units is not None and x.unit not in units:
            continue
        vals = V[x.bench][x.recording][2]
        now = int(x.now_minute_of_day)

        def m5(c):
            kk = (x.recording, now, c)
            if kk not in mcache:
                w = vals[now - 4: now + 1, ev.UI[c]]
                mcache[kk] = np.nanmean(w) if np.isfinite(w).any() else np.nan
            return mcache[kk]

        mx = m5(x.unit)
        logs = []
        for y in GROUPS[x.unit]:
            if y not in piv.columns:
                continue
            vy = piv.at[x.key, y] if x.key in piv.index else np.nan
            my = m5(y)
            if np.isfinite(vy) and np.isfinite(my) and my > 0 and np.isfinite(mx) and mx > 0 and vy > 0:
                logs.append(np.log(vy * mx / my))
        if logs and x.v2 > 0:
            fx[i] = np.exp(0.5 * np.log(max(x.v2, 0.5)) + 0.5 * np.mean(logs))
    return fx


def step_fxaef(say):
    T = fc_tabs()
    V = VW.load()
    say("\n## FX-AEF (amendment 4, post-hoc): FX on A/E/F only; base FX")
    for nm, q in T.items():
        q["FX"] = fx_col(q, V)
        q["FXAEF"] = fx_col(q, V, ("cam_A", "cam_E", "cam_F"))
    return {"FXAEF": judge(T, "FXAEF", "FX", say, "FX-AEF vs FX")}


def step_h10(say):
    T = hidden_tabs()
    say("\n## H10 (amendment 4): block level = geo-mean of LV and H8, then H5b smoothing; base H5b on LV")
    for q in T.values():
        q["H8"] = two_window_rescale(q, "LVWD", "LV")
        q["G10"] = np.exp(0.5 * np.log(q.LV.clip(0.1)) + 0.5 * np.log(q.H8.clip(0.1)))
        q["H5b"] = smooth_blocks(q, "LV", 9)
        q["H10"] = smooth_blocks(q, "G10", 9)
    res = {"H10": judge(T, "H10", "H5b", say, "H10 on H5b")}
    for nm, q in T.items():
        for u, qu in q.groupby("unit"):
            say(f"      {nm} {u}: H5b {S.ratio(qu, 'H5b'):.4f}  H10 {S.ratio(qu, 'H10'):.4f}")
    return res


def step_fx(say):
    T = fc_tabs()
    V = VW.load()
    say("\n## FX: forecast = geo-mean of v2 and the group partners' v2 forecasts x the current ratio (5 min up to now)")
    for nm, q in T.items():
        q["key"] = q.recording + "|" + q.now_minute_of_day.astype(int).astype(str) + "|" + q.horizon.astype(int).astype(str)
        piv = q.pivot_table(index="key", columns="unit", values="v2")
        fx = q.v2.values.astype(float).copy()
        mcache = {}
        for i, x in enumerate(q.itertuples(index=False)):
            vals = V[x.bench][x.recording][2]
            now = int(x.now_minute_of_day)

            def m5(c):
                kk = (x.recording, now, c)
                if kk not in mcache:
                    w = vals[now - 4: now + 1, ev.UI[c]]
                    mcache[kk] = np.nanmean(w) if np.isfinite(w).any() else np.nan
                return mcache[kk]

            mx = m5(x.unit)
            logs = []
            for y in GROUPS[x.unit]:
                if y not in piv.columns:
                    continue
                vy = piv.at[x.key, y] if x.key in piv.index else np.nan
                my = m5(y)
                if np.isfinite(vy) and np.isfinite(my) and my > 0 and np.isfinite(mx) and mx > 0 and vy > 0:
                    logs.append(np.log(vy * mx / my))
            if logs and x.v2 > 0:
                fx[i] = np.exp(0.5 * np.log(max(x.v2, 0.5)) + 0.5 * np.mean(logs))
        q["FX"] = fx
        say(f"      {nm}: rows changed {(np.abs(q.FX - q.v2) > 1e-9).mean():.2f}")
    res = {"FX": judge(T, "FX", "v2", say, "FX")}
    for nm, q in T.items():
        g = q.unit.isin(["cam_A", "cam_E", "cam_F"])
        say(f"      {nm}: AEF v2 {S.ratio(q[g], 'v2'):.4f} FX {S.ratio(q[g], 'FX'):.4f}; rest v2 {S.ratio(q[~g], 'v2'):.4f} "
            f"FX {S.ratio(q[~g], 'FX'):.4f}")
    return res


def held(q, a, b):
    q = q[np.isfinite(q[a]) & np.isfinite(q[b])].reset_index(drop=True)
    return S.paired(q, a, b)


def step_heldout(say):
    """The one-time check of the cumulative version (and of each post-hoc piece) on the held-out day, Sep 4."""
    say("\n## HELD-OUT DAY Sep 4 (looked at once, after every verdict above)")
    out = {}
    T = hidden_tabs(keep_hold=True)
    q = T["HJ-Fri"]
    q = q[q.day == HOLD].reset_index(drop=True)
    q["H8"] = two_window_rescale(q, "LVWD", "LV")
    q["G10"] = np.exp(0.5 * np.log(q.LV.clip(0.1)) + 0.5 * np.log(q.H8.clip(0.1)))
    q["H5b"] = smooth_blocks(q, "LV", 9)
    q["H10"] = smooth_blocks(q, "G10", 9)
    for a, b in (("H10", "LV"), ("H5b", "LV"), ("H10", "H5b")):
        p = held(q, a, b)
        out[("hidden", a, b)] = p
        say(f"  hidden HJ-Fri Sep 4 ({len(q)} rows): {a} vs {b}: {S.fmt(p)}")
    for u, qu in q.groupby("unit"):
        say(f"      {u}: LV {S.ratio(qu, 'LV'):.4f} H5b {S.ratio(qu, 'H5b'):.4f} H10 {S.ratio(qu, 'H10'):.4f}")
    H = hf_tabs(keep_hold=True)
    HP = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl"))["B"]
    d = HP["D"]
    d = d[d.unit.isin(["cam_B", "cam_G"]) & np.isfinite(d.y) & (d.layout == "Fri")].copy()
    rank = d.groupby("recording").now_minute_of_day.rank(method="dense").astype(int).astype(str)
    d["ev"] = base_rec(d.recording) + "|" + rank
    H["FBR+-Fri"] = d.reset_index(drop=True)
    for nm in ("J-Fri", "FBR+-Fri"):
        q = H[nm]
        q = q[q.day == HOLD].reset_index(drop=True)
        hf_cols(q)
        q["HF6"] = np.where(np.isfinite(q.reference), 0.8 * q.HF3 + 0.2 * q.reference, q.HF3)
        for a, b in (("HF6", "AFR"), ("HF3", "AFR"), ("HF6", "HF3")):
            p = held(q, a, b)
            out[("hf", nm, a, b)] = p
            say(f"  hidden-future {nm} Sep 4 ({len(q)} rows): {a} vs {b}: {S.fmt(p)}")
    F = fc_tabs(keep_hold=True)
    q = F["J-Fri"]
    q = q[q.day == HOLD].reset_index(drop=True)
    q["FX"] = fx_col(q, VW.load())
    p = held(q, "FX", "v2")
    out[("forecast", "FX", "v2")] = p
    say(f"  forecast J-Fri Sep 4 ({len(q)} rows): FX vs v2: {S.fmt(p)}")
    return out


def step_hfalt(say):
    """Information only, AFTER the held-out look: hidden-future variants without HF3 on every bench and day."""
    H = hf_tabs(keep_hold=True)
    HP = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl"))["B"]
    d = HP["D"]
    d = d[d.unit.isin(["cam_B", "cam_G"]) & np.isfinite(d.y) & (d.layout == "Fri")].copy()
    rank = d.groupby("recording").now_minute_of_day.rank(method="dense").astype(int).astype(str)
    d["ev"] = base_rec(d.recording) + "|" + rank
    H["FBR+-Fri"] = d.reset_index(drop=True)
    say("\n## (after the held-out look; information only) hidden-future variants vs AFR, per bench and day")
    for nm, q in H.items():
        hf_cols(q)
        q["HF6"] = np.where(np.isfinite(q.reference), 0.8 * q.HF3 + 0.2 * q.reference, q.HF3)
        q["R20"] = np.where(np.isfinite(q.reference), 0.8 * q.AFR + 0.2 * q.reference, q.AFR)
        for day, g in q.groupby("day"):
            g = g.reset_index(drop=True)
            say(f"  {nm} {day}: AFR {S.ratio(g, 'AFR'):.3f} | HF1r {S.ratio(g, 'HF1r') - S.ratio(g, 'AFR'):+.3f} | "
                f"0.8 AFR + 0.2 ref {S.ratio(g, 'R20') - S.ratio(g, 'AFR'):+.3f} | HF3 {S.ratio(g, 'HF3') - S.ratio(g, 'AFR'):+.3f}"
                f" | HF6 {S.ratio(g, 'HF6') - S.ratio(g, 'AFR'):+.3f}")
    return {}


STEPS = {"hfalt": step_hfalt, "heldout": step_heldout, "fxaef": step_fxaef, "h10": step_h10, "hf7": step_hf7, "fx": step_fx, "hf6": step_hf6, "f1": step_f1, "h5": step_h5, "hf": step_hf, "f2": step_f2, "m1": step_m1, "hf2": step_hf2, "h8": step_h8,
         "h5b": step_h5b, "h5b8": lambda say: step_h5b(say, "H8"), "m2": step_m2}


def main(steps):
    os.makedirs(R19, exist_ok=True)
    lines = []
    say = C.say_to(lines)
    for s in steps:
        r = STEPS[s](say)
        pd.to_pickle(r, os.path.join(R19, f"loop_{s}.pkl"))
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
