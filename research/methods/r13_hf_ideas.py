"""
Round 13, step 3: hidden-future candidates LVB, SSD, LLR, HB and the SSD timing oracles
(reports/round_13_designs.md, section 3; written before scoring).

Every candidate reads the target view TRUNCATED at `now` (asserted) and allowed sources: training days and
earlier days (r10_level.hf_sources_ok: never the same day, never a later day of the same week).
  LVB   level at `now` from block ratios (anchor ratios over the released block ending at `now`, anchor levels
        over the 5 minutes up to `now`), HF = v2 x exp(0.5 (L - log v2_h13))
  SSD   surge template of the hidden camera, onset = expected end + camera prior + today's leader deviation
  LLR   leader replay for h <= 5 in the exit window (kappa fitted on full days)
  HB    h1-5: 0.5 model + 0.5 baseline (computed at scoring time from v2_raw and b)
Output: cache/r13_hf_ideas__{J,T,D,R}[__scrambled].pkl
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r10_level as LV  # noqa: E402
from methods import r12_models as M  # noqa: E402
from methods import r12_surge as SU  # noqa: E402

LEADERS = ("cam_A", "cam_E", "cam_F")
LAM = 0.5
DESIGN = {"J": "both_weeks_jit", "T": "testweek", "D": "dense", "R": "real"}


def l3_of(x):
    with np.errstate(all="ignore"):
        l3 = np.log(SU._trail(x, 3))
    l3[~np.isfinite(x)] = np.nan
    return l3


# ------------------------------------------------------------------------------------------------- LVB
def block_minutes(V, now):
    rel = np.isfinite(V[:now + 1]).any(1)
    t = now
    while t - 1 >= 0 and rel[t - 1]:
        t -= 1
    return np.arange(t, now + 1)


def lvb_level(tview, u, now, sources, min_n=8):
    assert tview.now == now
    V = tview.values
    Mb = block_minutes(V, now)
    M5 = np.arange(now - 4, now + 1)
    hidden = [c for c in ev.SCORED_UNITS if not np.isfinite(V[:, ev.UI[c]]).any()]
    rows = []
    for Y in [c for c in ev.SCORED_UNITS if c not in hidden]:
        y = V[M5, ev.UI[Y]]
        ok = np.isfinite(y)
        if ok.sum() < 3 or y[ok].mean() <= 0:
            continue
        r = LV.source_ratios(Mb, tview.day, tview.weekday, u, Y, sources, min(min_n, len(Mb)))
        if r:
            rows.append((0, Y, float(np.log(y[ok].mean())), r))
    if not rows:
        return np.nan, 0
    L, _, nA = LV.combine(rows, 1)
    return float(L[0]), int(nA[0])


# ------------------------------------------------------------------------------------------------- SSD
def onset_estimate(l3, now, Ee, T, Tt, pr):
    ts = np.arange(now - 10, now + 1)
    ts = ts[(ts >= 0) & np.isfinite(l3[np.clip(ts, 0, None)])]
    best = None
    for o in range(int(round(Ee)) - 15, int(round(Ee)) + 31):
        cost = np.mean(((l3[ts] - l3[now]) - (SU.tval(Tt, ts - o) - SU.tval(Tt, now - o))) ** 2) if len(ts) >= 3 else 0.0
        cost += 0.01 * ((o - (Ee + pr)) / SU.SIGMA) ** 2
        if best is None or cost < best[0]:
            best = (cost, o)
    return best[1]


def ssd_paths(tview, u, now, tm, h13, truth=None, L_true=None, key=None):
    """(SSD path h=1..15, oracle paths, info) or None outside the exit window / without a template."""
    V = tview.values
    E = SU.expected_ends(tview.day, tview.weekday)
    p = min(E, key=lambda q: abs(E[q] - now))
    Ee = E[p]
    if not (Ee - 30 <= now <= Ee + 40):
        return None
    c = SU.pclass(p, tview.weekday)
    got = tm.get(c, ev.UI[u], tview.weekday)
    if got is None or not np.isfinite(h13) or h13 <= 0:
        return None
    T, Tt, pr_u = got
    devs = []
    for Ld in LEADERS:
        g = tm.get(c, ev.UI[Ld], tview.weekday)
        x = V[:now + 1, ev.UI[Ld]]
        if g is None or not np.isfinite(x[max(now - 2, 0):]).any():
            continue
        l3 = l3_of(x)
        if not np.isfinite(l3[now]):
            continue
        devs.append(onset_estimate(l3, now, Ee, g[0], g[1], g[2]) - (Ee + g[2]))
    dlt = float(np.mean(devs)) if devs else 0.0
    o = int(round(Ee + pr_u + dlt))
    h = np.arange(1, 16)
    anchor = np.mean(SU.tval(T, now + np.arange(1, 4) - o))
    path = h13 * np.exp(SU.tval(T, now + h - o) - anchor)
    out = {"SSD": path, "ssd_dlt": dlt, "ssd_o": o - Ee}
    if truth is not None:
        sv = [s for s in M.surges(truth, tview.day, tview.weekday, ev.UI[u], key) if abs(s[0] - Ee) < 1]
        if sv:
            on = sv[0][1]
            a2 = np.mean(SU.tval(T, now + np.arange(1, 4) - on))
            out["SSD-Ot"] = h13 * np.exp(SU.tval(T, now + h - on) - a2)
            if L_true is not None and np.isfinite(L_true) and L_true > 0:
                out["SSD-Otl"] = L_true * np.exp(SU.tval(T, now + h - on) - SU.tval(T, now - on))
            out["ssd_otrue"] = on - Ee
    return out


# ------------------------------------------------------------------------------------------------- LLR
def fit_kappa(full: dict) -> dict:
    """u -> kappa: least squares of the follower's 5-minute log change on the leaders' change 5 minutes earlier,
    over the full days' exit windows [E, E + 40]."""
    num, den = {}, {}
    for rec in full.values():
        V = rec.values
        lead = np.nanmean(np.stack([l3_of(V[:, ev.UI[c]]) for c in LEADERS]), 0)
        E = SU.expected_ends(rec.day, rec.weekday)
        for u in ("cam_B", "cam_D", "cam_G"):
            lu = l3_of(V[:, ev.UI[u]])
            for Ee in E.values():
                for t in range(int(Ee), int(Ee) + 41):
                    if t - 5 < 0 or t + 5 > 1439:
                        continue
                    x, y = lead[t] - lead[t - 5], lu[t + 5] - lu[t]
                    if np.isfinite(x) and np.isfinite(y):
                        num[u] = num.get(u, 0.0) + x * y
                        den[u] = den.get(u, 0.0) + x * x
    return {u: num[u] / den[u] for u in num if den[u] > 0}


def llr_path(tview, u, now, kappa, h13):
    V = tview.values
    E = SU.expected_ends(tview.day, tview.weekday)
    Ee = min(E.values(), key=lambda e: abs(e - now))
    if not (Ee - 30 <= now <= Ee + 40) or u not in kappa or not np.isfinite(h13):
        return None
    with np.errstate(all="ignore"):
        lead = np.nanmean(np.stack([l3_of(V[:now + 1, ev.UI[c]]) for c in LEADERS]), 0)
    if now - 5 < 0 or not np.isfinite(lead[now - 5]):
        return None
    d = np.array([lead[now - 5 + h] - lead[now - 5] for h in range(1, 6)])
    if not np.isfinite(d).all():
        return None
    return h13 * np.exp(kappa[u] * (d - d[:3].mean()))


# ------------------------------------------------------------------------------------------------- runner
def targets_of(b):
    if b == "R":
        f = ev.real_fold()
        full, rel, _ = ev.load_data()
        return [(f, t, list(full.values()) + list(rel.values())) for t in f.targets]
    fs = M.folds_of(DESIGN[b]) if b != "T" else [x for x in ev.build_testweek_folds() if "#F" in x.name]
    out = []
    for f in fs:
        for t in f.targets:
            out.append((f, t, LV.hf_bench_sources(f, t, DESIGN[b])))
    return out


def run_one(args):
    b, i, mode, v2map = args
    f, t, srcs = targets_of(b)[i]
    hf = t.holes[(t.holes.kind == "hidden-future") & t.holes.unit.isin(ev.SCORED_UNITS)]
    if not len(hf):
        return None
    M._SURGE.clear()
    tm = SU.Templates(f.train.full)
    kappa = fit_kappa(f.train.full)
    src = [S for S in srcs if LV.hf_sources_ok(S, t.view)]
    truth = t.truth.values if (t.truth is not None and mode == "truncated") else None
    rng = np.random.default_rng(0)
    rows = []
    hf = hf.assign(v2=hf.id.map(v2map))
    for now, g in hf.groupby("now_minute_of_day"):
        now = int(now)
        if mode == "scrambled":
            vv = t.view.values.copy()
            tail = vv[now + 1:]
            tail *= rng.uniform(0.2, 5, tail.shape)
            tail[rng.random(tail.shape) < 0.1] = np.nan
            vv[now + 1:] = tail
            tv = ev.Recording(t.view.name, t.view.day, t.view.weekday, vv).truncated(now)
        else:
            tv = t.view.truncated(now)
        for u, gu in g.groupby("unit"):
            hz = gu.horizon.astype(int).values
            v2 = gu.v2.values.astype(float)
            h13 = float(np.mean(v2[hz <= 3])) if (hz <= 3).any() else float(np.mean(v2))
            L, nA = lvb_level(tv, u, now, src)
            r = pd.DataFrame(index=gu.index)
            r["lvb_L"], r["lvb_n"], r["h13"] = L, nA, h13
            Lt = None
            if truth is not None:
                with np.errstate(all="ignore"):
                    Lt = float(np.nanmean(truth[now - 4:now + 1, ev.UI[u]]))
            s = ssd_paths(tv, u, now, tm, h13, truth=truth, L_true=Lt, key=("bench", t.view.name))
            for c in ("SSD", "SSD-Ot", "SSD-Otl"):
                r[c + "_x"] = s[c][hz - 1] if (s is not None and c in s) else np.nan
            r["ssd_dlt"] = s["ssd_dlt"] if s else np.nan
            r["ssd_otrue"] = s.get("ssd_otrue", np.nan) if s else np.nan
            ll = llr_path(tv, u, now, kappa, h13)
            r["LLR_x"] = np.where(hz <= 5, ll[np.clip(hz, 1, 5) - 1], np.nan) if ll is not None else np.nan
            rows.append(r)
    out = pd.concat(rows)
    out["id"] = hf.id.reindex(out.index).values
    out.attrs["kappa"] = kappa
    return out


def v2_map(b):
    if b == "R":
        v = pd.read_csv(os.path.join(ev.ROOT, "submissions", "submission_v2.csv")).set_index("id").people
        return v.to_dict()
    T = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_tables.pkl"))[b]
    return T.set_index("id").v2.to_dict()


def run(b, mode="truncated", workers=10):
    n = len(targets_of(b))
    vm = v2_map(b)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
        res = [r for r in ex.map(run_one, [(b, i, mode, vm) for i in range(n)]) if r is not None]
    df = pd.concat(res, ignore_index=True)
    df.attrs["kappa"] = [r.attrs["kappa"] for r in res]
    print(b, mode, len(df), f"{time.time() - t0:.0f}s", flush=True)
    return df


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        b, mode = (arg.split(":") + ["truncated"])[:2]
        df = run(b, mode)
        df.to_pickle(os.path.join(ev.CACHE_DIR, f"r13_hf_ideas__{b}" + ("" if mode == "truncated" else "__" + mode) + ".pkl"))
