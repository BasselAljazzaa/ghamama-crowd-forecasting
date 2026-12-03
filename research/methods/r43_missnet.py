"""
Round 43 addendum section 4.2: missing with the camera network.
A missing gap of camera X (minutes a..e) sits inside a released block: X is released at a-1 and e+1 and the other cameras
are released at the same minutes. Fills:
  line        the reference (linear interpolation of X)
  share       brief's form: X(t) = s_X(t) x crowd(t), crowd = sum of the anchor cameras released at every minute a-1..e+1,
              s_X log-linear between its values at the two gap edges (a-1, e+1)
  dep(G, b)   line_X(t) x exp(b x mean_c log(V_c(t) / line_c(t))), c in anchor set G released at t and at both edges: each
              anchor's departure from ITS OWN straight line across the gap (b = 1 ~ share with equal camera weights)
  anchor sets ALL (every other released camera), AEF (A/E/F), NEAR (A/E/F for A/E/F/B/D, every camera otherwise)
Benches: TX (round 14: real gap clusters cut into the other test day), T (random test-week gaps), J (training weeks),
SYN (synthetic single-camera gaps of the real lengths inside the released blocks of Fri 18 / Sat 19, all 13 cameras).
Compared with the current mix X22F = (1 - w) CDH + w fresh (w 0.5 on A/E, 0.2 elsewhere) where fresh is cached (TX, T).
    python methods/r43_missnet.py -> reports/figures/round43_missnet.txt, cache/r43/missnet.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods.r14_common import ev, gaps_of, FRI, SAT  # noqa: E402
from methods import r14_missbench as MB  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r43")
FIG = os.path.join(ev.ROOT, "reports", "figures")
AEF = ["cam_A", "cam_E", "cam_F"]
BS = (0.25, 0.5, 0.75, 1.0)
GROUPS = {"AEF": ["cam_A", "cam_E", "cam_F"], "BDG": ["cam_B", "cam_D", "cam_G"], "CH": ["cam_C", "cam_H"],
          "IM": ["cam_I", "cam_J", "cam_K", "cam_L", "cam_M"]}


def grp(u):
    return [g for g, us in GROUPS.items() if u in us][0]


def interp_edges(V, j, a, e, t):
    x0, x1 = V[a - 1, j], V[e + 1, j]
    w = (t - (a - 1)) / (e + 1 - (a - 1))
    return x0 + w * (x1 - x0)


def anchors(u, V, a, e, kind):
    others = [c for c in ev.UNITS if c != u]
    if kind == "AEF":
        cand = [c for c in AEF if c != u]
    elif kind == "NEAR":
        cand = [c for c in AEF if c != u] if u in AEF + ["cam_B", "cam_D"] else others
    else:
        cand = others
    return [c for c in cand if np.isfinite(V[a - 1, ev.UI[c]]) and np.isfinite(V[e + 1, ev.UI[c]])]


def fill_gap(V, u, a, e):
    """predictions for minutes a..e of camera u; dict name -> array"""
    j = ev.UI[u]
    t = np.arange(a, e + 1)
    line = interp_edges(V, j, a, e, t)
    out = {"line": line}
    # share (brief): sum crowd over anchors released at every minute a-1..e+1
    cs = [c for c in ev.UNITS if c != u and np.isfinite(V[a - 1:e + 2, ev.UI[c]]).all()]
    if cs and np.isfinite(V[a - 1, j]) and np.isfinite(V[e + 1, j]):
        cr = V[a - 1:e + 2][:, [ev.UI[c] for c in cs]].sum(1)
        s0 = max(V[a - 1, j], 0.5) / max(cr[0], 0.5)
        s1 = max(V[e + 1, j], 0.5) / max(cr[-1], 0.5)
        w = (t - (a - 1)) / (e + 1 - (a - 1))
        out["share"] = np.exp((1 - w) * np.log(s0) + w * np.log(s1)) * cr[1:-1]
    else:
        out["share"] = line
    for kind in ("ALL", "AEF", "NEAR"):
        cs = anchors(u, V, a, e, kind)
        dep = np.zeros(len(t))
        if cs:
            M = np.full((len(t), len(cs)), np.nan)
            for k, c in enumerate(cs):
                jc = ev.UI[c]
                lc = interp_edges(V, jc, a, e, t)
                M[:, k] = np.log(np.clip(V[t, jc], 0.5, None) / np.clip(lc, 0.5, None))
            with np.errstate(all="ignore"):
                dep = np.nan_to_num(np.nanmean(M, 1))
        out[f"dep_{kind}"] = dep
    return out


def fill_rows(h, V):
    """h: missing rows of one view (unit, minute_of_day); returns DataFrame with line / share / dep_* columns"""
    h = h.copy()
    res = {k: np.full(len(h), np.nan) for k in ("line", "share", "dep_ALL", "dep_AEF", "dep_NEAR")}
    for u, g in h.groupby("unit"):
        m = np.sort(g.minute_of_day.astype(int).unique())
        parts = np.split(m, np.flatnonzero(np.diff(m) > 1) + 1)
        for p in parts:
            a, e = int(p[0]), int(p[-1])
            # the gap in the VIEW may be longer than the scored rows (e.g. unscored neighbours): extend to the NaN run
            j = ev.UI[u]
            while a - 1 >= 0 and not np.isfinite(V[a - 1, j]):
                a -= 1
            while e + 1 < 1440 and not np.isfinite(V[e + 1, j]):
                e += 1
            if a - 1 < 0 or e + 1 >= 1440:
                continue
            f = fill_gap(V, u, a, e)
            for t_, i in zip(g.minute_of_day.astype(int), np.flatnonzero(h.unit.values == u)):
                pass
            sel = np.flatnonzero((h.unit.values == u) & (h.minute_of_day.values >= p[0]) & (h.minute_of_day.values <= p[-1]))
            tt = h.minute_of_day.values[sel].astype(int) - a
            for k, v in f.items():
                res[k][sel] = v[tt]
    for k, v in res.items():
        h[k] = v
    return h


def with_dep(q, b_by_group, kind):
    b = np.array([b_by_group.get(grp(u), 0.0) for u in q.unit])
    return q.line * np.exp(b * q[f"dep_{kind}"])


def ratio(q, c):
    return float(np.abs(q[c] - q.y).sum() / np.abs(q.ref_score - q.y).sum())


def views_of(names):
    out = {}
    if "TX" in names:
        for f in MB.build_tx():
            out[f.targets[0].view.name] = f.targets[0].view.values
    if "T" in names:
        for f in ev.build_testweek_folds():
            for t in f.targets:
                out[t.view.name] = t.view.values
    if "J" in names:
        for f in ev.build_folds("both_weeks_jit"):
            for t in f.targets:
                out[t.view.name] = t.view.values
    return out


def synthetic(rng, n_per=500):
    full, rel, holes = ev.load_data()
    G = gaps_of(holes[holes.kind == "missing"])
    lens = G.n.values.astype(int)
    rows = []
    views = {}
    for rec in (ev.LAYOUTS["Fri"], ev.LAYOUTS["Sat"]):
        R = rel[rec]
        T = R.values
        cams = [u for u in ev.UNITS if np.isfinite(T[:, ev.UI[u]]).sum() > 30]
        k = 0
        tries = 0
        while k < n_per and tries < 50000:
            tries += 1
            u = cams[rng.integers(len(cams))]
            j = ev.UI[u]
            L = int(rng.choice(lens))
            a = int(rng.integers(1, 1440 - L - 1))
            e = a + L - 1
            if not np.isfinite(T[a - 1:e + 2, j]).all():
                continue
            name = f"{rec}#SYN{k}"
            V = T.copy()
            V[a:e + 1, j] = np.nan
            views[name] = V
            for tm in range(a, e + 1):
                rows.append(dict(recording=name, unit=u, minute_of_day=tm, y=T[tm, j], day=R.day,
                                 layout="Fri" if rec == ev.LAYOUTS["Fri"] else "Sat", gap=name))
            k += 1
    h = pd.DataFrame(rows)
    return h, views


def main():
    os.makedirs(OUT, exist_ok=True)
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    rng = np.random.default_rng(4342)
    say("# Round 43 addendum 4.2: missing with the camera network (methods/r43_missnet.py)")
    M = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r14_ideas.pkl"))
    B = {}
    V = views_of(("TX", "T", "J"))
    for bn in ("TX", "T", "J"):
        d = M[bn].copy()
        parts = []
        for rec, g in d.groupby("recording"):
            if rec not in V:
                continue
            parts.append(fill_rows(g, V[rec]))
        q = pd.concat(parts, ignore_index=True)
        miss = np.abs(q.line - q.reference).max()
        say(f"  {bn}: rows {len(q)} of {len(d)}; line vs the bench reference max |diff| {miss:.3f}")
        B[bn] = q
    fr = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r22", "tx_fresh.pkl"))[["id", "fresh"]]
    B["TX"] = B["TX"].merge(fr, on="id", how="left")
    T20 = pd.read_pickle(os.path.join(ev.ROOT, "tmp", "r20_tabs.pkl"))["missing"]
    B["T"] = B["T"].merge(T20[T20.bench == "T"][["id", "fresh"]], on="id", how="left")
    for bn in ("TX", "T"):
        q = B[bn]
        w = np.where(q.unit.isin(["cam_A", "cam_E"]), 0.5, 0.2)
        q["X22"] = np.where(q.fresh.notna(), (1 - w) * q.CDH + w * q.fresh, q.CDH)
    B["J"]["X22"] = B["J"].CDH
    S, SV = synthetic(rng)
    S = fill_rows(S, None) if False else pd.concat([fill_rows(g, SV[r]) for r, g in S.groupby("recording")], ignore_index=True)
    S["ref_score"] = S.line
    S["reference"] = S.line
    B["SYN"] = S
    say(f"  SYN: {S.gap.nunique()} synthetic gaps, {len(S)} rows, all 13 cameras (lengths drawn from the real missing gaps)")
    # fit b per camera group on J (training weeks), for each anchor kind
    kinds = ("ALL", "AEF", "NEAR")
    fit = {}
    for kind in kinds:
        bg = {}
        for gname in GROUPS:
            q = B["J"][B["J"].unit.map(grp) == gname]
            if not len(q):
                bg[gname] = 0.0
                continue
            best = min((0.0,) + BS, key=lambda b: np.abs(q.line * np.exp(b * q[f"dep_{kind}"]) - q.y).sum())
            bg[gname] = best
        fit[kind] = bg
        say(f"  b fitted on J ({kind}): {bg}")
    say("\n## Ratio vs the reference (line) per bench and layout (lower = better); X22 = the current mix (CDH on J)")
    cols = ["X22", "share"] + [f"dep_{k}@{b}" for k in kinds for b in BS] + [f"J-fit {k}" for k in kinds] + ["50/50 X22+share", "50/50 X22+depALL1"]
    table = []
    for bn, q in B.items():
        for lay in ("Fri", "Sat"):
            for grpn in ("all",) + tuple(GROUPS):
                g = q[q.layout == lay] if grpn == "all" else q[(q.layout == lay) & (q.unit.map(grp) == grpn)]
                if len(g) < 20:
                    continue
                r = dict(bench=bn, layout=lay, grp=grpn, n=len(g))
                for k in kinds:
                    for b in BS:
                        r[f"dep_{k}@{b}"] = ratio(g.assign(p=g.line * np.exp(b * g[f"dep_{k}"])), "p")
                    r[f"J-fit {k}"] = ratio(g.assign(p=with_dep(g, fit[k], k)), "p")
                r["share"] = ratio(g, "share")
                if "X22" in g and g.X22.notna().all():
                    r["X22"] = ratio(g, "X22")
                    r["50/50 X22+share"] = ratio(g.assign(p=0.5 * g.X22 + 0.5 * g.share), "p")
                    r["50/50 X22+depALL1"] = ratio(g.assign(p=0.5 * g.X22 + 0.5 * g.line * np.exp(g.dep_ALL)), "p")
                table.append(r)
    Tb = pd.DataFrame(table)
    pd.set_option("display.width", 250)
    for grpn in ("all",) + tuple(GROUPS):
        x = Tb[Tb.grp == grpn]
        if len(x):
            say(f"\n  cameras: {grpn}")
            say(x[["bench", "layout", "n"] + [c for c in cols if c in x]].round(3).to_string(index=False))
    pd.to_pickle(dict(B=B, Tb=Tb, fit=fit), os.path.join(OUT, "missnet.pkl"))
    open(os.path.join(FIG, "round43_missnet.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
