"""
Round 7, Task C checks (writes reports/figures/round7_checks.txt):

C1  Camera pairs per day: correlation of 5-minute changes (3-minute smoothed log counts) and the median
    level ratio. Released rows only on the test days.
C2  Hidden holes whose reference source camera is not released at the needed minute (the organizers'
    reference then uses the source's unreleased true value; round 2).
C3  v2's forecast ratio on the transplanted bench per target day and camera (why J-Sat is weak).
C4  Missing per camera: M4, M4 with the A/E/F missing model, M4 with one model per group.
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round7_checks.txt")
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def c1():
    full, rel, _ = ev.load_data()
    pairs = [("cam_A", "cam_E"), ("cam_A", "cam_F"), ("cam_E", "cam_F"), ("cam_B", "cam_G"), ("cam_B", "cam_D"),
             ("cam_D", "cam_G"), ("cam_C", "cam_H")]
    rows = []
    for name, r in sorted({**full, **rel}.items(), key=lambda x: x[1].day):
        S = pd.DataFrame(r.values).rolling(3, center=True, min_periods=2).mean().values
        with np.errstate(divide="ignore", invalid="ignore"):
            L = np.log(S)
        d5 = L[5:] - L[:-5]
        for a, b in pairs:
            x, y = d5[:, ev.UI[a]], d5[:, ev.UI[b]]
            ok = np.isfinite(x) & np.isfinite(y)
            lv = np.isfinite(S[:, ev.UI[a]]) & np.isfinite(S[:, ev.UI[b]])
            rows.append(dict(day=r.day[5:], pair=f"{a[-1]}-{b[-1]}",
                             corr5=np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 50 else np.nan,
                             ratio=np.median(S[lv, ev.UI[a]] / S[lv, ev.UI[b]]) if lv.sum() > 50 else np.nan))
    df = pd.DataFrame(rows)
    say("C1. Correlation of 5-minute changes, per day (pooled over the day's recordings):")
    say(df.pivot_table(index="pair", columns="day", values="corr5").round(2).to_string())
    say("C1. Median level ratio, per day:")
    say(df.pivot_table(index="pair", columns="day", values="ratio").round(2).to_string())


def c2():
    _, rel, holes = ev.load_data()
    src = {"cam_B": "cam_D", "cam_G": "cam_E", "cam_D": "cam_B"}
    say("\nC2. Hidden holes whose reference source is not released at the needed minute:")
    for lay, r in ev.LAYOUTS.items():
        V = rel[r].values
        for kind in ("hidden", "hidden-future"):
            h = holes[(holes.recording == r) & (holes.kind == kind)]
            for u, g in h.groupby("unit"):
                t = (g.minute_of_day if kind == "hidden" else g.now_minute_of_day).values.astype(int)
                say(f"  {lay} {kind:13s} {u}: {int((~np.isfinite(V[t, ev.UI[src[u]]])).sum())} of {len(g)}")


def _r(g, c):
    return np.abs(g.y - g[c]).sum() / np.abs(g.y - g.ref_score).sum()


def c3():
    df = pd.read_pickle(os.path.join(ev.CACHE_DIR, "v2__both_weeks_jit__fold_full__s0.pkl")).holes
    f = df[df.kind == "forecast"].copy()
    f["base"] = f.recording.str.replace(r"@.*", "", regex=True)
    say("\nC3. v2 forecast ratio on both_weeks_jit per target day (share of the layout's reference error) and camera:")
    for (lay, b), g in f.groupby(["layout", "base"]):
        tot = np.abs(f[f.layout == lay].y - f[f.layout == lay].ref_score).sum()
        say(f"  {lay} {b}: share {np.abs(g.y - g.ref_score).sum() / tot:.2f}, ratio {_r(g, 'pred'):.3f};  "
            + " ".join(f"{u[-1]} {_r(w, 'pred'):.2f}" for u, w in g.groupby("unit")))


def c4():
    R6 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r6_missing.pkl"))
    say("\nC4. Missing ratio per camera (share of the reference error): M4 / M4 with A/E/F model / M4 with per-group models")
    for d in ("both_weeks_jit", "testweek"):
        v = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r7_v2var__{d}.pkl"))
        m = v[v.kind == "missing"].copy()
        g = R6[d]["M1 group"].holes.set_index("id").pred.reindex(m.id).values
        for c in ("v2", "MB-AEF", "MB-ALL"):
            m["M4_" + c] = 0.5 * m[c] + 0.5 * g
        for lay in ("Fri", "Sat"):
            x = m[m.layout == lay]
            tot = np.abs(x.y - x.ref_score).sum()
            say(f"  {d} {lay}: " + "  ".join(
                f"{u[-1]}({np.abs(w.y - w.ref_score).sum() / tot:.2f}) {_r(w, 'M4_v2'):.3f}/{_r(w, 'M4_MB-AEF'):.3f}/{_r(w, 'M4_MB-ALL'):.3f}"
                for u, w in x.groupby("unit")))


if __name__ == "__main__":
    c1(); c2(); c3(); c4()
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())
