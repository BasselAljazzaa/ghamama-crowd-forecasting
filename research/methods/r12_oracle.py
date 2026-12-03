"""
Round 12, steps 2 and 4: oracle table (which missing information would help most) and the noise floor.
Diagnostics on the bench only; nothing here enters a file.

Inputs: cache/r12_oracle__{dense,both_weeks_jit,testweek}.pkl (methods/r12_models.py, REGISTRY "oracle").
Learned oracles O-* = v2's LightGBM refitted with the true column(s) (see r12_models docstring).
Model-free oracles on v2's own prediction, per (target, now, camera) path of up to 15 minutes:
  P-lev     v2 x (true mean of the path / v2's mean)      -> what is left is v2's SHAPE error (+ noise)
  P-shape   v2's mean x (smoothed true path / its mean)  -> what is left is v2's LEVEL error
  P-smooth  the smoothed true value (mean of the 4 neighbouring minutes t-2, t-1, t+1, t+2, the minute itself
            excluded) -> only minute-to-minute counter noise is left (an upper bound of the noise floor)
Noise floor (step 4), three readings:
  N1  P-smooth (above);
  N2  variogram: per camera and day, gamma(k) = mean (x[t+k]-x[t])^2 / 2 for k = 1, 2 on the truth; with a
      locally linear signal, noise variance = (4 gamma1 - gamma2) / 3; floor MAE = sigma sqrt(2/pi), with sigma
      taken from the camera's level at the hole (relative noise sigma / level estimated per camera);
  N3  the best learned oracle (all oracle columns together are not fitted, so the best single one is used).
Output: reports/figures/round12_oracle.txt
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_stats as S  # noqa: E402
from methods import r9_fbench as FB  # noqa: E402
from methods import r12_dissect as DS  # noqa: E402
from methods.r12_models import ORACLES  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round12_oracle.txt")
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def truth_grid(rec_name):
    full, released, _ = ev.load_data()
    base = rec_name.split("@")[0].split("#")[0]
    return full[base].values if base in full else released[base].values


def add_model_free(df):
    df = df.copy()
    df["base_rec"] = df.recording.str.split("@").str[0].str.split("#").str[0]
    sm = np.full(len(df), np.nan)
    for r, g in df.groupby("base_rec"):
        Y = truth_grid(r)
        t = g.minute_of_day.values.astype(int)
        j = g.unit.map(ev.UI).values
        nb = np.stack([Y[np.clip(t + k, 0, 1439), j] for k in (-2, -1, 1, 2)])
        with np.errstate(all="ignore"):
            sm[df.index.get_indexer(g.index)] = np.nanmean(nb, axis=0)
    df["y_sm"] = np.where(np.isfinite(sm), sm, df.y)
    key = df.recording + "|" + df.now_minute_of_day.astype(int).astype(str) + "|" + df.unit
    gm = df.groupby(key)
    mv2, my, msm = gm.v2.transform("mean"), gm.y.transform("mean"), gm.y_sm.transform("mean")
    df["P-lev"] = df.v2 * my / mv2
    df["P-shape"] = mv2 * df.y_sm / msm
    df["P-smooth"] = df.y_sm
    return df


def noise_sigma():
    """Relative counter noise per camera from the variogram of the full training days: sigma / level."""
    full, _, _ = ev.load_data()
    rows = []
    for r, rec in full.items():
        for u in ev.SCORED_UNITS:
            x = rec.values[:, ev.UI[u]]
            ok = np.isfinite(x)
            if ok.sum() < 200:
                continue
            d1 = x[1:] - x[:-1]
            d2 = x[2:] - x[:-2]
            g1, g2 = np.nanmean(d1 ** 2) / 2, np.nanmean(d2 ** 2) / 2
            var = max((4 * g1 - g2) / 3, 0)
            # Poisson-like scaling: sigma^2 = c x level -> c = var / mean level
            rows.append(dict(rec=r, unit=u, sigma=np.sqrt(var), level=np.nanmean(x), c=var / np.nanmean(x),
                             rel=np.sqrt(var) / np.nanmean(x)))
    t = pd.DataFrame(rows)
    return t.groupby("unit")[["sigma", "level", "c", "rel"]].median(), t


def floor_mae(df, cpar):
    """N2: E|noise| per hole with sigma^2 = c_u x level (level = the smoothed truth at the hole)."""
    c = df.unit.map(cpar.c).values
    lev = np.clip(df.y_sm.values, 0, None)
    return np.sqrt(2 / np.pi) * np.sqrt(c * lev)


def bench_tables():
    tabs = {}
    for b, name in (("D", "dense"), ("J", "both_weeks_jit"), ("T", "testweek")):
        p = os.path.join(ev.CACHE_DIR, f"r12_oracle__{name}.pkl")
        if not os.path.exists(p):
            continue
        df = pd.read_pickle(p)
        df = add_model_free(df)
        if b == "D":
            df["train"] = "rich"
            w, _ = FB.fbr_weights(df)
            df["w"] = w
        tabs[b] = df
    return tabs


def views(tabs):
    """(label, df, weights) for the benches used in the report."""
    out = []
    for lay in ("Sat", "Fri"):
        if "D" in tabs:
            d = tabs["D"][tabs["D"].layout == lay]
            out.append((f"FBR+-{lay}", d, d.w.values))
        if "J" in tabs:
            j = tabs["J"][tabs["J"].layout == lay]
            jr = j[j.day.isin(("2026-09-04", "2026-09-05"))]
            js = j[~j.day.isin(("2026-09-04", "2026-09-05"))]
            out.append((f"Jrich-{lay}", jr, None))
            out.append((f"Jsparse-{lay}", js, None))
        if "T" in tabs:
            t = tabs["T"][tabs["T"].layout == lay]
            out.append((f"T-{lay}", t, None))
    return out


def main():
    tabs = bench_tables()
    cpar, _ = noise_sigma()
    say("# Round 12 steps 2 and 4: oracle table and noise floor (bench only; forecast ratio vs the last value)")
    say("# learned oracle O-x = v2's LightGBM refitted with the TRUE information x (0.8/0.2 blend as v2)")
    say("\nRelative counter noise per camera (variogram of full training days; median over days):")
    say(cpar.round(3).to_string())
    cols = ["v2"] + list(ORACLES) + ["v2_raw"] + [o + "_raw" for o in ORACLES] + ["P-lev", "P-shape", "P-smooth"]
    V = views(tabs)
    res = {}
    say("\n## ratio per bench (lower = better); in brackets the gain vs v2")
    say(f"{'column':10s} " + " ".join(f"{lab:>16s}" for lab, _, _ in V))
    for c in cols + ["N2-floor"]:
        cells = []
        for lab, d, w in V:
            if c == "N2-floor":
                e = floor_mae(d, cpar)
                ww = np.ones(len(d)) if w is None else w
                r = float(np.sum(ww * e) / np.sum(ww * np.abs(d.y - d.ref_score)))
            else:
                r = S.ratio(d, c, w)
            res[(c, lab)] = r
            g = r - res[("v2_raw" if c.endswith("_raw") else "v2", lab)] if c not in ("v2", "v2_raw") else 0
            cells.append(f"{r:7.3f} ({g:+.3f})" if c not in ("v2", "v2_raw") else f"{r:7.3f}         ")
        say(f"{c:10s} " + " ".join(f"{x:>16s}" for x in cells))
    # ranked oracle table on the realistic Saturday bench
    for lab in ("FBR+-Sat", "Jrich-Sat", "T-Sat", "FBR+-Fri"):
        if ("v2", lab) not in res:
            continue
        say(f"\n## ranked: information -> oracle gain on {lab} (v2 {res[('v2', lab)]:.3f})")
        rk = sorted(ORACLES, key=lambda c: res[(c + "_raw", lab)])
        for c in rk:
            say(f"   {c:8s} {', '.join(ORACLES[c]):22s} blended {res[(c, lab)]:.3f} (gain {res[(c, lab)] - res[('v2', lab)]:+.3f})"
                f"   unblended {res[(c + '_raw', lab)]:.3f} (gain vs v2_raw {res[(c + '_raw', lab)] - res[('v2_raw', lab)]:+.3f})")
    # where do the oracles act on FBR+-Sat (by camera group and phase of now)
    if "D" in tabs:
        d = tabs["D"][tabs["D"].layout == "Sat"]
        d = d.join(DS.annotate(d.assign(v2=d.v2))[["now_ph", "grp", "hb", "prayer"]])
        say("\n## FBR+-Sat: oracle ratios by phase of now (rows) -- where each kind of information matters")
        show = ["v2", "v2_raw", "O-lev_raw", "O-end_raw", "O-time_raw", "O-surge_raw", "O-grp_raw", "P-lev", "P-shape", "P-smooth"]
        say(f"{'now_ph':10s} {'ref_sh':>6s} " + " ".join(f"{c[:9]:>9s}" for c in show))
        tot = np.sum(d.w * np.abs(d.y - d.ref_score))
        for ph, q in d.groupby("now_ph"):
            sh = np.sum(q.w * np.abs(q.y - q.ref_score)) / tot
            say(f"{ph:10s} {sh:6.3f} " + " ".join(f"{S.ratio(q, c, q.w):9.3f}" for c in show))
        say(f"\n{'group':10s} {'ref_sh':>6s} " + " ".join(f"{c[:9]:>9s}" for c in show))
        for gname, q in d.groupby("grp"):
            sh = np.sum(q.w * np.abs(q.y - q.ref_score)) / tot
            say(f"{gname:10s} {sh:6.3f} " + " ".join(f"{S.ratio(q, c, q.w):9.3f}" for c in show))
        say(f"\n{'horizon':10s} {'ref_sh':>6s} " + " ".join(f"{c[:9]:>9s}" for c in show))
        for gname, q in d.groupby("hb"):
            sh = np.sum(q.w * np.abs(q.y - q.ref_score)) / tot
            say(f"{gname:10s} {sh:6.3f} " + " ".join(f"{S.ratio(q, c, q.w):9.3f}" for c in show))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())
    pd.to_pickle(res, os.path.join(ev.CACHE_DIR, "r12_oracle_res.pkl"))


if __name__ == "__main__":
    main()
