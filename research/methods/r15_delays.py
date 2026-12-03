"""
Round 15, task A: is the exit delay a property of the day? (reports/round_15_designs.md, section 1)

A1  true onsets / peaks on the full days (r12_models.surges), per camera, day, prayer; group medians.
A2  day effect: LOO deviations, SDs, consecutive-prayer correlation, next-prayer prediction errors, shrinkage w.
A3  template fit of an exit from released minutes (leaders A/E/F, common onset, free level per camera), validated
    on every full-day exit masked with the real test layout of the same weekday, aligned at the adhan.
A4  real test-week check: each released exit of Sep 18 / 19 measured by A3; its leader onset predicted from the
    training prior and from the prior + the same day's earlier measured exits.
Output: reports/figures/round15_delays.txt, cache/r15_delays.pkl
Reads train.csv (full days) and the released test table; evaluation only (no file is built from this script).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402  (data cache)
import evaluation as ev  # noqa: E402
from methods import r12_models as M  # noqa: E402
from methods import r12_surge as SS  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round15_delays.txt")
PKL = os.path.join(ev.CACHE_DIR, "r15_delays.pkl")
GROUPS = {"AEF": ("cam_A", "cam_E", "cam_F"), "BDG": ("cam_B", "cam_D", "cam_G"), "CH": ("cam_C", "cam_H")}
LEAD = [ev.UI[u] for u in GROUPS["AEF"]]
ORD = ("dhuhr", "asr", "maghrib", "isha")


def cls(p, wd):
    return SS.pclass(p, wd)


def E_of(day, wd):
    return SS.expected_ends(day, wd)


# ------------------------------------------------------------------------------------------------ A1
def true_exits(full: dict) -> pd.DataFrame:
    rows = []
    for r, rec in full.items():
        P = ev.prayer_times(rec.day)
        E = E_of(rec.day, rec.weekday)
        V = rec.values
        for j in range(8):
            for (Ee, on, tp, hi) in M.surges(V, rec.day, rec.weekday, j, ("r15true", r)):
                p = min(E, key=lambda q: abs(E[q] - Ee))
                seg = V[max(Ee - 20, 0):Ee + 41, j]
                if np.isfinite(seg).sum() < 55:          # the whole exit must be recorded
                    continue
                rows.append(dict(rec=r, day=rec.day, wd=rec.weekday, prayer=p, c=cls(p, rec.weekday), unit=ev.UNITS[j],
                                 adhan=P[p], E=E[p], onset=on, peak=tp, d_on=on - P[p], d_pk=tp - P[p]))
    return pd.DataFrame(rows)


def group_table(X: pd.DataFrame) -> pd.DataFrame:
    g = []
    for gname, us in GROUPS.items():
        q = X[X.unit.isin(us)].groupby(["day", "wd", "prayer", "c"]).agg(d_on=("d_on", "median"), d_pk=("d_pk", "median"),
                                                                           n=("unit", "size")).reset_index()
        q["grp"] = gname
        g.append(q)
    return pd.concat(g, ignore_index=True)


# ------------------------------------------------------------------------------------------------ A2
def day_effect(G: pd.DataFrame, say):
    out = {}
    for gname in GROUPS:
        q = G[(G.grp == gname) & (G.c != "jumuah")].copy()
        # Isha class split by weekday (Saturday iqama later): key = prayer + (wd for isha)
        q["key"] = np.where(q.prayer == "isha", "isha_" + q.wd, q.prayer)
        loo = []
        for i, r in q.iterrows():
            o = q[(q.key == r.key) & (q.day != r.day)]
            if not len(o):   # Friday Isha has one day only: fall back to all Isha
                o = q[(q.prayer == r.prayer) & (q.day != r.day)]
            loo.append(o.d_on.mean() if len(o) else np.nan)
        q["prior"] = loo
        q["dev"] = q.d_on - q.prior
        q = q.sort_values(["day", "adhan" if "adhan" in q else "prayer"])
        q["order"] = q.prayer.map({p: i for i, p in enumerate(ORD)})
        q = q.sort_values(["day", "order"])
        out[gname] = q
    # variance components on leaders: between-day variance of the day mean deviation, within-day variance
    q = out["AEF"].dropna(subset=["dev"])
    dm = q.groupby("day").dev.agg(["mean", "size", "var"])
    sig2 = float(np.nanmean(q.groupby("day").dev.var(ddof=1)))         # within-day
    nbar = float(dm["size"].mean())
    tau2 = float(np.var(dm["mean"], ddof=1) - sig2 / nbar)              # between-day (method of moments)
    return out, dict(sig2=sig2, tau2=tau2, nbar=nbar)


def next_prayer_errors(q: pd.DataFrame, tau2, sig2):
    rows = []
    for day, d in q.groupby("day"):
        d = d.sort_values("order")
        for k in range(1, len(d)):
            prev = d.iloc[:k]
            cur = d.iloc[k]
            n = len(prev)
            w = 0.0 if tau2 <= 0 else tau2 / (tau2 + sig2 / n)
            rows.append(dict(day=day, prayer=cur.prayer, truth=cur.d_on, prior=cur.prior,
                             e_prior=cur.d_on - cur.prior,
                             e_prev=cur.d_on - (cur.prior + prev.dev.iloc[-1]),
                             e_mean1=cur.d_on - (cur.prior + prev.dev.mean()),
                             e_shrunk=cur.d_on - (cur.prior + w * prev.dev.mean()), w=w, n_prev=n))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ A3
def s3log(x):
    with np.errstate(all="ignore"):
        s = np.log(SS._cent(x, 3))
    s[~np.isfinite(x)] = np.nan
    return s


def fit_exit(V, E_e, c, tm: SS.Templates, wd, upto=None, need=6):
    """Template fit of one exit (leaders, common onset o, free level per camera). Returns (o, cost, n_used) or None."""
    lo, hi = int(round(E_e)) - 30, int(round(E_e)) + 60
    if upto is not None:
        hi = min(hi, upto)
    ts = np.arange(max(lo, 0), min(hi, 1439) + 1)
    if len(ts) < need:
        return None
    use = []
    for j in LEAD:
        got = tm.get(c, j, wd)
        if got is None:
            continue
        x = V[:, j].copy()
        if upto is not None:
            x[upto + 1:] = np.nan
        s = s3log(x)
        ok = ts[np.isfinite(s[ts])]
        n_core = np.sum((ok >= E_e - 15) & (ok <= E_e + 45))
        if n_core < need:
            continue
        use.append((got[0], s, ok))
    if not use:
        return None
    best = None
    for o in range(int(round(E_e)) - 15, int(round(E_e)) + 31):
        cost, n = 0.0, 0
        for T, s, ok in use:
            r = s[ok] - SS.tval(T, ok - o)
            cost += float(np.sum((r - r.mean()) ** 2))
            n += len(ok)
        cost /= max(n, 1)
        if best is None or cost < best[1]:
            best = (o, cost, n)
    return best


def layout_mask(rel_test, day_test, day_src, wd):
    """Function: minute on the source day -> released? (the real test layout of the same weekday, aligned at each
    prayer's adhan; the alignment used is the nearest prayer's)."""
    Pt, Ps = ev.prayer_times(day_test), ev.prayer_times(day_src)
    Vt = rel_test.values

    def mask(V, p):
        sh = int(round(Pt[p] - Ps[p]))
        out = V.copy()
        for j in range(V.shape[1]):
            for t in range(1440):
                tt = t + sh
                if not (0 <= tt < 1440) or not np.isfinite(Vt[tt, j]):
                    out[t, j] = np.nan
        return out
    return mask


def main():
    lines = []
    say = C.say_to(lines)
    full, rel, holes = ev.load_data()
    X = true_exits(full)
    G = group_table(X)
    say("# Round 15 task A: exit delays (onset = 20% of the rise, r12_models.surges; delay = minutes after the adhan, our formula)")
    say("\n## A1. Onset delay (and peak delay) by day, prayer and camera group (group median over cameras)")
    piv = G.pivot_table(index=["c", "day", "wd"], columns="grp", values=["d_on", "d_pk"]).round(1)
    say(piv.to_string())
    say("\nper camera (onset delay):")
    say(X.pivot_table(index=["c", "day"], columns="unit", values="d_on").round(0).to_string())
    lagt = X.merge(G[G.grp == "AEF"][["day", "prayer", "d_on"]].rename(columns={"d_on": "lead"}), on=["day", "prayer"])
    lagt["lag"] = lagt.d_on - lagt.lead
    say("\nlag of each camera behind the leaders' median onset (median over exits, ordinary prayers / Jumu'ah):")
    say(lagt.assign(j=lagt.c == "jumuah").pivot_table(index="j", columns="unit", values="lag", aggfunc="median").round(1).to_string())

    say("\n## A2. Is the delay a property of the day? (ordinary prayers; LOO prior per prayer, Isha by weekday)")
    Q, vc = day_effect(G, say)
    for g in GROUPS:
        q = Q[g]
        say(f"\n{g}: deviation from the LOO prior (minutes)")
        say(q.pivot_table(index="day", columns="prayer", values="dev").reindex(columns=list(ORD)).round(1).to_string())
        sd_between = q.groupby("key").d_on.std(ddof=1)
        say("   between-day SD of the delay per prayer: " + ", ".join(f"{k} {v:.1f}" for k, v in sd_between.items()))
        say(f"   within-day SD of the deviation across prayers (mean over days): "
            f"{np.nanmean(q.groupby('day').dev.std(ddof=1)):.1f}")
        # consecutive correlation
        pairs = []
        for day, d in q.groupby("day"):
            d = d.sort_values("order")
            for a, b in zip(d.dev.values[:-1], d.dev.values[1:]):
                pairs.append((a, b))
        if len(pairs) >= 3:
            a, b = np.array(pairs).T
            say(f"   consecutive-prayer correlation of the deviation: {np.corrcoef(a, b)[0, 1]:+.2f} (n = {len(pairs)} pairs)")
    say(f"\nleaders: within-day variance sigma2 = {vc['sig2']:.2f}, between-day variance of the day effect tau2 = "
        f"{vc['tau2']:.2f} (method of moments; n per day {vc['nbar']:.1f})")
    NP = next_prayer_errors(Q["AEF"], vc["tau2"], vc["sig2"])
    say("\nnext-prayer prediction (leaders), error = truth - prediction, minutes:")
    say(NP.round(2).to_string(index=False))
    say("   MAE: " + ", ".join(f"{c[2:]} {NP[c].abs().mean():.2f}" for c in ("e_prior", "e_prev", "e_mean1", "e_shrunk")))
    w_fit = float(NP.w.iloc[-1]) if len(NP) else 0.0

    # --------------------------------------------------------------------------------------- A3 validation
    say("\n## A3. Template fit from released minutes, validated on full-day exits masked with the real test layout")
    val = []
    for r, rec in full.items():
        others = {k: v for k, v in full.items() if k != r}
        tm = SS.Templates(others)
        lay = ev.LAYOUTS["Fri" if rec.weekday == "Fri" else "Sat"]
        mk = layout_mask(rel[lay], rel[lay].day, rec.day, rec.weekday)
        E = E_of(rec.day, rec.weekday)
        for p in ev.DAY_PRAYERS:
            c = cls(p, rec.weekday)
            tr = G[(G.grp == "AEF") & (G.day == rec.day) & (G.prayer == p)]
            if not len(tr):
                continue
            truth = float(tr.d_on.iloc[0] + ev.prayer_times(rec.day)[p])
            Vm = mk(rec.values, p)
            for mode, V in (("masked", Vm), ("full", rec.values)):
                f = fit_exit(V, E[p], c, tm, rec.weekday)
                val.append(dict(day=rec.day, prayer=p, c=c, mode=mode, truth=truth,
                                fit=np.nan if f is None else f[0], err=np.nan if f is None else f[0] - truth,
                                n=0 if f is None else f[2]))
    VAL = pd.DataFrame(val)
    say(VAL.round(1).to_string(index=False))
    vm = VAL[VAL["mode"] == "masked"].groupby("c").err.agg(lambda e: np.nanmean(np.abs(e)))
    say("validation MAE (masked, minutes) by class: " + ", ".join(f"{k} {v:.1f}" for k, v in vm.items()))
    usable = {k for k, v in vm.items() if v <= 4.0}
    say(f"exit classes usable for updating (MAE <= 4 min): {sorted(usable)}")

    # --------------------------------------------------------------------------------------- A4 real test week
    say("\n## A4. Real test week: released exits measured by A3 (whole released table; evaluation only)")
    tm_all = SS.Templates(full)
    prior_lead = {}
    for (c, wdk), q in G[(G.grp == "AEF")].assign(wdk=lambda d: np.where(d.c == "isha", d.wd, "all")).groupby(["c", "wdk"]):
        prior_lead[(c, wdk)] = float((q.d_on + q.c.map(lambda _: 0)).mean())
    R4 = []
    for lay, rec in rel.items():
        P = ev.prayer_times(rec.day)
        E = E_of(rec.day, rec.weekday)
        for p in ev.DAY_PRAYERS:
            c = cls(p, rec.weekday)
            f = fit_exit(rec.values, E[p], c, tm_all, rec.weekday)
            pr = prior_lead.get((c, rec.weekday if c == "isha" else "all"), prior_lead.get((c, "all"), np.nan))
            R4.append(dict(day=rec.day, wd=rec.weekday, prayer=p, c=c, adhan=P[p], fit=np.nan if f is None else f[0],
                           d_fit=np.nan if f is None else f[0] - P[p], prior=pr, n=0 if f is None else f[2],
                           usable=c in usable and f is not None))
    R4 = pd.DataFrame(R4)
    R4["dev"] = R4.d_fit - R4.prior
    rows = []
    for day, d in R4[R4.c != "jumuah"].groupby("day"):
        d = d.reset_index(drop=True)
        for k in range(len(d)):
            cur = d.iloc[k]
            if not np.isfinite(cur.d_fit):
                continue
            prev = d.iloc[:k]
            prev = prev[prev.usable & np.isfinite(prev.dev)]
            n = len(prev)
            w = 0.0 if (vc["tau2"] <= 0 or n == 0) else vc["tau2"] / (vc["tau2"] + vc["sig2"] / n)
            rows.append(dict(day=day, prayer=cur.prayer, measured=cur.d_fit, prior=cur.prior, n_prev=n, w=w,
                             upd=cur.prior + w * (prev.dev.mean() if n else 0.0),
                             upd_w1=cur.prior + (prev.dev.mean() if n else 0.0)))
    A4 = pd.DataFrame(rows)
    A4["e_prior"] = A4.measured - A4.prior
    A4["e_upd"] = A4.measured - A4.upd
    A4["e_upd_w1"] = A4.measured - A4.upd_w1
    say(R4.round(1).to_string(index=False))
    say("\nleave-one-out within the day (earlier usable exits only):")
    say(A4.round(1).to_string(index=False))
    q = A4[A4.n_prev > 0]
    say("   MAE where an earlier exit exists: " + ", ".join(f"{c[2:]} {q[c].abs().mean():.2f}" for c in ("e_prior", "e_upd", "e_upd_w1"))
        + f" (n = {len(q)})")
    pd.to_pickle(dict(X=X, G=G, Q=Q, vc=vc, NP=NP, VAL=VAL, usable=usable, R4=R4, A4=A4, prior_lead=prior_lead,
                      lag=lagt), PKL)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
