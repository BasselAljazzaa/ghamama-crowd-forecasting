"""
Round 41, section 2: which bench predicts the board? Calibration on the Friday forecast changes with a board verdict.
Changes (board delta = Friday forecast ratio change = 4 x score change; board scores are 3-decimal, so +-0.002 on the ratio):
  ref1307  probe_r29_fri_ref1307 : the 13:07 Jumu'ah cycle at the last value instead of v2      board +0.180
  crowd    sub_r32_fri_crowd     : A/E/F forecast = last x exp(0.5 m + 0.5 mbar), m = log(v2/last) board +0.008
  bridge   sub_r36_fri_a         : (a) shaped bridge blended with v2 (w per horizon, J)            board +0.088
  F1       sub_r39_fri_flow      : v2 x exp(g S3), A/E/F after phase, 13:07 kept                   board -0.040
  noIsha   sub_r40_fri_flow_noisha vs sub_r39_fri_flow: F1's Isha cycles back at v2                board -0.012
  (sub_r29_fri_jum, the Jumu'ah clock shift, needs a v2 refit with a shifted clock; its round-29 bench numbers are quoted
   in the report: TL exit-peak cycle -0.585, J -0.002, board +0.016. Round 12b COMB had another base and old references.)
Each change is applied on every bench's FRIDAY days (J: Fri 4 + Fri 11 pooled, out of fold where something is fitted;
T / TL / TW / TWX: Fri 18) on the same rows as on the real file (13:07-like = Jumu'ah after-phase rows only where the real
file changed them). Two bench readings per change:
  raw       the bench's own Friday forecast ratio change
  transfer  sum over prayer classes of (real |change| of the class) x (bench efficiency dE/|chg| of that class) / real
            denominator (20,588, round 40), i.e. the bench's per-class efficiency carried to the real file's changes
Proxy = the expectation logged before the upload (round 32-40 methods). Output reports/figures/round41_calib.txt,
cache/r41/calib.pkl.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r39_eval as EV  # noqa: E402
from methods import r39_model as MD  # noqa: E402
from methods import r39_flow as FL  # noqa: E402
from methods import r40_eval as E40  # noqa: E402
from methods import r36_bridge as BR  # noqa: E402
from methods import flow_f1 as F1M  # noqa: E402

OUT = os.path.join(ev.CACHE_DIR, "r41")
FIG = os.path.join(ev.ROOT, "reports", "figures")
FRI_DAYS = {"J": ("2026-09-04", "2026-09-11"), "T": ("2026-09-18",), "TL": ("2026-09-18",), "TW": ("2026-09-18",),
            "TWX": ("2026-09-18",)}
BOARD = {"ref1307": 0.180, "crowd": 0.008, "bridge": 0.088, "F1": -0.040, "noIsha": -0.012}
PROXY = {"ref1307": (0.745 + 0.770) / 2 - 0.724, "crowd": 0.722 - 0.724, "bridge": 0.717 - 0.724, "F1": 0.7245 - 0.724,
         "noIsha": 0.7094 - 0.714}            # score changes logged before upload (ref1307: the logged 0.745-0.770 band)
REAL = {"ref1307": ("probe_r29_fri_ref1307.csv", "sub_r22_fri_miss.csv"), "crowd": ("sub_r32_fri_crowd.csv", "sub_r22_fri_miss.csv"),
        "bridge": ("sub_r36_fri_a.csv", "sub_r22_fri_miss.csv"), "F1": ("sub_r39_fri_flow.csv", "sub_r22_fri_miss.csv"),
        "noIsha": ("sub_r40_fri_flow_noisha.csv", "sub_r39_fri_flow.csv")}
DEN_REAL = 20588.0


def load_benches():
    B = E40.load()                                   # J, T, TL, TW with S = S3, rc, isha_now, jum
    q = MD.prep(pd.read_pickle(os.path.join(OUT, "feat_TWX.pkl")), {"AEF": 3, "DH": 3, "BG": 3, "C": 3})
    q = q[q.kind == "forecast"].reset_index(drop=True)
    q["jum"] = EV.jum(q)
    q["rc"] = [E40.rclass(d, w, t) for d, w, t in zip(q.day, q.weekday, q.t)]
    q["isha_now"] = [F1M.is_isha_now(d, n) for d, n in zip(q.day, q.now)]
    B["TWX"] = q
    return B


def bridge_col(B):
    """S (shaped bridge) per bench row; J from round 36's cache, others computed on the bench views."""
    import glob
    full, released, holes = ev.load_data()
    M = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(ev.CACHE_DIR, "r36", "j", "J_*.pkl")))], ignore_index=True)
    M = M[M.kind == "forecast"][["target", "id", "S"]].rename(columns={"target": "view", "S": "S_br"}).drop_duplicates(["view", "id"])
    B["J"] = B["J"].merge(M, on=["view", "id"], how="left")
    for b in ("T", "TL", "TW", "TWX"):
        q = B[b]
        if b == "TWX":
            from methods import r41_twx as TX
            views = {f.targets[0].view.name: f.targets[0].view for f in TX.folds()}
        else:
            _, views = FL.load_bench(b)
        S = np.full(len(q), np.nan)
        for vn, g in q.groupby("view"):
            v = views[vn]
            src = list(full.values()) + [r for n, r in released.items() if r.day != v.day]
            h = g.rename(columns={"t": "minute_of_day", "now": "now_minute_of_day"})
            S[g.index.values] = BR.bridge_rows(v, h, src)["S"].values.astype(float)
        q["S_br"] = S
    return B


def apply_changes(B):
    gall = E40.to_cam_gains(EV.res_fit(B["J"], False))
    J = B["J"]
    Jv = J.copy()
    # out-of-fold F1 gains on J (leave one day out)
    J["f1"] = np.nan
    for d in sorted(J.day.unique()):
        te = J.day == d
        g = E40.to_cam_gains(EV.res_fit(J[~te], False))
        J.loc[te, "f1"] = E40.pred(J[te], g)
    wall = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r36", "w_forecast.pkl"))
    for b, q in B.items():
        if b != "J":
            q["f1"] = E40.pred(q, gall)
        aef = q.unit.isin(F1M.UP).values
        # F1 (13:07-like rows kept at v2)
        q["F1"] = np.where(q.jum.values, q.v2.values, q.f1.values)
        q["noIsha"] = np.where(q.isha_now.values, q.v2.values, q.F1.values)
        # ref1307: last value on the Jumu'ah after-phase rows
        q["ref1307"] = np.where(q.jum.values, q.ref_score.values, q.v2.values)
        # crowd (r32 B2), A/E/F rows, every phase incl. Jumu'ah
        last = np.clip(q.ref_score.values.astype(float), 0.5, None)
        m = np.log(np.clip(q.v2.values, 0.5, None)) - np.log(last)
        mm = pd.Series(np.where(aef, m, np.nan)).groupby([q.view.values, q.now.values, q.h.values]).transform("mean").values
        q["crowd"] = np.where(aef & np.isfinite(mm), last * np.exp(0.5 * m + 0.5 * mm), q.v2.values)
        # bridge (r36), all cameras, 13:07-like rows kept
        if b == "J":
            ws = {}
            out = np.full(len(q), np.nan)
            for d in sorted(q.day.unique()):
                te = (q.day == d).values
                tr = q[~te & q.S_br.notna().values].rename(columns={"h": "horizon"}).assign(S=lambda x: x.S_br)
                w = BR.learn_w(tr, "S")
                Fte = q[te].rename(columns={"h": "horizon"}).assign(S=lambda x: x.S_br)
                out[te] = BR.apply_w(Fte, w, "S")
            br = out
        else:
            br = BR.apply_w(q.rename(columns={"h": "horizon"}).assign(S=lambda x: x.S_br), wall, "S")
        q["bridge"] = np.where(q.jum.values, q.v2.values, br)
    return B


def bench_delta(q, days, new, base):
    r = q[q.day.isin(days)]
    den = (r.ref_score - r.y).abs().sum()
    return float(((r[new] - r.y).abs().sum() - (r[base] - r.y).abs().sum()) / den)


def real_changes():
    full, released, holes = ev.load_data()
    h = holes[(holes.recording == ev.LAYOUTS["Fri"]) & (holes.kind == "forecast")].set_index("id")
    out = {}
    for k, (f, b) in REAL.items():
        s = pd.read_csv(os.path.join(ev.ROOT, "submissions", f)).set_index("id").people
        s0 = pd.read_csv(os.path.join(ev.ROOT, "submissions", b)).set_index("id").people
        ids = h.index
        a = (s.reindex(ids) - s0.reindex(ids)).abs()
        a = a[a > 1e-6]
        rc = [E40.rclass("2026-09-18", "Fri", int(t)) for t in h.loc[a.index, "minute_of_day"]]
        out[k] = pd.Series(a.values).groupby(rc).sum()
    return out


def transfer(q, days, new, base, real_a):
    r = q[q.day.isin(days)]
    r = r.assign(chg=(r[new] - r[base]).abs(), dE=(r[new] - r.y).abs() - (r[base] - r.y).abs())
    c = r[r.chg > 1e-9].groupby("rc")[["chg", "dE"]].sum()
    tot = c.dE.sum() / c.chg.sum() if len(c) and c.chg.sum() > 0 else np.nan
    v, miss = 0.0, 0.0
    for cl, a in real_a.items():
        e = c.dE[cl] / c.chg[cl] if cl in c.index and c.chg[cl] > 0 else tot
        if cl not in c.index:
            miss += a
        v += a * (e if np.isfinite(e) else 0.0)
    return v / DEN_REAL, miss / real_a.sum()


def main():
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    B = load_benches()
    B = bridge_col(B)
    B = apply_changes(B)
    RA = real_changes()
    say("# Round 41 section 2: bench calibration against the board (Friday forecast ratio changes; negative = better)")
    say("  real |change| per class (people): " + " | ".join(f"{k}: " + ", ".join(f"{c} {v:.0f}" for c, v in a.items()) for k, a in RA.items()))
    rows = []
    for k in BOARD:
        base = "F1" if k == "noIsha" else "v2"
        r = dict(change=k, board=BOARD[k], proxy=4 * PROXY[k])
        for b, q in B.items():
            r[b] = bench_delta(q, FRI_DAYS[b], k, base)
            r[b + "_tr"], r[b + "_miss"] = transfer(q, FRI_DAYS[b], k, base, RA[k])
        rows.append(r)
    T = pd.DataFrame(rows).set_index("change")
    benches = list(B)
    T["avg"] = T[benches].mean(1)
    T["avg_tr"] = T[[b + "_tr" for b in benches]].mean(1)
    say("\n## Bench deltas per change (raw = bench Friday ratio change; _tr = transfer to the real cycles)")
    cols = ["board", "proxy"] + benches + ["avg"] + [b + "_tr" for b in benches] + ["avg_tr"]
    say(T[cols].to_string(float_format=lambda x: f"{x:+.4f}"))
    say("  share of the real change in classes the bench lacks (transfer used the bench's pooled efficiency there): "
        + " | ".join(f"{k}: " + " ".join(f"{b} {T.loc[k, b + '_miss']:.2f}" for b in benches) for k in T.index))
    say("\n## Record per bench: sign agreement, slope and correlation of bench delta against the board delta")
    rec = []
    for c in ["proxy"] + benches + ["avg"] + [b + "_tr" for b in benches] + ["avg_tr"]:
        for sub, idx in (("all 5", list(T.index)), ("without ref1307", [i for i in T.index if i != "ref1307"])):
            x, y = T.loc[idx, c].values, T.loc[idx, "board"].values
            ok = np.isfinite(x)
            x, y = x[ok], y[ok]
            sign = float(np.mean(np.sign(x) == np.sign(y)))
            slope = float(np.polyfit(x, y, 1)[0]) if len(x) > 2 and np.std(x) > 0 else np.nan     # board = a + slope x bench
            cor = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 else np.nan
            resid = y - (np.polyfit(x, y, 1)[0] * x + np.polyfit(x, y, 1)[1]) if len(x) > 2 and np.std(x) > 0 else np.full(len(x), np.nan)
            rec.append(dict(bench=c, set=sub, n=len(x), sign=sign, slope=slope, corr=cor, resid_sd=float(np.std(resid, ddof=2)) if len(x) > 2 else np.nan))
    R = pd.DataFrame(rec)
    say(R.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    pd.to_pickle(dict(T=T, R=R, RA=RA), os.path.join(OUT, "calib.pkl"))
    for b, q in B.items():
        q.to_pickle(os.path.join(OUT, f"bench_{b}.pkl"))
    open(os.path.join(FIG, "round41_calib.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
