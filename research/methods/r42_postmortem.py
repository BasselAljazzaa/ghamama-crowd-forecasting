"""
Round 42 section 1: post-mortem of the Friday forecast gain (A/E/F after Asr / Maghrib), and why the benches were blind.
  1.1  real Friday cycles 15:55 (Asr + 12) and 18:33 (Maghrib + 10), and the Saturday ones: released minutes before `now`,
       the next released block, v2 / F1 (noIsha) / g15 / g-opt (x3), and the BCT-implied truth v2 x exp(theta m1)
       (theta posterior of methods/r42_bct.py); the training days at the same minute relative to the adhan, full truth.
       Numbers: pre-now slopes (3 / 5 min), prayer dip, level vs last week, A/E/F shares, next-block level / level at now.
  1.2  phase mix (minutes after the adhan of the target minute) of the real forecast rows vs each bench; benches
       re-weighted to the real mix (prayer x 10-min bin), then r32 / r36 / r39 / noIsha / g15 re-scored vs the board.
    python methods/r42_postmortem.py -> reports/figures/round42_postmortem.txt, round42_cycles_fri.png, round42_cycles_sat.png
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import flow_f1 as F1M  # noqa: E402

FIG = os.path.join(ev.ROOT, "reports", "figures")
OUT = os.path.join(ev.CACHE_DIR, "r42")
AEF = ["cam_A", "cam_E"]   # A+E: complete on every day compared (F has a 120-min gap on Sep 11; week 1 has no afternoon)
C = dict(train1="#2a78d6", train2="#1baf7a", v2="#52514e", f1="#eda100", g15="#eb6834", gopt="#e34948", bct="#6250d6",
         test="#0b0b0b")
PR = ("fajr", "dhuhr", "asr", "maghrib", "isha")


def merged(full, keys):
    V = np.full((1440, len(ev.UNITS)), np.nan)
    for k in keys:
        W = full[k].values
        V = np.where(np.isfinite(V), V, W)
    return V


def aef(V):
    X = V[:, [ev.UI[c] for c in AEF]]
    return np.where(np.isfinite(X).all(1), X.sum(1), np.nan)


def since_adhan(day, t):
    P = ev.prayer_times(day)
    best = None
    for p in PR:
        d = t - P[p]
        if d >= -45 and (best is None or d < best[1]):
            best = (p, d)
    return best if best else ("none", np.nan)


def lmean(x, a, b):
    w = x[max(0, a):b + 1]
    w = w[np.isfinite(w)]
    return float(w.mean()) if len(w) else np.nan


def main():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    full, rel, holes = ev.load_data()
    R = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r41", "real_rows.pkl"))
    bct = pd.read_pickle(os.path.join(OUT, "bct.pkl"))
    th = bct["theta_NI"]
    thm, thlo, thhi = float(th.mean()), float(np.percentile(th, 10)), float(np.percentile(th, 90))
    R["g30"] = R.v2 * np.exp(3.0 * np.log(R.g15 / R.v2) / 1.5)
    days = {"Fri": dict(test=("2026-09-18", rel["20260918_1100"].values),
                        train=[("2026-09-04", merged(full, ["20260904_1105"])), ("2026-09-11", merged(full, ["20260911_1100"]))]),
            "Sat": dict(test=("2026-09-19", rel["20260919_1100"].values),
                        train=[("2026-09-05", merged(full, ["20260905_0426", "20260905_1124", "20260905_1900"])),
                               ("2026-09-12", merged(full, ["20260912_1100"]))])}
    say("# Round 42 section 1: post-mortem (methods/r42_postmortem.py)")
    say(f"  BCT theta (NI class, refit with I-M denominators): mean {thm:+.2f}, 80% [{thlo:+.2f}, {thhi:+.2f}]")
    rows = []
    for wd, D in days.items():
        tday, TV = D["test"]
        r = R[(R.day == tday) & R.unit.isin(AEF)]
        nows = sorted(int(n) for n in r[(r.cls == "NI")].now_minute_of_day.unique())
        D["train"] = [x for x in D["train"] if x[0] in ("2026-09-11", "2026-09-12")]
        P = ev.prayer_times(tday)
        cyc = [(n, *since_adhan(tday, n)) for n in nows]
        cyc = [c for c in cyc if c[1] in ("asr", "maghrib")]
        fig, axes = plt.subplots(len(cyc), 1, figsize=(9, 3.6 * len(cyc)), squeeze=False)
        for ax, (now, pname, off) in zip(axes[:, 0], cyc):
            a0 = P[pname]
            x = np.arange(-45, 75)
            ta = np.round(a0 + x).astype(int)
            yt = aef(TV)[ta]
            q = r[r.now_minute_of_day == now].groupby("minute_of_day")[["v2", "ni", "g15", "g30"]].sum()
            rr = r[r.now_minute_of_day == now]
            imp = {}
            for nm, tt in (("mean", thm), ("lo", thlo), ("hi", thhi)):
                imp[nm] = (rr.v2 * np.exp(tt * rr.m1)).groupby(rr.minute_of_day).sum()
            xm = q.index.values - a0
            ax.fill_between(xm, imp["hi"].values, imp["lo"].values, color=C["bct"], alpha=0.15, lw=0, label="BCT truth, 80%")
            ax.plot(xm, imp["mean"].values, color=C["bct"], lw=2, ls="--", label=f"BCT truth (theta {thm:.1f})")
            for col, nm in (("v2", "v2"), ("ni", "F1 (noIsha)"), ("g15", "g15"), ("g30", "g-opt x3")):
                ax.plot(xm, q[col].values, color=C[{"v2": "v2", "ni": "f1", "g15": "g15", "g30": "gopt"}[col]], lw=2, label=nm)
            ax.plot(x, yt, color=C["test"], lw=2, marker="o", ms=2.5, label=f"{tday} released")
            out = dict(day=tday, wd=wd, now=now, prayer=pname, off=round(now - a0, 1))
            A = aef(TV)
            out["L0"] = lmean(A, now - 2, now)
            out["s3"] = np.log(lmean(A, now - 2, now) / lmean(A, now - 5, now - 3))
            out["s5"] = np.log(lmean(A, now - 2, now) / lmean(A, now - 7, now - 5))
            out["dip"] = np.nanmin(A[int(a0):int(a0) + 12]) / lmean(A, int(a0) - 20, int(a0) - 10)
            nb = np.flatnonzero(np.isfinite(A[now + 16:now + 90]))
            out["nb_off"] = int(nb[0] + 16) if len(nb) else np.nan
            out["nb_ratio"] = lmean(A, now + out["nb_off"], now + out["nb_off"] + 4) / out["L0"] if len(nb) else np.nan
            out["impl15"] = float(imp["mean"].sum() / q.v2.sum())
            out["g15_15"], out["v2_15"] = float(q.g15.sum()), float(q.v2.sum())
            out["v2win"] = float(q.v2.mean() / out["L0"])
            out["implwin"] = float(imp["mean"].mean() / out["L0"])
            out["g15win"] = float(q.g15.mean() / out["L0"])
            sh = TV[now, [ev.UI[c] for c in AEF]]
            out["shares"] = "/".join(f"{v / np.nansum(sh):.2f}" for v in sh)
            for i, (dname, TVt) in enumerate(D["train"]):
                at = ev.prayer_times(dname)[pname]
                At = aef(TVt)
                ax.plot(x, At[np.round(at + x).astype(int)], color=C[f"train{i + 1}"], lw=1.5, alpha=0.9, label=f"{dname} (truth)")
                nt = int(round(at + (now - a0)))
                o = dict(day=dname, wd=wd, now=nt, prayer=pname, off=round(nt - at, 1), L0=lmean(At, nt - 2, nt))
                o["s3"] = np.log(lmean(At, nt - 2, nt) / lmean(At, nt - 5, nt - 3))
                o["s5"] = np.log(lmean(At, nt - 2, nt) / lmean(At, nt - 7, nt - 5))
                o["dip"] = np.nanmin(At[int(at):int(at) + 12]) / lmean(At, int(at) - 20, int(at) - 10)
                o["drop15"] = lmean(At, nt + 1, nt + 15) / o["L0"]
                o["nb_off"] = out["nb_off"]
                o["nb_ratio"] = lmean(At, nt + out["nb_off"], nt + out["nb_off"] + 4) / o["L0"]
                sh = TVt[nt, [ev.UI[c] for c in AEF]]
                o["shares"] = "/".join(f"{v / np.nansum(sh):.2f}" for v in sh)
                o["vs_test_L0"] = out["L0"] / o["L0"]
                rows.append(o)
            rows.append(out)
            ax.axvline(now - a0, color="#52514e", lw=1, ls=":")
            ax.axvline(0, color="#c3c2b7", lw=1)
            ax.set_title(f"{tday} {wd}: A+E around {pname} (now = adhan {now - a0:+.0f} min, {now // 60:02d}:{now % 60:02d})",
                         fontsize=10, loc="left")
            ax.set_xlabel("minutes from the adhan")
            ax.set_ylabel("people (A+E)")
            ax.grid(alpha=0.25, lw=0.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"round42_cycles_{wd.lower()}.png"), dpi=130)
        plt.close(fig)
    T = pd.DataFrame(rows)
    say("\n## 1.1 A+E+F at the real after-prayer cycles and at the same minute (relative to the adhan) of the training days")
    say("  (A+E: the cameras complete on every compared day; only week 2 covers the afternoon)")
    say("  L0 = mean of the last 3 minutes; s3 / s5 = log move over the last 3 / 5 minutes; dip = minimum in adhan..+12 / mean in")
    say("  adhan-20..-10; drop15 = truth mean over now+1..+15 / L0 (training only); nb = first released minute after the window")
    say("  (offset from now) and the level there / L0; impl15 = BCT-implied truth / v2 over the window; v2win / g15win / implwin = window mean / L0 (test days)")
    pd.set_option("display.width", 250)
    say(T[["day", "wd", "prayer", "now", "off", "L0", "s3", "s5", "dip", "drop15", "nb_off", "nb_ratio", "impl15", "v2win", "g15win", "implwin", "shares",
           "vs_test_L0"]].round(3).to_string(index=False))
    # ---- 1.2 phase mix and re-weighting
    say("\n## 1.2 Phase mix: share of forecast rows (cameras A-H) by prayer and minutes after its adhan (target minute)")
    real = R[(R.day == "2026-09-18")].copy()
    real["pb"] = [since_adhan(d, t) for d, t in zip(real.day, real.minute_of_day)]
    real["key"] = [f"{p}:{int(np.floor(o / 10) * 10) if np.isfinite(o) else 'na'}" for p, o in real.pb]
    rk = real.key.value_counts(normalize=True)
    say("  real Friday: " + ", ".join(f"{k} {v:.2f}" for k, v in rk.sort_values(ascending=False).head(14).items()))
    board = {"crowd": ("v2", 4 * (0.726 - 0.724)), "bridge": ("v2", 4 * (0.746 - 0.724)), "F1": ("v2", 4 * (0.714 - 0.724)),
             "noIsha": ("F1", 4 * (0.711 - 0.714)), "g15": ("noIsha", 4 * (0.706 - 0.711))}
    res = []
    for b in ("J", "T", "TL", "TW", "TWX"):
        q = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r41", f"bench_{b}.pkl"))
        q = q[q.weekday.astype(str).str.startswith("Fri")].copy()
        if not len(q):
            continue
        q["g15"] = q.v2 * np.exp(1.5 * np.log(np.clip(q.noIsha, 1e-6, None) / q.v2))
        pb = [since_adhan(str(d), int(t)) for d, t in zip(q.day, q.t)]
        q["key"] = [f"{p}:{int(np.floor(o / 10) * 10) if np.isfinite(o) else 'na'}" for p, o in pb]
        bk = q.key.value_counts(normalize=True)
        cover = float(rk[rk.index.isin(bk.index)].sum())
        w = q.key.map(lambda k: rk.get(k, 0.0) / bk[k]).values
        line = f"  {b:4s} (Friday rows {len(q)}; real mix covered {cover:.2f}): "
        out = dict(bench=b, cover=cover)
        for col, (base, bd) in board.items():
            if col not in q:
                continue
            e1, e0, er = np.abs(q[col] - q.y), np.abs(q[base] - q.y), np.abs(q.ref_score - q.y)
            raw = float((e1 - e0).sum() / er.sum())
            rw = float(((e1 - e0) * w).sum() / (er * w).sum())
            out[col + "_raw"], out[col + "_rw"] = raw, rw
            line += f"{col} raw {raw:+.3f} rw {rw:+.3f} (board {bd:+.3f}); "
        res.append(out)
        say(line)
        say("        bench mix: " + ", ".join(f"{k} {v:.2f}" for k, v in bk.sort_values(ascending=False).head(8).items()))
    res = pd.DataFrame(res)
    for kind in ("raw", "rw"):
        sg = []
        for _, x in res.iterrows():
            n = sum(int(np.sign(x[f"{c}_{kind}"]) == np.sign(bd)) for c, (_, bd) in board.items() if f"{c}_{kind}" in x and np.isfinite(x[f"{c}_{kind}"]))
            sg.append(f"{x.bench} {n}/5")
        say(f"  sign agreement with the board ({kind}): " + ", ".join(sg))
    T.to_pickle(os.path.join(OUT, "postmortem.pkl"))
    res.to_pickle(os.path.join(OUT, "reweight.pkl"))
    open(os.path.join(FIG, "round42_postmortem.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
