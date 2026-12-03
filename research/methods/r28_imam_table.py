"""Round 28, task C table: imam-aware timing (methods/r28_imam.py, r28_imam2.py). Output: reports/figures/round28_imam.txt"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

D = os.path.join(ev.CACHE_DIR, "r28", "imam")
OUT = os.path.join(ev.ROOT, "reports", "figures", "round28_imam.txt")


def ratio(g, c):
    return float((g[c] - g.y).abs().sum() / (g.ref_score - g.y).abs().sum())


def boot(q, col, base, key, n=2000, seed=28):
    rng = np.random.default_rng(seed)
    E = q[key].unique()
    idx = {e: np.flatnonzero(q[key].values == e) for e in E}
    x = ratio(q, col) - ratio(q, base)
    bs = [ratio(s, col) - ratio(s, base) for s in
          (q.iloc[np.concatenate([idx[e] for e in rng.choice(E, len(E))])] for _ in range(n))]
    return x, np.quantile(bs, .05), np.quantile(bs, .95)


def ev_key(q):
    """event = one released block / `now` cycle of the day, pooled over the replicas (jitters, m positions)."""
    if "cycle" in q and q.cycle.notna().all():
        return q.day + "|" + q.cycle.astype(int).astype(str)
    return q.day + "|" + (q.minute_of_day // 30).astype(str)


def main():
    lines = []
    say = lines.append
    M = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(D, "TL_*.pkl")) + glob.glob(os.path.join(D, "J_*.pkl")))],
                  ignore_index=True)
    S = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(D, "sup_*.pkl")))], ignore_index=True)
    M = M.merge(S[S.kind.isin(ev.FORWARD_KINDS)][["id", "bench", "a_isha"]], on=["id", "bench"], how="left")
    M = M[M.ref_score > 0]
    say("# Round 28 task C: imam-aware exit timing, Saturday only. Change of the kind ratio vs v2 (negative = better); "
        "[90% interval over released blocks / `now` cycles, replicas pooled]")
    say("# a = predict-only clock shift (all prayers), a_isha = Isha only, b = training days aligned on their own delays + target "
        "on the imam-expected one, aw / bw = a / b only inside exit windows")
    for (bn, day, kind), q in M.groupby(["bench", "day", "kind"]):
        q = q.reset_index(drop=True)
        q["ek"] = ev_key(q)
        units = sorted(q.unit.unique())
        say(f"\n## {bn} {day} {kind} ({','.join(u[-1] for u in units)}): n {len(q)}, events {q.ek.nunique()}, v2 {ratio(q, 'v2'):.3f}, "
            f"exit-window rows {q.exitwin.mean():.0%}")
        for c in ("a", "a_isha", "b", "aw", "bw"):
            if c not in q or q[c].isna().any():
                continue
            x, lo, hi = boot(q, c, "v2", "ek")
            w = q[q.exitwin]
            say(f"   {c:7s} {x:+.3f} [{lo:+.3f},{hi:+.3f}]  exit rows {ratio(w, c) - ratio(w, 'v2'):+.3f}" if len(w) else f"   {c:7s} {x:+.3f}")
        if kind == "forecast":
            P = ev.prayer_times(day)
            for p in ("dhuhr", "asr", "maghrib", "isha"):
                g = q[(q.now_minute_of_day >= P[p] - 10) & (q.now_minute_of_day <= P[p] + 60)]
                if len(g):
                    say(f"      cycles with now in {p} -10..+60 (n {len(g)}): " + "  ".join(
                        f"{c} {ratio(g, c) - ratio(g, 'v2'):+.3f}" for c in ("a", "a_isha", "b") if c in g and g[c].notna().all()))
    say("\n## Shifts used (minutes; target day): " + "; ".join(sorted({f"{b} {d}: all {s}" for b, d, s in
                                                                         S[["bench", "day", "shift_all"]].drop_duplicates().itertuples(index=False)})))
    Hh = S[(S.kind == "hidden") & S.h_base.notna()].copy()
    Hh = Hh[Hh.ref_score > 0]
    say("\n## Hidden (pick 1's pipeline H6 + LV-CL under the shifted clock), change vs the same pipeline unshifted")
    for (bn, day), q in Hh.groupby(["bench", "day"]):
        q = q.reset_index(drop=True)
        q["ek"] = ev_key(q)
        s = f"   {bn} {day} ({','.join(sorted(u[-1] for u in q.unit.unique()))}) n {len(q)} base {ratio(q, 'h_base'):.3f}"
        for c in ("h_all", "h_isha"):
            x, lo, hi = boot(q, c, "h_base", "ek")
            s += f" | {c} {x:+.3f} [{lo:+.3f},{hi:+.3f}]"
        s += " | v2 alone: all " + f"{ratio(q, 'h_all_v2') - ratio(q, 'h_base_v2'):+.3f}"
        say(s)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
