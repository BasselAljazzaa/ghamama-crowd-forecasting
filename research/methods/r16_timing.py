"""
Round 16, task A1-A2 (reports/round_16_designs.md, 1.1-1.2): which exit timing each component carries, and how far it
is from the onsets observed on Sep 18 / 19.

  * observed onsets: round 15's A3 template fit on the whole released table (methods/r16_common.day_deltas)
  * training prior (leaders' mean delay per prayer class, Isha by weekday) = what the H6 correction bins and the
    weekday flag of v2 learned
  * v2's own templates: its time-of-day profiles (all days / Saturday / Friday, train.csv days, aligned at the adhan),
    put on the test day's clock; onset by the same 20% rule (r12_models.surges) on exp(profile) of A, E, F
  * LV-CL's Isha sources: the onsets of the days it pools at Isha (all weekdays)
Output: reports/figures/round16_timing.txt. Evaluation only.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r16_common as R  # noqa: E402
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import r12_models as M  # noqa: E402
from methods import r15_delays as D15  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round16_timing.txt")
LEAD = ("cam_A", "cam_E", "cam_F")


def v2_profiles():
    lib = R._v2lib()
    full, rel, _ = ev.load_data()
    recs = {n: lib.Rec(n, r.day, r.weekday, np.array(r.values, float)) for n, r in full.items()}
    lib.TRAIN_DAYS = list(ev.TRAIN_FULL_DAYS)
    return lib, lib.profiles(recs)


def main():
    lines = []
    say = C.say_to(lines)
    full, rel, _ = ev.load_data()
    say("# Round 16 task A1-A2: timing carried by each component vs the observed onsets (minutes after our adhan)")
    diag = []
    for lay, r in ev.LAYOUTS.items():
        R.day_deltas(rel[r], full, diag=diag)
    O = pd.DataFrame(diag)
    O["obs_delay"] = O.prior + O.delta
    say("\nobserved (A3 template fit, whole released table) vs training prior:")
    say(O[["day", "prayer", "onset", "obs_delay", "prior", "delta"]].round(1).to_string(index=False))
    pri = R.exit_priors(full)
    say("\ntraining priors (leaders' mean delay): " + ", ".join(f"{k[0]}/{k[1]} {v:.1f}" for k, v in sorted(pri.items())))
    X = D15.true_exits(full)
    G = D15.group_table(X)
    g = G[(G.grp == "AEF") & (G.prayer == "isha")][["day", "wd", "d_on"]]
    say("\nIsha onsets of the training days (leaders): " + ", ".join(f"{d} ({w}) {v:.1f}" for d, w, v in g.values))
    # v2 profiles
    lib, prof = v2_profiles()
    say("\nv2 profile templates on the test days' clocks (onset by the 20% rule on exp(profile), leaders A/E/F median):")
    rows = []
    for lay, r in ev.LAYOUTS.items():
        rec = rel[r]
        P = ev.prayer_times(rec.day)
        tp = np.clip(np.arange(1440) + lib.offset(rec.day), 0, 1439)
        for key in ("all", "Sat", "Fri"):
            Y = np.exp(prof[key][tp])
            for p in ("maghrib", "isha"):
                ons = []
                for u in LEAD:
                    j = ev.UI[u]
                    s = M.surges(Y, rec.day, rec.weekday, j, ("r16prof", r, key, u))
                    for (E, on, tpk, hi) in s:
                        if abs(E - (P[p] + 30)) < 25:
                            ons.append(on - P[p])
                rows.append(dict(day=rec.day, profile=key, prayer=p, onset_delay=np.median(ons) if ons else np.nan))
    PR = pd.DataFrame(rows)
    say(PR.pivot_table(index=["day", "prayer"], columns="profile", values="onset_delay").round(1).to_string())
    pd.to_pickle(dict(O=O, PR=PR, pri=pri), os.path.join(ev.CACHE_DIR, "r16_timing.pkl"))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
