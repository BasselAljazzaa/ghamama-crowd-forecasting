"""
Round 19 diagnostics (no idea is accepted here; numbers guide which ideas to register):
  blend   forecast: ratio of w x v2_raw + (1 - w) x last value, per voting day, w = 0.5 .. 1.0 (v2 = 0.8), and by
          horizon band; hidden-future: AFR / HF3 blended with the reference recipe; missing: CDH's v2 share.
Usage: python methods/r19_diag.py blend -> reports/figures/round19_diag.txt (appended)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import r19_loop as L  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round19_diag.txt")


def blend(say):
    T = L.fc_tabs(keep_hold=False)
    ws = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    say("# forecast: ratio of clip(w v2_raw + (1-w) last value) per voting day (v2 = w 0.8)")
    for nm, q in T.items():
        for w in ws:
            q[f"w{w}"] = np.where(np.isfinite(q.v2_raw), np.clip(w * q.v2_raw + (1 - w) * q.b, 0, None), q.v2)
        say(f"  {nm}: " + "  ".join(f"w{w} {L.S.ratio(q, f'w{w}'):.4f}" for w in ws))
        hb = pd.cut(q.horizon, [0, 3, 6, 10, 15]).astype(str)
        for k, g in q.groupby(hb):
            say(f"     h{k}: " + "  ".join(f"w{w} {L.S.ratio(g, f'w{w}'):.4f}" for w in ws))
        g2 = q.unit.isin(["cam_A", "cam_E", "cam_F"])
        for nmg, g in (("AEF", q[g2]), ("rest", q[~g2])):
            say(f"     {nmg}: " + "  ".join(f"w{w} {L.S.ratio(g, f'w{w}'):.4f}" for w in ws))
    H = L.hf_tabs()
    say("# hidden-future: ratio of (1-a) x HF3 + a x reference recipe at now, all horizons")
    for nm, q in H.items():
        L.hf_cols(q)
        for a in (0.0, 0.1, 0.2, 0.3, 0.5):
            q[f"a{a}"] = np.where(np.isfinite(q.reference), (1 - a) * q.HF3 + a * q.reference, q.HF3)
        say(f"  {nm}: " + "  ".join(f"a{a} {L.S.ratio(q, f'a{a}'):.4f}" for a in (0.0, 0.1, 0.2, 0.3, 0.5)))
    M = L.miss_tabs()
    say("# missing: ratio of s x v2 + (1-s) x group where CDH mixes (v2 alone where CDH is v2 alone)")
    for nm, q in M.items():
        mix = np.abs(q.CDH - 0.5 * q.v2 - 0.5 * q.group) < 1e-6
        for s in (0.3, 0.5, 0.7, 0.85, 1.0):
            q[f"s{s}"] = np.where(mix, s * q.v2 + (1 - s) * q.group, q.CDH)
        say(f"  {nm}: " + "  ".join(f"s{s} {L.S.ratio(q, f's{s}'):.4f}" for s in (0.3, 0.5, 0.7, 0.85, 1.0))
            + f"  (rows mixing {mix.mean():.2f})")


def hidmix(say):
    """hidden: (1 - a) x H10 + a x reference (board recipe at the minute), per voting day and camera."""
    T = L.hidden_tabs()
    say("# hidden: ratio of (1-a) H10 + a ref_score, voting days (Sep 4 excluded)")
    for nm, q in T.items():
        q["H8"] = L.two_window_rescale(q, "LVWD", "LV")
        q["G10"] = np.exp(0.5 * np.log(q.LV.clip(0.1)) + 0.5 * np.log(q.H8.clip(0.1)))
        q["H10"] = L.smooth_blocks(q, "G10", 9)
        for a in (0.0, 0.1, 0.2, 0.3):
            q[f"a{a}"] = (1 - a) * q.H10 + a * q.ref_score
        say(f"  {nm}: " + "  ".join(f"a{a} {L.S.ratio(q, f'a{a}'):.4f}" for a in (0.0, 0.1, 0.2, 0.3)))
        for u, g in q.groupby("unit"):
            say(f"     {u}: " + "  ".join(f"a{a} {L.S.ratio(g, f'a{a}'):.4f}" for a in (0.0, 0.1, 0.2, 0.3)))


def missmix(say):
    """missing: (1 - a) x CDH + a x the straight line (reference), per voting bench."""
    M = L.miss_tabs()
    say("# missing: ratio of (1-a) CDH + a line")
    for nm, q in M.items():
        for a in (0.0, 0.1, 0.2, 0.3, -0.2):
            q[f"a{a}"] = np.clip((1 - a) * q.CDH + a * q.reference, 0, None)
        say(f"  {nm}: " + "  ".join(f"a{a} {L.S.ratio(q, f'a{a}'):.4f}" for a in (0.0, 0.1, 0.2, 0.3, -0.2)))


if __name__ == "__main__":
    lines = []
    say = C.say_to(lines)
    for s in sys.argv[1:]:
        globals()[s](say)
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
