"""
Round 19 idea H1 (construction only, no scoring): camera G's Friday level from its own Saturday growth, the recipe
that gave Friday B x0.9274 in round 5 (methods/growth.py; reports/round_05_report.md section 5):
    expected Friday log growth of u (Fri 18 vs Fri 11) = own Saturday log growth (Sat 19 vs Sat 12) - gap
    gap = median over A, C, E, F, H of (Saturday log growth - Friday log growth)
    level-matched factor f = exp(expected growth - growth of the CURRENT prediction vs u on Fri 11)
Growths: median of 5-minute-smoothed ratios on prayer-aligned matched minutes (growth.log_growth).
The current prediction's growth is measured the same way, with the prediction as the 'later day' at the Friday
hidden minutes. Also per window (Jumu'ah W-D = Dhuhr -90..+90, and the rest).
Reads: released Fri 18 / Sat 19, train.csv; hidden holes may use the whole released table.
Usage: python methods/r19_growth.py -> reports/figures/round19_growth.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import growth as G  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round19_growth.txt")
SAFE = os.path.join(ev.ROOT, "submissions", "sub_r14_fri_jumua.csv")


def pred_grid(rec, unit, s):
    full, rel, h = ev.load_data()
    q = h[(h.recording == rec) & (h.kind == "hidden") & (h.unit == unit)]
    V = np.full((1440, len(ev.UNITS)), np.nan)
    V[q.minute_of_day.values.astype(int), ev.UI[unit]] = s.reindex(q.id).values
    return V


def window_mask(day, lo=-90, hi=90):
    dh = ev.prayer_times(day)["dhuhr"]
    t = np.arange(1440)
    return (t >= dh + lo) & (t < dh + hi)


def growth_parts(day_x, Vx, day_h, Vh, cam, mask=None):
    X = Vx.copy()
    if mask is not None:
        X[~mask] = np.nan
    return G.log_growth(X, day_x, Vh, day_h, cam)


def factors(pred: pd.Series, say=print, cams=("cam_B", "cam_G")):
    full, rel, h = ev.load_data()
    hist = G.day_grid(full.values())
    Vf, Vs = rel[C.FRI].values, rel[C.SAT].values
    H11, H12 = hist["2026-09-11"][1], hist["2026-09-12"][1]
    out = {}
    for wname, mF, mS in (("day", None, None),
                          ("W-D", window_mask("2026-09-18"), window_mask("2026-09-19")),
                          ("outside W-D", ~window_mask("2026-09-18"), ~window_mask("2026-09-19"))):
        diffs = []
        for c in G.GAP_CAMS:
            gs = growth_parts("2026-09-19", Vs, "2026-09-12", H12, c, mS)[0]
            gf = growth_parts("2026-09-18", Vf, "2026-09-11", H11, c, mF)[0]
            diffs.append(gs - gf)
        gap = float(np.median(diffs))
        for u in cams:
            gsu, n_s = growth_parts("2026-09-19", Vs, "2026-09-12", H12, u, mS)
            rule = gsu - gap
            Vp = pred_grid(C.FRI, u, pred)
            gp, n_p = growth_parts("2026-09-18", Vp, "2026-09-11", H11, u, mF)
            f = float(np.exp(rule - gp))
            out[(wname, u)] = dict(gap=gap, sat_growth=gsu, rule=rule, pred_growth=gp, factor=f, n_sat=n_s, n_pred=n_p)
            say(f"  {wname:12s} {u}: Sat19/Sat12 {np.expm1(gsu):+.1%} (n {n_s}), gap(Sat-Fri) {gap:+.3f} -> rule Fri growth "
                f"{np.expm1(rule):+.1%}; current prediction's Fri18/Fri11 growth {np.expm1(gp):+.1%} (n {n_p}) -> level-matched "
                f"factor {f:.4f}")
    return out


def blocks_of(V):
    ok = np.isfinite(V[:, :8]).any(1)
    m = np.flatnonzero(ok)
    br = np.flatnonzero(np.diff(m) > 1)
    return list(zip(np.r_[m[0], m[br + 1]], np.r_[m[br], m[-1]]))


def boot_factor(pred: pd.Series, u: str, n=2000, seed=0):
    """90% interval of the day-level factor: Saturday 19's released blocks resampled (they set u's Saturday growth
    and the Saturday side of the gap); the Friday side and the prediction's growth held fixed."""
    full, rel, h = ev.load_data()
    hist = G.day_grid(full.values())
    Vf, Vs = rel[C.FRI].values, rel[C.SAT].values
    H11, H12 = hist["2026-09-11"][1], hist["2026-09-12"][1]
    gf = {c: G.log_growth(Vf, "2026-09-18", H11, "2026-09-11", c)[0] for c in G.GAP_CAMS}
    gp = G.log_growth(pred_grid(C.FRI, u, pred), "2026-09-18", H11, "2026-09-11", u)[0]
    mt = {c: G.matched(Vs, "2026-09-19", H12, "2026-09-12", c) for c in G.GAP_CAMS + (u,)}
    bl = blocks_of(Vs)
    bid = {c: np.searchsorted([b[0] for b in bl], t, side="right") - 1 for c, (t, r) in mt.items()}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(bl), len(bl))
        cnt = np.bincount(pick, minlength=len(bl))
        g = {}
        for c, (t, r) in mt.items():
            w = cnt[bid[c]]
            rr = np.repeat(r, w)
            g[c] = float(np.log(np.median(rr))) if len(rr) else np.nan
        gap = np.nanmedian([g[c] - gf[c] for c in G.GAP_CAMS])
        out.append(np.exp(g[u] - gap - gp))
    return np.percentile(out, [5, 50, 95])


def pseudo_hidden(say):
    """Each visible camera c (A, C, E, F, H) treated as hidden on Friday 18: its Fri 18 / Fri 11 log growth predicted by
    its own Sat 19 / Sat 12 growth minus the median gap of the other four, per window and for the whole day."""
    full, rel, h = ev.load_data()
    hist = G.day_grid(full.values())
    Vf, Vs = rel[C.FRI].values, rel[C.SAT].values
    H11, H12 = hist["2026-09-11"][1], hist["2026-09-12"][1]
    wins = {"day": (None, None), "W-D": (window_mask("2026-09-18"), window_mask("2026-09-19")),
            "outside": (~window_mask("2026-09-18"), ~window_mask("2026-09-19"))}
    gs, gf = {}, {}
    for wn, (mF, mS) in wins.items():
        for c in G.GAP_CAMS:
            gs[(wn, c)] = growth_parts("2026-09-19", Vs, "2026-09-12", H12, c, mS)[0]
            gf[(wn, c)] = growth_parts("2026-09-18", Vf, "2026-09-11", H11, c, mF)[0]
    say("## H1/H2 pseudo-hidden check: error (points of growth) of the rule predicting a visible camera's Friday growth")
    say("   cam | window | actual Fri growth | windowed rule error | day-level rule error (applied to the window)")
    err_w, err_d = {}, {}
    for c in G.GAP_CAMS:
        others = [x for x in G.GAP_CAMS if x != c]
        rule_day = gs[("day", c)] - np.median([gs[("day", o)] - gf[("day", o)] for o in others])
        for wn in ("day", "W-D", "outside"):
            rule_w = gs[(wn, c)] - np.median([gs[(wn, o)] - gf[(wn, o)] for o in others])
            act = gf[(wn, c)]
            ew, ed = 100 * (np.expm1(rule_w) - np.expm1(act)), 100 * (np.expm1(rule_day) - np.expm1(act))
            err_w[(c, wn)], err_d[(c, wn)] = ew, ed
            say(f"   {c} | {wn:7s} | {np.expm1(act):+.1%} | {ew:+.1f} | {ed:+.1f}")
    mae_day = np.mean([abs(err_w[(c, 'day')]) for c in G.GAP_CAMS])
    say(f"   H1 (a): mean |error| of the day-level rule = {mae_day:.1f} points (rule: < 4)")
    better = 0
    for c in G.GAP_CAMS:
        e_w = abs(err_w[(c, "W-D")]) + abs(err_w[(c, "outside")])
        e_d = abs(err_d[(c, "W-D")]) + abs(err_d[(c, "outside")])
        better += e_w < e_d
        say(f"   H2: {c}: windowed |err| sum {e_w:.1f} vs day-level {e_d:.1f}")
    say(f"   H2 rule: windowed better on {better} of 5 cameras (needs >= 4)")
    return mae_day, better


def main():
    lines = []
    say = C.say_to(lines)
    if "cum" in sys.argv[1:]:
        cum = pd.read_csv(os.path.join(ev.ROOT, "submissions", "sub_r19_fri_cum.csv")).set_index("id").people
        say("## the round 19 cumulative file sub_r19_fri_cum (G probe factor)")
        f = factors(cum, say)
        lo, mid, hi = boot_factor(cum, "cam_G")
        say(f"   cam_G day-level factor on the cumulative file: {f[('day', 'cam_G')]['factor']:.4f}; 90% interval {lo:.4f} … {hi:.4f}")
        pd.to_pickle(f, os.path.join(ev.CACHE_DIR, "r19", "growth_factors_cum.pkl"))
        with open(OUT, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return
    if "check" in sys.argv[1:]:
        safe = pd.read_csv(SAFE).set_index("id").people
        pseudo_hidden(say)
        for u in ("cam_G", "cam_B"):
            lo, mid, hi = boot_factor(safe, u)
            say(f"   H1 (b): {u} day-level factor 90% interval over Saturday blocks: {lo:.4f} … {hi:.4f} (median {mid:.4f}); "
                f"excludes 1.0: {lo > 1 or hi < 1}")
        with open(OUT, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return
    safe = pd.read_csv(SAFE).set_index("id").people
    v2 = pd.read_csv(os.path.join(ev.ROOT, "submissions", "submission_v2.csv")).set_index("id").people
    say("# Round 19 H1: own-Saturday-growth level factors for Friday B / G hidden (construction; no truth used)")
    say("## check: v2's Friday B (round 5 found factor 0.92737 for v2)")
    factors(v2, say, cams=("cam_B",))
    say("## the safe pick sub_r14_fri_jumua (current file)")
    f = factors(safe, say)
    pd.to_pickle(f, os.path.join(ev.CACHE_DIR, "r19", "growth_factors.pkl"))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
