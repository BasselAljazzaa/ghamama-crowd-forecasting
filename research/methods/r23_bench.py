"""
Round 23: every bench number of the round, from cached per-row tables (reports/round_23_designs.md).

  A  re-check: do the hidden benches reproduce the board's hidden verdicts (H6, LV-CL, the camera B factor)?
     and which camera the bench's hidden reference falls back to
  B  dissection of the hidden error (B/G as hidden cameras): level against shape
  C  hidden candidates: smoothing width, H10 (two block levels averaged), mixes with the fresh model
  D  hidden-future: dissection and candidates
  E  forecast: the fresh model per stretch of the day, smoothing over the horizon; where the two models disagree
     on the real Friday (no truth used)
  F  missing: weights of the fresh model per camera group
  G  replay of the file the board rejected on Nov 11 (sub_r19_fri_cum.csv = 0.748: round 19's hidden H10 + 9-minute
     smoothing and its hidden-future 20% reference mix): what the benches had said

Tables: cache/r17_hidden__{T,J}.pkl (H6, LV-CL, LV-WD per bench row), cache/r16_bench__*.pkl (v2, H6, LV-CL),
cache/r22/r20_tabs.pkl (ours and the fresh model on J and T, all four kinds), cache/r14_ideas.pkl + cache/r22/t?_fresh.pkl
(missing benches). T = test-week bench (cut inside Sep 18 / Sep 19), J = the real layouts on Sep 4 / 5 / 11 / 12.
Every change is a change of the kind ratio (negative = better); intervals are 90% from resampling whole events
(released blocks for hidden, now-cycles for forward kinds). Output: reports/figures/round23_bench.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
from methods import compose as CP  # noqa: E402
from methods import r16_eval as E16  # noqa: E402

ev = C.ev
OUT = os.path.join(ev.ROOT, "reports", "figures", "round23_bench.txt")
rng = np.random.default_rng(23)
BAR = 0.04
SMOOTH_NEW = 15


def cache(*p):
    return pd.read_pickle(os.path.join(ev.CACHE_DIR, *p))


def ratio(g, c):
    return np.abs(g.y - g[c]).sum() / np.abs(g.y - g.ref_score).sum()


def delta(g, new, base, ev_key=None, n=3000):
    """change of the ratio and a 90% interval over resampled events"""
    den = np.abs(g.y - g.ref_score).sum()
    dd = (np.abs(g.y - g[new]) - np.abs(g.y - g[base])).values / den
    if ev_key is None:
        return dd.sum(), np.nan, np.nan
    s = pd.Series(dd).groupby(np.asarray(ev_key)).sum().values
    bs = np.array([s[rng.integers(0, len(s), len(s))].sum() for _ in range(n)])
    return dd.sum(), np.percentile(bs, 5), np.percentile(bs, 95)


def fmt(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]" if np.isfinite(t[1]) else f"{t[0]:+.3f}"


# ------------------------------------------------------------------------------------------ hidden tables
def hidden_table():
    T20 = cache("r22", "r20_tabs.pkl")["hidden"]
    parts = []
    for nm in ("T", "J"):
        d = cache(f"r17_hidden__{nm}.pkl")
        d["bench"] = nm
        parts.append(d)
    H = pd.concat(parts, ignore_index=True).merge(T20[["id", "fresh"]], on="id", how="left")
    assert H.fresh.notna().all()
    H["m"] = H.minute_of_day.astype(int)
    out = []
    for (rec, u), g in H.groupby(["recording", "unit"], sort=False):
        g = g.sort_values("m").copy()
        m, blk = g.m.values, g.blk.values.astype(int)
        lv = g.LV.values.astype(float)
        inwd = CP._r19_in_wd(g.day.iloc[0], m)
        wd = CP._r19_two_window(g.LVWD.values, lv, inwd)
        fr = CP._r19_two_window(g.fresh.values.astype(float), lv, inwd)
        h10 = np.exp(0.5 * np.log(np.clip(lv, 0.1, None)) + 0.5 * np.log(np.clip(wd, 0.1, None)))
        g["F2W"] = fr
        g["H10"] = CP._r19_two_window(h10, lv, inwd)
        for w in (5, 9, 15, 21):
            g[f"LVs{w}"] = CP._r19_two_window(CP._r19_smooth(lv, m, blk, w), lv, inwd)
            g[f"H10s{w}"] = CP._r19_two_window(CP._r19_smooth(h10, m, blk, w), lv, inwd)     # = compose._h6_lv_h10f with width w
        bm = g.groupby("blk").LV.transform("mean").values
        g["flat"] = bm
        g["bm_y"] = g.groupby("blk").y.transform("mean").values
        g["truelev"] = lv * g.bm_y.values / bm
        g["trueflat"] = g.bm_y.values
        g["mix35"] = 0.65 * lv + 0.35 * fr
        g["mix50"] = 0.5 * lv + 0.5 * fr
        g[f"H10s{SMOOTH_NEW}+F35"] = 0.65 * g[f"H10s{SMOOTH_NEW}"].values + 0.35 * fr
        g["lev_err"] = np.log(bm / g.bm_y.values)
        out.append(g)
    H = pd.concat(out, ignore_index=True)
    H["evk"] = H.day + "|" + H.blk.astype(str)
    return H


def section_a(say):
    say("## A. Do the hidden benches reproduce the board's hidden verdicts? (change of the hidden ratio)")
    B = {"J": cache("r16_bench__both_weeks_jit.pkl")["df"], "T": cache("r16_bench__testweek.pkl")["df"]}
    rows = []
    for bn, lay in (("T", "Sat"), ("J", "Fri")):
        q = E16.sel(B[bn], "hidden", lay)
        q["B1"] = E16.b1_pred(q)
        q["v2B"] = np.where(q.unit == "cam_B", CP.FRI_B_FACTOR * q.v2, q.v2)
        for day, z in q.groupby("day"):
            k = z.blk.astype(str).values
            for lab, board, new, base in (("v2 -> H6", -0.032, "H6", "v2"), ("H6 -> LV-CL", -0.036, "LV", "H6"),
                                          ("camera B x 0.9274 (level)", -0.028, "v2B", "v2"), ("LV-CL -> B1 (other day shape)", +0.028, "B1", "LV")):
                rows.append(dict(change=lab, board=board, cell=f"{bn}@{day[5:]}", d=delta(z, new, base, k)))
    for lab, q in pd.DataFrame(rows).groupby("change", sort=False):
        say(f"  {lab:34s} board {q.board.iloc[0]:+.3f} | " + "   ".join(f"{r.cell}: {fmt(r.d)}" for r in q.itertuples()))
    say("  (the Jumu'ah-window level, board -0.004, has no bench: it needs the other day's B/G; B1 has no test-week vote)")
    full, rel, _ = ev.load_data()
    rk = ev.organizer_rankings(full)
    say("  camera used by the board's hidden reference for cam_B: real Friday -> " + rk["cam_B"][0][0]
        + " (visible on Friday); on T@09-19 cam_D is itself hidden, so the bench reference falls back to cam_F; on J (Sep 4, 11) cam_D is visible")
    say("  -> T@09-19 has the test week's levels but neither D as an input nor the D-based reference; J has both but an earlier week.")


def section_bc(say, H):
    bg = H[H.unit.isin(["cam_B", "cam_G"])]
    cells = [("T", "2026-09-19"), ("J", "2026-09-11"), ("J", "2026-09-04")]
    say("\n## B. Dissection of the hidden error, cameras B and G hidden (ratio; ours = H6 + LV-CL, the method of the safe pick)")
    say("   flat = our block level without any minute shape; true level = our minute shape at the true block level;")
    say("   true flat = the true block mean, flat (what a perfect block level alone would give)")
    for bn, day in cells:
        d = bg[(bg.bench == bn) & (bg.day == day)]
        for u, g in list(d.groupby("unit")) + [("B+G", d)]:
            b = g.drop_duplicates(["recording", "blk"])
            say(f"  {bn}@{day[5:]} {(u[-1] if u.startswith('cam') else u):>3s}: ours {ratio(g, 'LV'):.3f} | flat {ratio(g, 'flat'):.3f} | true level, our shape {ratio(g, 'truelev'):.3f} | "
                f"true flat {ratio(g, 'trueflat'):.3f} | mean |block level error| {b.lev_err.abs().mean():.3f} | share of the reference error "
                f"{np.abs(g.y - g.ref_score).sum() / np.abs(d.y - d.ref_score).sum():.2f}")
    say("\n## C. Hidden candidates, cameras B and G (change vs ours; T@09-19 is the test-week cell)")
    cands = [("smoothing 5 min", "LVs5"), ("smoothing 9 min (H5b of round 19)", "LVs9"), ("smoothing 15 min", "LVs15"), ("smoothing 21 min", "LVs21"),
             ("flat blocks", "flat"), ("H10 (LV-CL and same-weekday levels averaged)", "H10"), ("H10 + smoothing 9 (the round 19 file)", "H10s9"),
             (f"H10 + smoothing {SMOOTH_NEW}  <- nearest to the bar", f"H10s{SMOOTH_NEW}"), ("H10 + smoothing 21", "H10s21"),
             ("0.65 ours + 0.35 fresh, window sums kept (P2 of round 21)", "mix35"), ("0.50 ours + 0.50 fresh, window sums kept", "mix50"),
             (f"0.65 (H10 + smoothing {SMOOTH_NEW}) + 0.35 fresh", f"H10s{SMOOTH_NEW}+F35")]
    for lab, c in cands:
        cellsx = []
        for bn, day in cells:
            d = bg[(bg.bench == bn) & (bg.day == day)]
            cellsx.append(f"{bn}@{day[5:]} {fmt(delta(d, c, 'LV', d.evk.values))}")
        tw = delta(bg[(bg.bench == "T") & (bg.day == "2026-09-19")], c, "LV")[0]
        say(f"  {lab:58s} " + "   ".join(cellsx) + f"   -> bar {'PASS' if tw <= -BAR else 'fail'}")
    c = f"H10s{SMOOTH_NEW}"
    say(f"\n  per camera, {c}:")
    for bn, day in cells:
        d = bg[(bg.bench == bn) & (bg.day == day)]
        say(f"    {bn}@{day[5:]}: " + "   ".join(f"{u[-1]} {ratio(g, 'LV'):.3f} -> {ratio(g, c):.3f} ({ratio(g, c) - ratio(g, 'LV'):+.3f})" for u, g in d.groupby("unit")))
        b = d.assign(dd=(np.abs(d.y - d[c]) - np.abs(d.y - d.LV))).groupby(["unit", "blk"]).dd.sum()
        say(f"       blocks better {int((b < 0).sum())} of {len(b)}")
    say("  width chosen on the training days only: pooled J change, smoothing alone: "
        + ", ".join(f"{w} min {np.mean([delta(bg[(bg.bench == 'J') & (bg.day == dy)], f'LVs{w}', 'LV')[0] for dy in ('2026-09-11', '2026-09-04')]):+.4f}" for w in (5, 9, 15, 21)))
    dd = H[H.unit == "cam_D"]
    say("  the same candidate on camera D as the hidden camera (no Friday file touches D; Saturday information only): "
        + "   ".join(f"{bn}@{day[5:]} {delta(g, c, 'LV')[0]:+.3f}" for (bn, day), g in dd.groupby(["bench", "day"])))


def section_d(say):
    hf = cache("r22", "r20_tabs.pkl")["hidden-future"].copy()
    hf["rec"] = hf.id.str.replace(r"_cam_._\d{4}$", "", regex=True)
    key = [hf.rec, hf.unit, hf.now_minute_of_day]
    cm_y, cm_o = hf.groupby(key).y.transform("mean"), hf.groupby(key).ours.transform("mean")
    hf["flat"] = cm_o
    hf["truelev"] = hf.ours * cm_y / cm_o
    hf["ref20"] = 0.8 * hf.ours + 0.2 * hf.ref_score
    hf["mix25"] = 0.75 * hf.ours + 0.25 * hf.fresh
    hf["fshape"] = 0.5 * hf.ours + 0.5 * hf.fresh * cm_o / hf.groupby(key).fresh.transform("mean")
    hf["lev"] = np.log(cm_o / cm_y)
    hf["evk"] = hf.day + "|" + (hf.now_minute_of_day // 20).astype(int).astype(str)
    say("\n## D. Hidden-future, cameras B and G (ours = AFR; change vs ours)")
    bg = hf[hf.unit.isin(["cam_B", "cam_G"])]
    for (bn, day), d in bg.groupby(["bench", "day"]):
        c = d.drop_duplicates(["rec", "unit", "now_minute_of_day"])
        say(f"  {bn}@{day[5:]}: ours {ratio(d, 'ours'):.3f} | flat {ratio(d, 'flat') - ratio(d, 'ours'):+.3f} | true cycle level, our shape "
            f"{ratio(d, 'truelev') - ratio(d, 'ours'):+.3f} | mean |cycle level error| {c.lev.abs().mean():.3f} || 0.8 ours + 0.2 reference at now "
            f"{fmt(delta(d, 'ref20', 'ours', d.evk.values))} | 0.75 ours + 0.25 fresh (board: +0.016) {delta(d, 'mix25', 'ours')[0]:+.3f} | "
            f"fresh shape only, half {delta(d, 'fshape', 'ours')[0]:+.3f}")


def section_e(say):
    fc = cache("r22", "r20_tabs.pkl")["forecast"].copy()
    fc["m"] = fc.id.str[-4:].str[:2].astype(int) * 60 + fc.id.str[-2:].astype(int)
    fc["mix"] = 0.5 * fc.ours + 0.5 * fc.fresh
    fc["rec"] = fc.id.str.replace(r"_cam_._\d{4}$", "", regex=True)
    fc = fc.sort_values(["rec", "unit", "now_minute_of_day", "m"]).reset_index(drop=True)
    sm = np.empty(len(fc))
    for _, g in fc.groupby(["rec", "unit", "now_minute_of_day"], sort=False):
        v = g.ours.values
        sm[g.index.values] = [v[max(0, j - 2): j + 3].mean() for j in range(len(v))]
    fc["sm5"] = sm
    say("\n## E. Forecast (ours = v2). Test-week bench T, per stretch of the day: 0.5 ours + 0.5 fresh, change of the ratio of the day")
    for day in ("2026-09-18", "2026-09-19"):
        d = fc[(fc.bench == "T") & (fc.day == day)]
        P = ev.prayer_times(day)
        den = np.abs(d.y - d.ref_score).sum()
        g = (np.abs(d.y - d.mix) - np.abs(d.y - d.ours)) / den
        st = {"before Dhuhr + 80": d.now_minute_of_day < P["dhuhr"] + 80, "Dhuhr + 80 .. Asr": (d.now_minute_of_day >= P["dhuhr"] + 80) & (d.now_minute_of_day < P["asr"] - 20),
              "around and after Asr": (d.now_minute_of_day >= P["asr"] - 20) & (d.now_minute_of_day < P["maghrib"] - 20),
              "around and after Maghrib": (d.now_minute_of_day >= P["maghrib"] - 20) & (d.now_minute_of_day < P["isha"] - 20),
              "around and after Isha": d.now_minute_of_day >= P["isha"] - 20}
        say(f"  T@{day[5:]}: ours {ratio(d, 'ours'):.3f}, fresh {ratio(d, 'fresh'):.3f}, mix {ratio(d, 'mix'):.3f} | " + " | ".join(f"{k} {g[m.values].sum():+.3f}" for k, m in st.items())
            + f" | from Asr on {g[(d.now_minute_of_day >= P['asr'] - 20).values].sum():+.3f} | 5-minute smoothing over the horizon {ratio(d, 'sm5') - ratio(d, 'ours'):+.4f}")
    say("  Other-week days, the Jumu'ah windows only (real layout; cycle 1 = before the khutbah, 3 = the decline after the exit peak):")
    for day in ("2026-09-11", "2026-09-04"):
        d = fc[(fc.bench == "J") & (fc.day == day)].copy()
        d["cyc"] = d.groupby("rec").now_minute_of_day.rank(method="dense").astype(int)
        tot = np.abs(d.y - d.ref_score).sum()
        say(f"    J@{day[5:]}: " + "   ".join(f"cycle {c}: share {np.abs(g.y - g.ref_score).sum() / tot:.2f}, ours {ratio(g, 'ours'):.3f}, fresh {ratio(g, 'fresh'):.3f}, mix {ratio(g, 'mix'):.3f}"
                                               for c, g in d[d.cyc <= 3].groupby("cyc")))
    # the real Friday: where the two models differ (no truth)
    _, _, holes = ev.load_data()
    h = holes[(holes.recording == C.FRI) & (holes.kind == "forecast") & holes.unit.isin(ev.SCORED_UNITS)].copy()
    h["v2"] = CP.source("v2").reindex(h.id).values
    h["fresh"] = CP.source("FRESH20").reindex(h.id).values
    tot = (h.v2 - h.reference).abs().sum()
    P = ev.prayer_times("2026-09-18")
    say("  Real Friday forecast rows (no truth): share of the total move of v2 away from the last value, and |v2 - fresh| in the same unit, per now")
    for now, g in h.groupby("now_minute_of_day"):
        pr = min((abs(now - v), k, now - v) for k, v in P.items() if k != "fajr")
        say(f"    now {int(now):4d} ({pr[1]}{pr[2]:+.0f}): move of v2 {(g.v2 - g.reference).abs().sum() / tot:.3f}   |v2 - fresh| {(g.v2 - g.fresh).abs().sum() / tot:.3f}   sum v2 / sum fresh {g.v2.sum() / g.fresh.sum():.3f}")


def section_f(say):
    from methods import r22_missing as M22
    tabs = M22.tables()
    say("\n## F. Missing: (1 - w) CDH + w fresh, change vs the current mix (A/E 0.5, others 0.2); TX = the bench that matched the board")

    def mix(q, w):
        ww = q.unit.map(lambda u: w.get(u[-1], w["*"])).values
        return ww * q.fresh + (1 - ww) * q.CDH
    cur = {"A": 0.5, "E": 0.5, "*": 0.2}
    opts = {"A/E 0.75": {"A": 0.75, "E": 0.75, "*": 0.2}, "F 0.5": {"A": 0.5, "E": 0.5, "F": 0.5, "*": 0.2}, "F 0.0": {"A": 0.5, "E": 0.5, "F": 0.0, "*": 0.2},
            "C, D, H 0.0": {"A": 0.5, "E": 0.5, "C": 0.0, "D": 0.0, "H": 0.0, "*": 0.2}, "C, D, H 0.5": {"A": 0.5, "E": 0.5, "C": 0.5, "D": 0.5, "H": 0.5, "*": 0.2},
            "E 0.75, A 0.5": {"A": 0.5, "E": 0.75, "*": 0.2}}
    for lab, w in opts.items():
        cells = []
        for bn in ("TX", "TC", "T"):
            q = tabs[bn][tabs[bn].layout == "Fri"]
            den = np.abs(q.y - q.ref_score).sum()
            cells.append(f"{bn}-Fri {(np.abs(q.y - mix(q, w)).sum() - np.abs(q.y - mix(q, cur)).sum()) / den:+.3f}")
        say(f"  {lab:16s} " + "   ".join(cells))
    q = tabs["TX"][tabs["TX"].layout == "Fri"]
    den = np.abs(q.y - q.ref_score).sum()
    say("  TX-Fri per camera with the current mix (ratio; share of the reference error): "
        + "  ".join(f"{u[-1]} {np.abs(z.y - mix(z, cur)).sum() / np.abs(z.y - z.ref_score).sum():.2f} ({np.abs(z.y - z.ref_score).sum() / den:.0%})" for u, z in q.groupby("unit")))


def section_g(say, H):
    hf = cache("r22", "r20_tabs.pkl")["hidden-future"].copy()
    hf["ref20"] = 0.8 * hf.ours + 0.2 * hf.ref_score
    say("\n## G. Replay of sub_r19_fri_cum.csv (board, Nov 11: 0.748 against 0.734 = +0.056 on the hidden + hidden-future ratios together)")
    for bn, day in (("T", "2026-09-19"), ("J", "2026-09-11"), ("J", "2026-09-04")):
        a = H[(H.bench == bn) & (H.day == day) & H.unit.isin(["cam_B", "cam_G"])]
        b = hf[(hf.bench == bn) & (hf.day == day) & hf.unit.isin(["cam_B", "cam_G"])]
        dh, df = delta(a, "H10s9", "LV")[0], delta(b, "ref20", "ours")[0]
        say(f"  {bn}@{day[5:]}: hidden (H10 + 9-minute smoothing) {dh:+.3f}, hidden-future (20% reference) {df:+.3f}, together {dh + df:+.3f}   board +0.056")
    say("  -> every bench day had the sign wrong. Both parts were below the 0.04 bar on the test-week bench, so rule TW had not adopted them.")
    say("  The hidden-future part alone can cost at most 0.2 x (1 - 0.708) = +0.058 (if our error and the reference error always point the same way),")
    say("  so the board does not say how the +0.056 splits between the two kinds.")


def main():
    lines = []
    say = C.say_to(lines)
    say("# Round 23 bench numbers (methods/r23_bench.py)")
    section_a(say)
    H = hidden_table()
    section_bc(say, H)
    section_d(say)
    section_e(say)
    section_f(say)
    section_g(say, H)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
