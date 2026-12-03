"""
Round 22, task 1: bench-vs-board scorecard (reports/round_22_designs.md, sections 1 and 2).

Every board-tested change that still has a cached per-row bench table is replayed on every bench day. For each
(change, bench, day): the change of the kind ratio and a 90% interval from resampling events (one `now` cycle for
forward kinds, one released block for hidden, one gap cluster for missing).
TW = test-week benches: T (forecast, hidden, hidden-future; the cameras hidden on the other test day act as hidden)
and TX (missing; the real gap clusters of one test day cut into the other). J = both_weeks_jit (Sep 4/5/11/12).
Reads cached tables only. Output: reports/figures/round22_scorecard.txt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
from methods import r16_eval as E  # noqa: E402

ev = C.ev
OUT = os.path.join(ev.ROOT, "reports", "figures", "round22_scorecard.txt")
SC = ev.SCORED_UNITS
FLOOR = 0.04
rng = np.random.default_rng(22)
rows = []


def cache(name):
    return pd.read_pickle(os.path.join(ev.CACHE_DIR, name))


def evkey(q, kind):
    m = q.minute_of_day.values.astype(int)
    if kind in ("forecast", "hidden-future"):
        return q.now_minute_of_day.values.astype(int) // 20
    o = np.argsort(m, kind="stable")
    ms = m[o]
    start = np.empty(len(ms), int)
    s = ms[0] if len(ms) else 0
    for i, t in enumerate(ms):
        if i and t - ms[i - 1] > (5 if kind == "hidden" else 25):
            s = t
        start[i] = s
    out = np.empty(len(m), int)
    out[o] = start // 20
    return out


def add(label, kind, board, d, new, base, bench, lay, tw, units=None):
    q = d[(d.kind == kind) & (d.layout == lay) & d.unit.isin(units or SC) & np.isfinite(d.y)]
    q = q[np.isfinite(q[new]) & np.isfinite(q[base])]
    for day, z in q.groupby("day"):
        den = np.abs(z.y - z.ref_score).sum()
        dd = (np.abs(z.y - z[new]) - np.abs(z.y - z[base])).values / den
        g = pd.Series(dd).groupby(evkey(z, kind)).sum()
        bs = np.array([g.values[rng.integers(0, len(g), len(g))].sum() for _ in range(3000)])
        rows.append(dict(change=label, kind=kind, board=board, bench=bench, day=day[5:], tw=tw, n=len(z), ev=len(g),
                         d=dd.sum(), lo=np.percentile(bs, 5), hi=np.percentile(bs, 95)))


def res(name, design):
    return ev.rescore(cache(f"{name}__{design}__fold_full__s0.pkl").holes)


def minute_of(ids):
    return ids.str[-4:].str[:2].astype(int) * 60 + ids.str[-2:].astype(int)


def collect():
    for des, bn, tw in (("both_weeks_jit", "J", False), ("testweek", "T", True)):
        v2 = res("v2", des).set_index("id")
        for nm in ("v1r2", "prayercurve_strict"):
            d = v2.copy()
            d["other"] = res(nm, des).set_index("id").pred.reindex(d.index)
            d = d.reset_index()
            if nm == "v1r2":
                add("v1 -> v2 (forecast)", "forecast", -0.276, d, "pred", "other", bn, "Fri", tw)
            else:
                add("v2 -> prayer curve", "forecast", +0.480, d, "other", "pred", bn, "Fri", tw)
    P = cache("r12_parts_followup.pkl")
    for bn, tw in (("J", False), ("T", True)):
        add("v2 -> COMB", "forecast", +0.016, P[bn], "COMB", "v2", bn, "Fri", tw)
    M = cache("r14_ideas.pkl")
    for bn, tw in (("TX", True), ("T", False), ("J", False)):
        d = M[bn]
        nm = {"TX": "TX", "T": "T(random gaps)", "J": "J"}[bn]
        add("v1 -> v2 (missing)", "missing", -0.104, d, "v2", "v1", nm, "Fri", tw)
        add("v1 -> group", "missing", -0.020, d, "group", "v1", nm, "Fri", tw)
        add("v2 -> group", "missing", +0.084, d, "group", "v2", nm, "Fri", tw)
        add("v2 -> M4", "missing", +0.004, d, "M4", "v2", nm, "Fri", tw)
        add("M4 -> CDH", "missing", -0.008, d, "CDH", "M4", nm, "Fri", tw)
    B = {"J": cache("r16_bench__both_weeks_jit.pkl")["df"], "T": cache("r16_bench__testweek.pkl")["df"]}
    for bn, lay, tw in (("J", "Fri", False), ("T", "Sat", True)):
        q = E.sel(B[bn], "hidden", lay)
        q["B1"] = E.b1_pred(q)
        q["v2B"] = np.where(q.unit == "cam_B", 0.9274 * q.v2, q.v2)
        add("v2 -> H6", "hidden", -0.032, q, "H6", "v2", bn, lay, tw)
        add("H6 -> LV-CL", "hidden", -0.036, q, "LV", "H6", bn, lay, tw)
        add("LV-CL -> B1 (shape of the other day)", "hidden", +0.028, q, "B1", "LV", bn, lay, tw)
        add("LEVEL cam_B x 0.9274", "hidden", -0.028, q, "v2B", "v2", bn, lay, tw)
    HP = cache("r13_hf_parts.pkl")["B"]
    for bn, lay, tw in (("J", "Fri", False), ("T", "Sat", True)):
        add("v2 -> AFR", "hidden-future", -0.060, HP[bn], "AFR", "v2", bn, lay, tw)
    T20 = pd.read_pickle(os.path.join(ev.ROOT, "tmp", "r20_tabs.pkl"))
    hf = T20["hidden-future"].copy()
    hf["kind"], hf["minute_of_day"] = "hidden-future", minute_of(hf.id)
    hf["mix"] = 0.75 * hf.ours + 0.25 * hf.fresh
    hf["lvl"] = np.where(hf.unit == "cam_B", 1.009, 1.021) * hf.ours
    hf["p92"] = 0.92 * hf.ours
    for bn, lay, tw in (("J", "Fri", False), ("T", "Sat", True)):
        q = hf[hf.bench == bn]
        add("AFR -> 0.75 AFR + 0.25 fresh", "hidden-future", +0.016, q, "mix", "ours", bn, lay, tw)
        add("LEVEL part of that mix (B +0.9%, G +2.1%)", "hidden-future", +0.016, q, "lvl", "ours", bn, lay, tw)
        add("not uploaded: LEVEL B/G HF x 0.92 (P3)", "hidden-future", np.nan, q, "p92", "ours", bn, lay, tw)
    hd = T20["hidden"].copy()
    hd["kind"], hd["minute_of_day"] = "hidden", minute_of(hd.id)
    hd["mix"] = 0.65 * hd.ours + 0.35 * hd.fresh
    s2 = hd.groupby(["bench", "day", "unit"])[["ours", "mix"]].transform("sum")
    hd["mixshape"] = hd.mix * s2.ours / s2.mix
    hf["mix45"] = 0.55 * hf.ours + 0.45 * hf.fresh
    s3 = hf.groupby(["bench", "day", "unit"])[["ours", "mix45"]].transform("sum")
    hf["mix45shape"] = hf.mix45 * s3.ours / s3.mix45
    for bn, lay, tw in (("J", "Sat", False), ("T", "Fri", True)):
        add("candidate: Saturday D hidden shape mix", "hidden", np.nan, hd[hd.bench == bn], "mixshape", "ours", bn, lay, tw, ["cam_D"])
        add("candidate: Saturday D hidden-future shape mix", "hidden-future", np.nan, hf[hf.bench == bn], "mix45shape", "ours", bn, lay, tw, ["cam_D"])
    for bn, lay, tw in (("J", "Fri", False), ("T", "Sat", True)):
        add("not uploaded: Friday B/G hidden shape mix (P2)", "hidden", np.nan, hd[hd.bench == bn], "mixshape", "ours", bn, lay, tw,
            ["cam_B", "cam_G"])
    FM = cache("r11_bench.pkl")["M"]
    for bn, tw in (("J", False), ("T", True)):
        d = FM[bn].copy()
        d["fm"] = np.select([d.kind == "forecast", d.kind == "missing", d.kind == "hidden", d.kind == "hidden-future"],
                            [d["FT-F5"], d["FM-M2"], d["FM-H1"], d["FT-HF"]])
        for k in ev.KINDS:
            lay = "Fri" if (bn == "J" or k in ("forecast", "missing")) else "Sat"
            add(f"ours -> foundation models ({k})", k, +0.130, d, "fm", "cur", bn, lay, tw and k != "missing")
    return pd.DataFrame(rows)


def main():
    lines = []
    say = C.say_to(lines)
    R = collect()
    R["clear"] = (R.hi < 0) | (R.lo > 0)
    say("# Round 22 scorecard: bench change of the Friday kind ratio per bench day vs the board")
    say("# cell = bench@day: change [90% event interval]; * = interval excludes zero; TW cells are marked {TW}")
    for (ch, kind), q in R.groupby(["change", "kind"], sort=False):
        b = q.board.iloc[0]
        cells = "  ".join(f"{'{TW}' if r.tw else ''}{r.bench}@{r.day}: {r.d:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]{'*' if r.clear else ''}"
                          for r in q.itertuples())
        say(f"{ch:46s} | board {b:+.3f} | {cells}" if np.isfinite(b) else f"{ch:46s} | board   n/a  | {cells}")

    say("\n## Rule TW-1 on the board-tested changes (adopt if the test-week change <= -%.2f; reject if >= +%.2f)" % (FLOOR, FLOOR))
    L = R[np.isfinite(R.board)].copy()
    fm = L.change.str.startswith("ours -> foundation models")
    L.loc[fm, "change"] = "ours -> foundation models (forecast + hidden + hidden-future)"
    tab = []
    for ch, q in L.groupby("change", sort=False):
        t = q[q.tw]
        board = q.board.iloc[0] * (3 if ch.startswith("ours -> foundation") else 1)
        if not len(t) or t.n.sum() == 0 or np.allclose(t.d, 0):
            tab.append(dict(change=ch, board=board, tw=np.nan, call="no test-week vote -> not adopted"))
            continue
        d = t.d.sum()
        call = "adopt" if d <= -FLOOR else ("reject" if d >= FLOOR else "no reading -> not adopted")
        tab.append(dict(change=ch, board=board, tw=d, call=call))
    T = pd.DataFrame(tab)
    T["board_says"] = np.where(T.board <= -0.012, "gain", np.where(T.board >= 0.012, "loss", "flat"))
    T["ok"] = np.where(T.call == "adopt", T.board_says == "gain", T.board_says != "gain")
    T["missed_gain"] = (T.call != "adopt") & (T.board_says == "gain")
    for r in T.itertuples():
        say(f"  {r.change:62s} board {r.board:+.3f} ({r.board_says:4s}) | test week {r.tw:+.3f} -> {r.call:32s} "
            f"{'OK' if r.ok else ('MISSED GAIN' if r.missed_gain else 'WRONG ADOPTION')}")
    n = len(T)
    say(f"  adopted {int((T.call == 'adopt').sum())}: confirmed by the board {int(((T.call == 'adopt') & (T.board_says == 'gain')).sum())}, "
        f"wrong {int(((T.call == 'adopt') & (T.board_says != 'gain')).sum())}; not adopted {int((T.call != 'adopt').sum())}: "
        f"missed gains {int(T.missed_gain.sum())} (sum of board gains missed {T.board[T.missed_gain].sum():+.3f} on kind ratios); "
        f"decision right in {int(T.ok.sum())} of {n}")
    say("  (also not adopted, no cached table: C2 hidden-future, test week +0.075, board +0.056; the Jumu'ah-window level, "
        "no test-week bench, board -0.004)")

    say("\n## The same count for the other-week bench J (each J day on its own)")
    J = L[~L.tw & L.bench.str.startswith("J")]
    c = J[J.clear]
    agree = int((np.sign(c.d) == np.sign(c.board)).sum())
    say(f"  J cells with a clear verdict: {len(c)}; same sign as the board: {agree}; opposite: {len(c) - agree}")
    wa = J[(J.d <= -FLOOR) & (J.board >= 0.004)]
    say("  J cells that would adopt (<= -%.2f) a change the board did not reward: " % FLOOR
        + "; ".join(f"{r.change} @{r.day} {r.d:+.3f} (board {r.board:+.3f})" for r in wa.itertuples()))

    say("\n## Not yet on the board")
    for ch, q in R[~np.isfinite(R.board)].groupby("change", sort=False):
        t = q[q.tw]
        o = q[~q.tw]
        say(f"  {ch:48s} test week {t.d.sum():+.3f} [{t.lo.sum():+.3f},{t.hi.sum():+.3f}] | other days "
            + ", ".join(f"{r.day} {r.d:+.3f}" for r in o.itertuples())
            + f" -> TW-1 {'pass' if t.d.sum() <= -FLOOR else 'fail'}")
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
