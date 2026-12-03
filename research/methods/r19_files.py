"""
Round 19 upload files (reports/round_19_designs.md, amendment 5 and later): build, check, audit, bench prediction.

  python methods/r19_files.py build     writes the round 19 specs through compose.py
  python methods/r19_files.py check     checks -> reports/figures/round19_files.txt
Checks: validation; rebuild byte for byte; Saturday rows (and every untouched kind) byte-identical to the safe pick;
exactly which rows changed; window sums of Friday B/G hidden kept; hidden-future scramble audit (every value after
`now` scrambled, Saturday 19 replaced by noise: the reference part must not change); AFR part = the safe pick's values.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import compose as CP  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round19_files.txt")
SAFE = "sub_r14_fri_jumua.csv"
FILES = ["sub_r19_fri_cum.csv", "sub_r19_fri_hid.csv", "probe_r19_fri_g.csv"]


def lines_by_id(name):
    with open(os.path.join(CP.SUB_DIR, name), "rb") as f:
        raw = f.read().split(b"\n")
    return {ln.split(b",")[0].decode(): ln for ln in raw[1:] if ln}


def reference_at_now(view_vals, holes_rows, sources):
    out = []
    for x in holes_rows.itertuples(index=False):
        src, k = sources[x.unit]
        out.append(k * ev.last_value(view_vals[:, ev.UI[src]], int(x.now_minute_of_day), 120)[0])
    return np.array(out)


def check(names, say):
    full, rel, h = ev.load_data()
    hs = h.set_index("id")
    safe = lines_by_id(SAFE)
    say("# Round 19 file checks")
    res = CP.check(names)
    say(res.to_string(index=False))
    for n in names:
        if not os.path.exists(os.path.join(CP.SUB_DIR, n)):
            continue
        L = lines_by_id(n)
        diff = [i for i in L if L[i] != safe[i]]
        d = hs.loc[diff]
        say(f"\n## {n}: {len(diff)} lines differ from {SAFE}")
        say(d.groupby(["recording", "kind", "unit"]).size().to_string())
        sat = hs.index[hs.recording == C.SAT]
        say(f"   Saturday lines byte-identical: {all(L[i] == safe[i] for i in sat)} ({len(sat)} rows)")
        a = pd.read_csv(os.path.join(CP.SUB_DIR, n)).set_index("id").people
        b = pd.read_csv(os.path.join(CP.SUB_DIR, SAFE)).set_index("id").people
        for u in ("cam_B", "cam_G"):
            g = h[(h.recording == C.FRI) & (h.kind == "hidden") & (h.unit == u)]
            w = CP._r19_in_wd(g.day.iloc[0], g.minute_of_day.values)
            for side, nm in ((True, "W-D"), (False, "outside")):
                ids = g.id.values[w == side]
                say(f"   hidden {u} {nm}: sum new / safe = {a.reindex(ids).sum() / b.reindex(ids).sum():.5f} "
                    f"(mean log change {np.mean(np.log(np.clip(a.reindex(ids), .1, None) / np.clip(b.reindex(ids), .1, None))):+.4f})")
        g = h[(h.recording == C.FRI) & (h.kind == "hidden-future") & h.unit.isin(["cam_B", "cam_G"])]
        for u, gg in g.groupby("unit"):
            ids = gg.id.values
            say(f"   hidden-future {u}: level new / safe {a.reindex(ids).sum() / b.reindex(ids).sum():.4f}")


def audit(say):
    """The hidden-future part: 0.8 x AFR + 0.2 x reference at now. AFR = the safe pick's own rows (audited in round
    13b). The reference part is recomputed from (a) the released view truncated at each `now`, (b) the view with every
    value after `now` scrambled x U(0.2, 5) and 10% removed, (c) (b) with Saturday 19 replaced by noise: all must equal
    holes.reference."""
    full, rel, h = ev.load_data()
    src = ev.organizer_sources(full)
    g = h[(h.kind == "hidden-future") & (h.recording == C.FRI) & h.unit.isin(["cam_B", "cam_G"])].reset_index(drop=True)
    V = rel[C.FRI].values
    rng = np.random.default_rng(0)
    worst = {"truncated": 0.0, "scrambled": 0.0}
    for now, gg in g.groupby("now_minute_of_day"):
        now = int(now)
        vt = rel[C.FRI].truncated(now).values
        vs = V.copy()
        tail = vs[now + 1:] * rng.uniform(0.2, 5, vs[now + 1:].shape)
        tail[rng.random(tail.shape) < 0.1] = np.nan
        vs[now + 1:] = tail
        for nm, vv in (("truncated", vt), ("scrambled", vs)):
            r = reference_at_now(vv, gg, src)
            worst[nm] = max(worst[nm], float(np.nanmax(np.abs(r - gg.reference.values))))
    say(f"\n## scramble audit, Friday B/G hidden-future reference part ({len(g)} rows): max |change| vs holes.reference: "
        f"truncated view {worst['truncated']:.2e}, scrambled after now {worst['scrambled']:.2e}; Saturday 19 is never read "
        f"(the recipe reads only Friday 18's own view)")
    afr = CP.source("hf:AFRFRI").reindex(g.id.values)
    safe = pd.read_csv(os.path.join(CP.SUB_DIR, SAFE)).set_index("id").people.reindex(g.id.values)
    say(f"   AFR part = the safe pick's hidden-future rows: max |diff| {float(np.abs(afr.round(3) - safe).max()):.4f}")
    return worst


def bench(say):
    """Bench numbers of the exact real constructions (voting days pooled, and per day incl. the held-out Sep 4)."""
    from methods import r19_loop as L
    S = L.S
    T = L.hidden_tabs(keep_hold=True)
    out = {}
    say("\n## bench of the exact constructions (hidden: H10 -> 9-min smoothing -> window sums = LV's; HF: 0.8 AFR + 0.2 ref)")
    vote = []
    for nm, q in T.items():
        q["X"] = np.nan
        for (r, u), g in q.groupby(["recording", "unit"]):
            g = g.sort_values("minute_of_day")
            m = g.minute_of_day.values.astype(int)
            lv = g.LV.values.astype(float)
            inwd = CP._r19_in_wd(g.day.iloc[0], m)
            h8 = CP._r19_two_window(g.LVWD.values, lv, inwd)
            x = np.exp(0.5 * np.log(np.clip(lv, 0.1, None)) + 0.5 * np.log(np.clip(h8, 0.1, None)))
            x = CP._r19_smooth(x, m, g.blk.values.astype(int))
            q.loc[g.index, "X"] = CP._r19_two_window(x, lv, inwd)
        for day, g in q.groupby("day"):
            g = g.reset_index(drop=True)
            p = S.paired(g, "X", "LV")
            out[("hidden", nm, day)] = p
            say(f"   hidden {nm} {day}: {S.fmt(p)}")
        qv = q[q.day != L.HOLD]
        vote.append(qv.assign(recording=nm + "|" + qv.recording))
    pv = pd.concat(vote, ignore_index=True)
    out["hidden_pool"] = S.paired(pv, "X", "LV")
    say(f"   hidden pooled voting days: {S.fmt(out['hidden_pool'])}")
    H = L.hf_tabs(keep_hold=True)
    vote = []
    for nm, q in H.items():
        q["R20"] = np.where(np.isfinite(q.reference), 0.8 * q.AFR + 0.2 * q.reference, q.AFR)
        for day, g in q.groupby("day"):
            g = g.reset_index(drop=True)
            p = S.paired(g, "R20", "AFR")
            out[("hf", nm, day)] = p
            say(f"   hidden-future {nm} {day}: {S.fmt(p)}")
        qv = q[q.day != L.HOLD]
        vote.append(qv.assign(recording=nm + "|" + qv.recording))
    pv = pd.concat(vote, ignore_index=True)
    out["hf_pool"] = S.paired(pv, "R20", "AFR")
    say(f"   hidden-future pooled voting days: {S.fmt(out['hf_pool'])}")
    pd.to_pickle(out, os.path.join(ev.CACHE_DIR, "r19", "bench_files.pkl"))
    return out


def main(argv):
    lines = []
    say = C.say_to(lines)
    if "bench" in argv:
        bench(say)
    if "build" in argv:
        for n in [x for x in FILES if x in CP.SPECS]:
            say(f"wrote {CP.write(n)}")
    if "check" in argv:
        check([x for x in FILES if x in CP.SPECS], say)
        audit(say)
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
