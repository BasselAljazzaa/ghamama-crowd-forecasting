"""
Round 13, step 1b: the bridge check BR (reports/round_13_designs.md, section 1b). Evaluation only: forecast paths are
compared with the straight line from the last value at `now` to the start of the next released block
(now + 31 .. now + 35). Validated on J and FBR+ (truth known), then read on the real test days.
Inputs: cache/r12_parts_followup.pkl, the bench folds (views). Output: reports/figures/round13_bridge.txt
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_stats as S  # noqa: E402
from methods import r12_models as M  # noqa: E402
from methods import r13_comb as RC  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round13_bridge.txt")
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def views_of(design):
    out = {}
    for f in M.folds_of(design):
        for t in f.targets:
            out[t.view.name] = t.view.values
    return out


def add_bridge(df, V):
    df = df.copy()
    L1 = np.full(len(df), np.nan)
    for (r, n, u), g in df.groupby(["recording", "now_minute_of_day", "unit"]):
        x = V[r][int(n) + 31:int(n) + 36, ev.UI[u]]
        if np.isfinite(x).any():
            L1[df.index.get_indexer(g.index)] = np.nanmean(x)
    df["L1"] = L1
    df["bridge"] = df.reference + (df.L1 - df.reference) * df.horizon / 31
    return df


def br(df, col, w=None):
    w = np.ones(len(df)) if w is None else np.asarray(w)
    return float(np.sum(w * np.abs(df[col] - df.bridge)) / np.sum(w * np.abs(df.reference - df.bridge)))


def br_ratio_table(d, w, cols=("v2", "COMB", "PP", "SS-G")):
    return {c: br(d, c, w) for c in cols}


def main():
    B = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r12_parts_followup.pkl"))
    Vs = {"J": views_of("both_weeks_jit"), "D": views_of("dense"), "T": views_of("testweek"),
          "R": {r: v.values for r, v in ev.load_data()[1].items()}}
    say("# Round 13 step 1b: bridge check BR (evaluation only; designs section 1b)")
    say("# BR ratio = sum |pred - bridge| / sum |last value - bridge|; true = the bench's real ratio")
    rows = []
    for b in ("J", "D"):
        df = add_bridge(B[b][B[b].unit.isin(ev.SCORED_UNITS)].reset_index(drop=True), Vs[b])
        ok = np.isfinite(df.L1)
        df = df[ok].reset_index(drop=True)
        if b == "D":
            from methods import r9_fbench as FB
            df["train"] = "rich"
            df["w"], _ = FB.fbr_weights(df)
        for lay in ("Sat", "Fri"):
            d = df[df.layout == lay].reset_index(drop=True)
            w = d.w.values if b == "D" else None
            for part, m in (("all", np.ones(len(d), bool)), ("outside Jumu'ah", ~RC.in_jumuah(d))):
                q = d[m]
                if not len(q):
                    continue
                wq = None if w is None else w[m]
                t_v2, t_c = S.ratio(q, "v2", wq), S.ratio(q, "COMB", wq)
                b_v2, b_c = br(q, "v2", wq), br(q, "COMB", wq)
                say(f"{b}-{lay} {part:16s} n {len(q):5d} ({ok.mean():.0%} groups bridged): true v2 {t_v2:.3f} COMB-v2 {t_c - t_v2:+.3f} | "
                    f"BR v2 {b_v2:.3f} COMB-v2 {b_c - b_v2:+.3f}")
            # per base cycle agreement
            d["base"] = d.recording.str.split("@").str[0].str.split("#").str[0] + "|" + d.cycle.astype(int).astype(str)
            ww = np.ones(len(d)) if w is None else w
            d["_w"] = ww
            g = d.groupby("base")
            tr = g.apply(lambda q: (np.sum(q._w * np.abs(q.y - q.COMB)) - np.sum(q._w * np.abs(q.y - q.v2))) / np.sum(q._w * np.abs(q.y - q.ref_score)), include_groups=False)
            bb = g.apply(lambda q: (np.sum(q._w * np.abs(q.bridge - q.COMB)) - np.sum(q._w * np.abs(q.bridge - q.v2))) / np.sum(q._w * np.abs(q.bridge - q.reference)), include_groups=False)
            tr, bb = tr.astype(float), bb.astype(float)
            okc = np.isfinite(tr.values) & np.isfinite(bb.values)
            cr = np.corrcoef(tr[okc], bb[okc])[0, 1] if okc.sum() > 2 else np.nan
            sign = np.mean(np.sign(tr[okc]) == np.sign(bb[okc])) if okc.sum() else np.nan
            say(f"      per base cycle ({okc.sum()} cycles): corr(true diff, BR diff) {cr:.2f}; same sign {sign:.0%}")
            rows.append((f"{b}-{lay}", cr, sign))
    valid = all(c >= 0.5 and s >= 0.5 for _, c, s in rows if np.isfinite(c))
    say(f"\nvalidation (designs 1b: same sign on each bench and per-cycle corr >= 0.5): {'PASSED' if valid else 'FAILED'}")
    if not valid:
        say("BR is not read on the real days (pre-registered). Reason: a straight line between `now` and the next block "
            "penalises any predicted surge in the blank, so BR is biased against exactly the paths COMB changes.")
        with open(OUT, "w", encoding="utf-8") as f:
            f.write(_buf.getvalue())
        return
    # real days
    R = add_bridge(B["R"][B["R"].unit.isin(ev.SCORED_UNITS)].reset_index(drop=True), Vs["R"])
    R = R[np.isfinite(R.L1)].reset_index(drop=True)
    say("\n## real test (no truth after `now`): BR ratios")
    for lay in ("Fri", "Sat"):
        d = R[R.layout == lay].reset_index(drop=True)
        for part, m in (("all", np.ones(len(d), bool)), ("outside Jumu'ah", ~RC.in_jumuah(d)), ("inside Jumu'ah", RC.in_jumuah(d))):
            q = d[m]
            if not len(q):
                continue
            t = br_ratio_table(q, None)
            say(f"   {lay} {part:16s} n {len(q):4d}: " + "  ".join(f"{k} {v:.3f}" for k, v in t.items())
                + f"   COMB - v2 {t['COMB'] - t['v2']:+.3f}")
        say(f"   {lay} per cycle COMB - v2 (BR): " + "  ".join(
            f"{int(n // 60)}:{int(n % 60):02d} {br(g, 'COMB') - br(g, 'v2'):+.3f}" for n, g in d.groupby("now_minute_of_day")))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
