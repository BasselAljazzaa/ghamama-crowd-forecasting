"""
Round 12, step 3: score every forecast candidate against v2 and apply the pre-registered rule
(reports/round_12_designs.md, section 3).

Inputs (cache/): r12_idea__{dense,both_weeks_jit,testweek,real}.pkl (v2, ST, PP, LVM; methods/r12_models.py),
r12_seed1__*, r12_seed2__* (v2 with seeds 1, 2), r12_analog__* (AN), r12_surge__* (SS and its oracles).
Output: reports/figures/round12_numbers.txt, cache/r12_parts.pkl (per-hole candidate columns per bench,
including the real test).
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import r8_forecast as R8F  # noqa: E402
from methods import r8_stats as S  # noqa: E402
from methods import r9_fbench as FB  # noqa: E402
from methods import r12_dissect as DS  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round12_numbers.txt")
PARTS = os.path.join(ev.CACHE_DIR, "r12_parts.pkl")
NAMES = {"D": "dense", "J": "both_weeks_jit", "T": "testweek", "R": "real"}
NOISY = ("cam_B", "cam_C", "cam_D", "cam_G", "cam_H")
CANDS = ["AN", "AN-G30", "AN-GX50", "LVM", "ST", "SEED3", "PP", "SS-G", "SH"]
_buf = io.StringIO()


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _buf.write(s + "\n")


def load(b):
    c = lambda n: pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r12_{n}__{NAMES[b]}.pkl"))  # noqa: E731
    df = c("idea")
    df = df[df.kind == "forecast"].reset_index(drop=True)
    for s in ("seed1", "seed2"):
        x = c(s).set_index("id")
        df[f"v2_{s}"] = x.v2.reindex(df.id).values
    an = c("analog").set_index("id")
    for col in ("AN", "an_n", "an_sd", "an_delta"):
        df[col + "_x"] = an[col].reindex(df.id).values
    ss = c("surge").set_index("id")
    for col in ("SS", "SS-Ot", "SS-Ots", "ss_o", "ss_otrue", "ss_win"):
        df[col + "_x"] = ss[col].reindex(df.id).values
    return df


def geo(a, b, wa):
    a = np.clip(np.asarray(a, float), 0.5, None)
    b = np.clip(np.asarray(b, float), 0.5, None)
    return np.exp(wa * np.log(a) + (1 - wa) * np.log(b))


def build(df):
    df = df.copy()
    key = df.day + "|" + df.weekday + "|" + df.now_minute_of_day.astype(int).astype(str)
    m = {k: R8F.x_end(k.split("|")[0], k.split("|")[1] == "Fri", float(k.split("|")[2])) for k in key.unique()}
    df["x_now"] = key.map(m).astype(float)
    win = (df.x_now >= -30) & (df.x_now <= 40)
    aef = df.unit.isin(["cam_A", "cam_E", "cam_F"])
    has_an = np.isfinite(df.AN_x)
    df["AN"] = np.where(has_an, df.AN_x, df.v2)
    df["AN-G30"] = np.where(has_an, geo(df.v2, df.AN_x, 0.7), df.v2)
    df["AN-GX50"] = np.where(has_an & win & aef, geo(df.v2, df.AN_x, 0.5), df.v2)
    df["SEED3"] = (df.v2 + df.v2_seed1 + df.v2_seed2) / 3
    has_ss = np.isfinite(df.SS_x)
    df["SS-G"] = np.where(has_ss, geo(df.v2, df.SS_x, 0.5), df.v2)
    noisy = df.unit.isin(NOISY)
    df["SH"] = np.where(noisy, np.clip(0.8 * df.v2_raw + 0.2 * df.base, 0, None), df.v2)
    # diagnostics (oracles, alone-in-window versions)
    for c in ("SS", "SS-Ot", "SS-Ots"):
        df[c] = np.where(has_ss & np.isfinite(df[c + "_x"]), df[c + "_x"], df.v2)
        df[c + "-G"] = np.where(has_ss & np.isfinite(df[c + "_x"]), geo(df.v2, df[c + "_x"], 0.5), df.v2)
    df["changed"] = 0
    for c in CANDS:
        df[f"chg_{c}"] = (np.abs(df[c] - df.v2) > 1e-9).astype(int)
    return df


def views(B):
    out = {}
    for lay in ("Sat", "Fri"):
        d = B["D"][B["D"].layout == lay]
        out[f"FBR+-{lay}"] = (d, d.w.values)
        j = B["J"][B["J"].layout == lay]
        out[f"J-{lay}"] = (j, None)
        out[f"Jrich-{lay}"] = (j[j.day.isin(("2026-09-04", "2026-09-05"))], None)
        out[f"Jsparse-{lay}"] = (j[~j.day.isin(("2026-09-04", "2026-09-05"))], None)
        t = B["T"][B["T"].layout == lay]
        out[f"T-{lay}"] = (t, None)
    return out


COND = ["FBR+-Sat", "T-Sat"]
VETO = ["J-Fri", "T-Fri", "FBR+-Fri"]
INFO = ["J-Sat", "Jrich-Sat", "Jsparse-Sat"]


def verdict(V, c, base="v2"):
    res, na = {}, {}
    for b in COND + VETO + INFO:
        d, w = V[b]
        na[b] = d[f"chg_{c}"].mean() < 0.05 if f"chg_{c}" in d else False
        res[b] = S.paired(d, c, base, w)
    ok = all((res[b][1] <= 0) if na[b] else (res[b][1] < 0) for b in COND)
    harm = [b for b in VETO if not na[b] and S.harm(res[b])]
    acc = ok and not harm
    weak = acc and 0.80 <= res["FBR+-Sat"][3] < 0.90
    return acc, weak, harm, res, na


def main():
    B = {b: build(load(b)) for b in ("D", "J", "T", "R")}
    B["D"]["train"] = "rich"
    B["D"]["w"], unc = FB.fbr_weights(B["D"])
    V = views(B)
    say("# Round 12 step 3: forecast candidates vs v2 (ratio; paired diff vs v2 +- std, P(better))")
    say(f"# FBR+ weighted to the real phase mix (uncovered real share: {unc}); rule: designs section 3")
    say("\nsanity: v2 of the idea runs vs the cached round 9 v2:")
    P9 = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r9_parts.pkl"))
    for b in ("D", "J", "T"):
        ref = P9[b][P9[b].kind == "forecast"].set_index("id").v2
        say(f"   {b}: max |diff| = {np.nanmax(np.abs(B[b].v2.values - ref.reindex(B[b].id).values)):.2e} on {len(B[b])} holes")
    say("\nshare of holes changed per candidate: " + "  ".join(
        f"{c} " + "/".join(f"{V[b][0][f'chg_{c}'].mean():.2f}" for b in ("FBR+-Sat", "T-Sat", "J-Sat")) for c in CANDS)
        + "   (FBR+-Sat / T-Sat / J-Sat)")
    say(f"\n{'':10s}" + "".join(f"{b:>11s}" for b in COND + VETO + INFO))
    say(f"{'v2':10s}" + "".join(f"{S.ratio(V[b][0], 'v2', V[b][1]):11.3f}" for b in COND + VETO + INFO))
    acc_all = {}
    for c in CANDS:
        acc, weak, harm, res, na = verdict(V, c)
        acc_all[c] = dict(acc=acc, weak=weak, harm=harm, res=res)
        say(f"\n{c}: " + ("ACCEPTED" + (" (weak)" if weak else "") if acc else "rejected")
            + (f" (harm: {', '.join(harm)})" if harm else ""))
        for b in COND + VETO + INFO:
            say(f"   {b:12s} {S.fmt(res[b])}" + ("  [not applicable: < 5% changed]" if na[b] else "")
                + ("  <- condition" if b in COND else "  <- veto" if b in VETO else ""))
    # where the candidates act on FBR+-Sat
    d = V["FBR+-Sat"][0].copy()
    d = d.join(DS.annotate(d)[["now_ph", "grp", "hb"]])
    show = ["v2"] + CANDS
    say("\n## FBR+-Sat by phase of now / camera group (ratio)")
    say(f"{'':10s}" + "".join(f"{c:>9s}" for c in show))
    for by in ("now_ph", "grp"):
        for k, q in d.groupby(by):
            say(f"{k:10s}" + "".join(f"{S.ratio(q, c, q.w):9.3f}" for c in show))
    # model-free timing / size oracles (designs section 6), in the surge window only
    say("\n## timing / size oracles (surge template), holes in the surge window only")
    say(f"{'bench':12s} {'n':>6s} {'v2':>7s} {'SS':>7s} {'SS-Ot':>7s} {'SS-Ots':>7s} {'SS-G':>7s} {'SS-Ot-G':>8s} {'SS-Ots-G':>8s}  share of bench ref error")
    for b in ("FBR+-Sat", "Jrich-Sat", "J-Sat", "T-Sat", "FBR+-Fri", "J-Fri", "T-Fri"):
        q, w = V[b]
        msk = (q.ss_win_x == 1).values & np.isfinite(q["SS-Ot_x"]).values
        if msk.sum() == 0:
            continue
        ww = None if w is None else w[msk]
        qq = q[msk]
        share = np.sum((ww if ww is not None else 1) * np.abs(qq.y - qq.ref_score)) / np.sum((w if w is not None else 1) * np.abs(q.y - q.ref_score))
        say(f"{b:12s} {msk.sum():6d} " + " ".join(f"{S.ratio(qq, c, ww):7.3f}" for c in ("v2", "SS", "SS-Ot", "SS-Ots", "SS-G"))
            + f" {S.ratio(qq, 'SS-Ot-G', ww):8.3f} {S.ratio(qq, 'SS-Ots-G', ww):8.3f}  {share:.2f}")
    # analog-day spread (step 4)
    say("\n## analog-day spread an_sd (std of the analogs' 15-minute log level) vs v2's level error")
    for b in ("FBR+-Sat", "J-Sat", "FBR+-Fri", "J-Fri"):
        q, w = V[b]
        key = q.recording + "|" + q.now_minute_of_day.astype(int).astype(str) + "|" + q.unit
        g = q.assign(k=key).groupby("k")
        lev_err = np.log(g.v2.mean() / g.y.mean())
        sd = g.an_sd_x.first()
        n = g.an_n_x.first()
        ok = np.isfinite(sd) & (n >= 2)
        say(f"   {b:10s} groups {ok.sum():4d}: median an_sd {np.median(sd[ok]):.3f}, mean |v2 level error| {np.mean(np.abs(lev_err[ok])):.3f} "
            f"(rms {np.sqrt(np.mean(lev_err[ok] ** 2)):.3f}), corr(an_sd, |err|) {np.corrcoef(sd[ok], np.abs(lev_err[ok]))[0, 1]:.2f}")
    # short-horizon persistence bound of the counter noise (step 4): with iid noise of std s, the last value's
    # error at h = 1 is at least |e1 - e0| (mean 2 s / sqrt(pi)); a perfect signal forecast errs by s sqrt(2/pi)
    # = (h1 error) / sqrt(2) at most. Per camera, scaled by the camera's level at each hole.
    say("\n## noise floor, persistence reading N0 = sum over holes of (camera's h1 last-value error / sqrt 2, "
        "scaled by level) / sum |y - ref|")
    for b in ("FBR+-Sat", "Jrich-Sat", "T-Sat", "FBR+-Fri", "T-Fri"):
        q, w = V[b]
        ww = np.ones(len(q)) if w is None else w
        h1 = q[q.horizon == 1]
        rel = (np.abs(h1.y - h1.ref_score) / h1.ref_score.clip(1)).groupby(h1.unit).mean()
        fl = q.unit.map(rel).values * q.ref_score.clip(1).values / np.sqrt(2)
        say(f"   {b:10s} N0 = {np.sum(ww * fl) / np.sum(ww * np.abs(q.y - q.ref_score)):.3f}")
    pd.to_pickle(dict(B=B, acc=acc_all), PARTS)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(_buf.getvalue())


if __name__ == "__main__":
    main()
