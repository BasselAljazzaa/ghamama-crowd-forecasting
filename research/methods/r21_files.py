"""
Round 21 upload files (reports/round_21_designs.md, section 5): build, checks, sample-blocked rebuild, causality audit,
bench numbers, Saturday estimates, log rows.

    python methods/r21_files.py write    -> writes the nine round 21 files with compose.py
    python methods/r21_files.py check    -> reports/figures/round21_files.txt (identity checks, audit, bench, estimates)
    python methods/r21_files.py log      -> appends the nine rows to submissions/prediction_log.csv (prefix-checked)
"""
from __future__ import annotations

import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "fresh"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import evaluation as ev  # noqa: E402
from methods import compose as CP  # noqa: E402

FRI_FILES = ["sub_r21_fri_miss.csv", "sub_r21_fri_hshape.csv", "probe_r21_fri_hf092.csv"]
SAT_FILES = ["sub_r21_sat_m.csv", "sub_r21_sat_m_hedge.csv", "sub_r21_sat_h.csv", "sub_r21_sat_h_hedge.csv",
             "sub_r21_sat_mh.csv", "sub_r21_sat_mh_hedge.csv"]
FILES = FRI_FILES + SAT_FILES
SUB = CP.SUB_DIR
OUT = os.path.join(ROOT, "reports", "figures", "round21_files.txt")
C21 = os.path.join(ev.CACHE_DIR, "r21")
SAFE = "sub_r14_fri_jumua.csv"
HEDGE = "sub_r13_nocomb_hedge.csv"
FRI0, SAT0 = 0.7744, 0.6623          # logged bench of the safe pick (Fri / Sat)
HEDGE_SAT_DELTA = 0.6756 - 0.6623    # logged bench of the hedge's Saturday D rows (recipe replay) vs the safe pick
SAT_EST = {"safe": (0.621, 0.582, 0.662), "hedge": (0.634, 0.595, 0.676)}   # round 18 table rerun with s1 = 0.807
TAU = (0.6, 0.3, 1.0)                # bench-to-board transfer before the Friday mirror is read (round 20)


def lines(name):
    return open(os.path.join(SUB, name), "rb").read().split(b"\n")


def read(name):
    return pd.read_csv(os.path.join(SUB, name)).set_index("id").people


# ------------------------------------------------------------------------------------------------------------- bench
def bench_tables():
    from methods import r20_compare as RC
    T = RC.tables()
    H = T["hidden"].reset_index(drop=True)
    mins = pd.concat([pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r17_hidden__{b}.pkl"))[["id", "minute_of_day", "recording"]]
                      for b in "JT"]).drop_duplicates("id")
    H = H.merge(mins, on="id", how="left")
    H["inwd"] = [bool(CP._r19_in_wd(d, np.array([m]))[0]) for d, m in zip(H.day, H.minute_of_day)]
    k = ["bench", "recording", "unit", "inwd"]
    H["fs"] = H.fresh * H.groupby(k).ours.transform("sum") / H.groupby(k).fresh.transform("sum")
    T["hidden"] = H
    return T


def pooled(g, new, base="ours"):
    return float((np.abs(new - g.y).sum() - np.abs(g[base] - g.y).sum()) / np.abs(g.ref_score - g.y).sum())


def per_day(g, new, base="ours"):
    return {f"{b}{d[5:]}": pooled(gd, new.loc[gd.index], base) for (b, d), gd in g.groupby(["bench", "day"])}


def bench_numbers():
    T = bench_tables()
    M, H, HF = T["missing"].reset_index(drop=True), T["hidden"], T["hidden-future"].reset_index(drop=True)
    w, ws = CP.R21_W["fri_missing"], CP.R21_W["shape"]
    mf, ms = M[M.layout == "Fri"], M[M.layout == "Sat"]
    bg, dd = H[H.unit.isin(["cam_B", "cam_G"])], H[H.unit == "cam_D"]
    hbg = HF[HF.unit.isin(["cam_B", "cam_G"])]
    parts = {
        "missing Fri 0.8 CDH + 0.2 fresh": (mf, (1 - w) * mf.ours + w * mf.fresh),
        "missing Sat 0.8 CDH + 0.2 fresh": (ms, (1 - w) * ms.ours + w * ms.fresh),
        "hidden B/G shape-only 0.35": (bg, (1 - ws) * bg.ours + ws * bg.fs),
        "hidden D shape-only 0.35": (dd, (1 - ws) * dd.ours + ws * dd.fs),
        "hidden-future B/G x 0.92": (hbg, hbg.ours * CP.R21_HF_PROBE),
    }
    d = {k: (pooled(g, p), per_day(g, p)) for k, (g, p) in parts.items()}
    dm_f, dm_s = d["missing Fri 0.8 CDH + 0.2 fresh"][0], d["missing Sat 0.8 CDH + 0.2 fresh"][0]
    dh_f, dh_s = d["hidden B/G shape-only 0.35"][0], d["hidden D shape-only 0.35"][0]
    dhf = d["hidden-future B/G x 0.92"][0]
    nums = {"sub_r21_fri_miss.csv": (FRI0 + dm_f / 4, SAT0), "sub_r21_fri_hshape.csv": (FRI0 + dh_f / 4, SAT0),
            "probe_r21_fri_hf092.csv": (FRI0 + dhf / 4, SAT0)}
    for name, dsat in (("sub_r21_sat_m", dm_s), ("sub_r21_sat_h", dh_s), ("sub_r21_sat_mh", dm_s + dh_s)):
        nums[name + ".csv"] = (FRI0, SAT0 + dsat / 4)
        nums[name + "_hedge.csv"] = (FRI0, SAT0 + dsat / 4 + HEDGE_SAT_DELTA)
    return d, nums


def saturday_estimates(d):
    """Private-board estimate per candidate pair: the round 18 table (s1 = 0.807) + the bench change of each Saturday part
    on the score x tau (bench-to-board transfer; central 0.6, range 0.3-1.0 until the Friday mirror is read)."""
    dm, dh = d["missing Sat 0.8 CDH + 0.2 fresh"][0] / 4, d["hidden D shape-only 0.35"][0] / 4
    out = {}
    for base, (c, lo, hi) in SAT_EST.items():
        for tag, ch in (("", 0.0), ("+m", dm), ("+h", dh), ("+mh", dm + dh)):
            out[f"{base}{tag}"] = (c + TAU[0] * ch, lo + TAU[2] * ch, hi + TAU[1] * ch)
    return out


# ------------------------------------------------------------------------------------------------------------- checks
def check(say):
    from methods.r20_files import block_sample
    undo = block_sample()
    try:
        for n in FILES:
            b = CP.to_csv_bytes(CP.compose(CP.SPECS[n]))
            say(f"{n}: rebuilt with sample_submission.csv blocked, bytes equal = {b == open(os.path.join(SUB, n), 'rb').read()}")
    finally:
        undo()
    h = CP.holes().set_index("id")
    safe, hedge, fresh = read(SAFE), read(HEDGE), CP.source("FRESH20")
    say("\nLine identity per day (the day a file does not change must be byte-identical to its base):")
    for n in FILES:
        la, ls, lh = lines(n), lines(SAFE), lines(HEDGE)
        for day in (b"20260918", b"20260919"):
            ix = [i for i, l in enumerate(la) if l.startswith(day)]
            say(f"   {n}: {day.decode()} identical to the safe pick {sum(la[i] == ls[i] for i in ix)} / {len(ix)}")
    say("\nChanged rows vs the safe pick, per (recording, kind, camera):")
    for n in FILES:
        c = CP.changed_rows(read(n), safe)
        say(f"   {n}: " + ", ".join(f"{r[0][4:8]} {r[1]} {r[2]} {v}" for r, v in c.items()))
    # forecast / hidden-future rows: identical to the safe pick (audited rows) except the HF probe's scaled rows
    fc = h.index[h.kind == "forecast"]
    hf = h.index[h.kind == "hidden-future"]
    for n in FILES:
        f = read(n).reindex(h.index)
        same_fc = int(((f.loc[fc] - safe.loc[fc]).abs() <= 5e-4).sum())
        same_hf = int(((f.loc[hf] - (hedge if n.endswith("_hedge.csv") else safe).loc[hf]).abs() <= 5e-4).sum())
        say(f"   {n}: forecast rows = safe pick {same_fc} / {len(fc)}; hidden-future rows = "
            f"{'hedge' if n.endswith('_hedge.csv') else 'safe pick'} {same_hf} / {len(hf)}")
    # composition identities
    say("\nComposition identities:")
    i = CP._r21_fri_missing_rows()
    f = read("sub_r21_fri_miss.csv")
    mix = (0.8 * safe.loc[i] + 0.2 * fresh.loc[i]).round(3)
    say(f"   sub_r21_fri_miss: Friday A-H missing rows = 0.8 safe + 0.2 fresh: max |diff| {(f.loc[i] - mix).abs().max():.4f} "
        f"({len(i)} rows)")
    for n, rec, units in (("sub_r21_fri_hshape.csv", CP.FRI, ("cam_B", "cam_G")), ("sub_r21_sat_h.csv", CP.SAT, ("cam_D",))):
        f = read(n)
        for u in units:
            g = h[(h.recording == rec) & (h.kind == "hidden") & (h.unit == u)]
            inwd = CP._r19_in_wd(g.day.iloc[0], g.minute_of_day.values.astype(int))
            a, b = f.loc[g.index].values, safe.loc[g.index].values
            say(f"   {n} {u}: window sums new / safe = {a[inwd].sum() / b[inwd].sum():.5f} (Dhuhr window), "
                f"{a[~inwd].sum() / b[~inwd].sum():.5f} (rest); mean |change| {np.abs(a - b).mean():.3f}, "
                f"corr(change, fresh - safe) {np.corrcoef(a - b, fresh.loc[g.index].values - b)[0, 1]:.3f}")
    ids = h.index[(h.recording == CP.FRI) & (h.kind == "hidden-future") & h.unit.isin(["cam_B", "cam_G"])]
    p = read("probe_r21_fri_hf092.csv")
    say(f"   probe_r21_fri_hf092: Friday B/G HF rows = round(0.92 x safe): max |diff| "
        f"{(p.loc[ids] - (safe.loc[ids] * CP.R21_HF_PROBE).round(3)).abs().max():.4f} ({len(ids)} rows)")
    for n in ("sub_r21_sat_m_hedge.csv", "sub_r21_sat_h_hedge.csv", "sub_r21_sat_mh_hedge.csv"):
        a, b = read(n), read(n.replace("_hedge", ""))
        d = h.index[(h.recording == CP.SAT) & (h.unit == "cam_D") & h.kind.isin(["hidden", "hidden-future"])]
        other = h.index.difference(d)
        say(f"   {n}: differs from its safe twin only in Saturday D hidden / HF rows: "
            f"{int(((a.loc[other] - b.loc[other]).abs() > 5e-4).sum())} other rows differ; "
            f"D hidden mean twin / safe twin {a.loc[d[h.loc[d].kind == 'hidden']].mean() / b.loc[d[h.loc[d].kind == 'hidden']].mean():.4f}")
    dhf = h.index[(h.recording == CP.SAT) & (h.unit == "cam_D") & (h.kind == "hidden-future")]
    a = read("sub_r21_sat_m_hedge.csv")
    say(f"   sub_r21_sat_m_hedge: Saturday D rows = sub_r13_nocomb_hedge's: max |diff| hidden "
        f"{(a.loc[h.index[(h.recording == CP.SAT) & (h.unit == 'cam_D') & (h.kind == 'hidden')]] - hedge.loc[h.index[(h.recording == CP.SAT) & (h.unit == 'cam_D') & (h.kind == 'hidden')]]).abs().max():.4f}, "
        f"HF {(a.loc[dhf] - hedge.loc[dhf]).abs().max():.4f}")
    # causality audit for the only file that changes forward rows: the HF probe = 0.92 x AFR; AFR recomputed from scratch
    # with Saturday 19 replaced by noise and every Friday 18 value after now scrambled (round 13b audit), then x 0.92
    from methods import r13b_files as R13B
    a0 = R13B.afr_friday(scramble=False)
    a1 = R13B.afr_friday(scramble=True)
    dd = float(np.nanmax(np.abs(a0.values - a1.reindex(a0.index).values)))
    say(f"\nCausality audit (probe_r21_fri_hf092): AFR recomputed from scratch, and again with Saturday 19 = noise and Friday 18 "
        f"scrambled after each now: max |diff| {dd:.2e} ({len(a0)} rows); the probe multiplies these rows by a constant.")
    say("Other round 21 files change no forecast or hidden-future row (checked above): their forward rows are the safe "
        "pick's / hedge's audited rows. Hidden and missing rows may use the whole released table (no audit needed); the "
        "fresh model's own audit (fresh/build.py, round 20) gave 0.")


def main(argv):
    out = []

    def say(s=""):
        print(s)
        out.append(str(s))
    if "write" in argv:
        for n in FILES:
            print("wrote", CP.write(n))
    if "check" in argv:
        check(say)
        d, nums = bench_numbers()
        say("\nBench changes of the ratio (pooled J + T; per day):")
        for k, (pv, dd) in d.items():
            say(f"   {k}: pooled {pv:+.4f}; " + ", ".join(f"{a} {v:+.3f}" for a, v in dd.items()))
        say("\nLogged bench numbers (safe pick's logged bench + pooled change / 4):")
        for n, (f, s) in nums.items():
            say(f"   {n}: harness Fri {f:.4f}, Sat {s:.4f}")
        say("\nSaturday (private) estimates, central (low .. high); tau = 0.6 (0.3 .. 1.0) on the bench change:")
        for k, v in saturday_estimates(d).items():
            say(f"   {k:10s} {v[0]:.3f} ({v[1]:.3f} .. {v[2]:.3f})")
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("# Round 21 files (methods/r21_files.py check)\n\n" + "\n".join(out) + "\n")
    if "log" in argv:
        os.makedirs(C21, exist_ok=True)
        before = os.path.join(C21, "log_before.bak")
        shutil.copyfile(ev.LOG_PATH, before)
        old = open(before, "rb").read()
        _, nums = bench_numbers()
        from methods.r21_notes import NOTES
        for n in FILES:
            f, s = nums[n]
            ev.log_prediction(n, dict(harness_friday=f, harness_saturday=s, harness_overall=(f + s) / 2), note=NOTES[n])
        new = open(ev.LOG_PATH, "rb").read()
        assert new.startswith(old), "prediction_log.csv: earlier content changed"
        print(f"log: {len(FILES)} rows appended; earlier content an exact prefix")


if __name__ == "__main__":
    main(sys.argv[1:])
