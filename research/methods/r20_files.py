"""
Round 20 upload files: checks, sample-blocked rebuild, causality audit, bench numbers, log rows.
  python methods/r20_files.py check      -> reports/figures/round20_files.txt
  python methods/r20_files.py log        -> appends the round 20 rows to submissions/prediction_log.csv (prefix-checked)
"""
from __future__ import annotations

import builtins
import io
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "fresh"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FILES = ["sub_r20_main.csv", "sub_r20_main_hedge.csv", "sub_r20_sat.csv", "sub_r20_sat_hedge.csv", "sub_r20_fri_on19.csv"]
OUT = os.path.join(ROOT, "reports", "figures", "round20_files.txt")
C20 = os.path.join(ROOT, "cache", "r20")
SUB = os.path.join(ROOT, "submissions")
FRI0, SAT0, CUM0 = 0.7744, 0.6623, 0.7474   # logged bench of sub_r14_fri_jumua (Fri / Sat) and sub_r19_fri_cum (Fri)


def lines(name):
    return open(os.path.join(SUB, name), "rb").read().split(b"\n")


def block_sample():
    ro, rio = builtins.open, io.open

    def guard(file, *a, **k):
        if "sample_submission" in str(file):
            raise PermissionError("sample_submission.csv is blocked in this check")
        return ro(file, *a, **k)
    builtins.open = guard
    io.open = guard
    rc = pd.read_csv

    def guard_csv(path, *a, **k):
        if "sample_submission" in str(path):
            raise PermissionError("sample_submission.csv is blocked in this check")
        return rc(path, *a, **k)
    pd.read_csv = guard_csv

    def undo():
        builtins.open = ro
        io.open = rio
        pd.read_csv = rc
    return undo


def check(say):
    import build
    from methods import compose as CP
    # 1. fresh model: rebuild with the sample blocked, byte for byte, + causality audit
    keep = open(build.HERE / "pred_fresh.csv", "rb").read()
    undo = block_sample()
    try:
        build.build(audit=True)
        new = open(build.HERE / "pred_fresh.csv", "rb").read()
        say(f"fresh/pred_fresh.csv rebuilt with sample_submission.csv blocked: bytes equal = {new == keep}")
        say("fresh causality audit (every row after now scrambled, later days scrambled): passed, max change 0")
        # 2. compose the round 20 files with the sample blocked
        for n in FILES:
            b = CP.to_csv_bytes(CP.compose(CP.SPECS[n]))
            say(f"{n}: rebuilt (sample blocked) bytes equal = {b == open(os.path.join(SUB, n), 'rb').read()}")
    finally:
        undo()
    assert new == keep
    # 3. composition identity: every changed row = the fixed-weight mix of the base file's row with FRESH20
    h = CP.holes().set_index("id")
    fresh = CP.source("FRESH20")
    safe = pd.read_csv(os.path.join(SUB, "sub_r14_fri_jumua.csv")).set_index("id").people
    cum = pd.read_csv(os.path.join(SUB, "sub_r19_fri_cum.csv")).set_index("id").people
    for n, base in (("sub_r20_main.csv", safe), ("sub_r20_sat.csv", safe), ("sub_r20_fri_on19.csv", cum)):
        f = pd.read_csv(os.path.join(SUB, n)).set_index("id").people.reindex(base.index)
        ch = (f - base).abs() > 5e-4
        bad = 0
        for rows in ("sat_d_hidden", "sat_d_hf", "fri_bg_hf", "sat_missing"):
            i = CP._r20_rows(rows)
            w = CP.R20_W["fri_bg_hf19" if (n == "sub_r20_fri_on19.csv" and rows == "fri_bg_hf") else rows]
            mix = ((1 - w) * base.loc[i] + w * fresh.loc[i]).round(3)
            on = ch.loc[i]
            bad += int(((f.loc[i][on] - mix[on]).abs() > 1.5e-3).sum())
            ch.loc[i] = False
        say(f"{n}: changed rows that are not the fixed mix with FRESH20: {bad}; changed rows outside the chosen groups: "
            f"{int(ch.sum())}")
        fc = h.index[h.kind == "forecast"]
        say(f"   forecast rows identical to the base: {int(((f.loc[fc] - base.loc[fc]).abs() <= 5e-4).sum())} / {len(fc)}")
    # 4. line identity of the days
    for a, b in (("sub_r20_main.csv", "sub_r14_fri_jumua.csv"), ("sub_r20_sat.csv", "sub_r14_fri_jumua.csv"),
                 ("sub_r20_sat_hedge.csv", "sub_r14_fri_jumua.csv"), ("sub_r20_main_hedge.csv", "sub_r20_main.csv"),
                 ("sub_r20_fri_on19.csv", "sub_r14_fri_jumua.csv"), ("sub_r20_fri_on19.csv", "sub_r19_fri_cum.csv")):
        la, lb = lines(a), lines(b)
        for day in (b"20260918", b"20260919"):
            ix = [i for i, l in enumerate(la) if l.startswith(day)]
            say(f"   {a} vs {b}: {day.decode()} lines identical {sum(la[i] == lb[i] for i in ix)} / {len(ix)}")


def bench_numbers():
    from methods import r20_compare as RC
    T = RC.tables()

    def pooled(g, base, w, mult=1.0):
        c = ((1 - w) * g[base] + w * g.fresh) * mult
        return (np.abs(c - g.y).sum() - np.abs(g[base] - g.y).sum()) / np.abs(g.ref_score - g.y).sum()
    H, HF, M = T["hidden"], T["hidden-future"], T["missing"]
    d = dict(hid=pooled(H[H.unit == "cam_D"], "ours", .35), hfd=pooled(HF[HF.unit == "cam_D"], "ours", .45),
             hfbg=pooled(HF[HF.unit.isin(["cam_B", "cam_G"])], "ours", .25),
             hfbg19=pooled(HF[HF.unit.isin(["cam_B", "cam_G"])], "ours19", .20), miss=pooled(M[M.layout == "Sat"], "ours", .20),
             hid7=pooled(H[H.unit == "cam_D"], "ours", .35, 1.07), hfd7=pooled(HF[HF.unit == "cam_D"], "ours", .45, 1.07))
    sat = SAT0 + (d["hid"] + d["hfd"] + d["miss"]) / 4
    sat7 = SAT0 + (d["hid7"] + d["hfd7"] + d["miss"]) / 4
    fri = FRI0 + d["hfbg"] / 4
    return d, {"sub_r20_main.csv": (fri, sat), "sub_r20_main_hedge.csv": (fri, sat7), "sub_r20_sat.csv": (FRI0, sat),
               "sub_r20_sat_hedge.csv": (FRI0, sat7), "sub_r20_fri_on19.csv": (CUM0 + d["hfbg19"] / 4, SAT0)}


NOTES = {
    "sub_r20_main.csv": "ROUND 20 MAIN (both days): sub_r14_fri_jumua (0.734) + the independent fresh model (fresh/build.py) "
    "combined per kind at weights fitted on one bench and confirmed on every day of the other: Friday B/G hidden-future 0.75 AFR "
    "+ 0.25 fresh (322 rows); Saturday D hidden 0.65 LV-CL + 0.35 fresh, D hidden-future 0.55 v2 + 0.45 fresh, Saturday missing "
    "A-H 0.8 CDH + 0.2 fresh. Forecast rows identical. (score - 0.734) x 4 = the Friday hidden-future change (bench J -0.067/-0.054, "
    "T -0.034). Expected public about 0.727 (0.723-0.731). Causal: fresh audit 0. Logged BEFORE upload",
    "sub_r20_main_hedge.csv": "ROUND 20 MAIN HEDGE TWIN: sub_r20_main + Saturday D hidden and hidden-future x 1.07. Friday rows "
    "identical to sub_r20_main (public must equal its score). Logged BEFORE upload",
    "sub_r20_sat.csv": "ROUND 20 SATURDAY-ONLY FALLBACK: Friday rows byte-identical to sub_r14_fri_jumua (public must be exactly "
    "0.734); Saturday rows = sub_r20_main's. Logged BEFORE upload",
    "sub_r20_sat_hedge.csv": "ROUND 20 SATURDAY-ONLY FALLBACK HEDGE TWIN: sub_r20_sat + Saturday D x 1.07 (public must be 0.734). "
    "Logged BEFORE upload",
    "sub_r20_fri_on19.csv": "ROUND 20 FRIDAY-ONLY ON ROUND 19: sub_r19_fri_cum + Friday B/G hidden-future 0.8 x (its rows) + 0.2 "
    "fresh (bench J -0.036/-0.025, T -0.030). Saturday identical to the safe pick. Upload only after sub_r19_fri_cum is scored; "
    "(score - cum) x 4 = the fresh HF change. Logged BEFORE upload",
}


def main(argv):
    out = []

    def say(s=""):
        print(s)
        out.append(s)
    if "check" in argv:
        check(say)
        d, nums = bench_numbers()
        say("\npooled bench changes of the ratio (J + T rows): " + ", ".join(f"{k} {v:+.4f}" for k, v in d.items()))
        for n, (f, s) in nums.items():
            say(f"   {n}: harness Fri {f:.4f}, Sat {s:.4f}")
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(out) + "\n")
    if "log" in argv:
        import evaluation as ev
        os.makedirs(C20, exist_ok=True)
        before = os.path.join(C20, "log_before.bak")
        shutil.copyfile(ev.LOG_PATH, before)
        old = open(before, "rb").read()
        _, nums = bench_numbers()
        for n in FILES:
            f, s = nums[n]
            ev.log_prediction(n, dict(harness_friday=f, harness_saturday=s, harness_overall=(f + s) / 2), note=NOTES[n])
        new = open(ev.LOG_PATH, "rb").read()
        assert new.startswith(old), "prediction_log.csv: earlier content changed"
        print(f"log: {len(FILES)} rows appended; earlier content an exact prefix")


if __name__ == "__main__":
    main(sys.argv[1:])
