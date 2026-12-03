"""
Round 17 improvement loop: scoring and rule L17 / check D17 (reports/round_17_designs.md, sections 2-3).

Bench tables (truth known, Sep 5 target rows held out of every acceptance decision):
  hidden          cache/r17_hidden__{J,T}.pkl (H6, LV = base, LVWD, w1_f)       HJ / HT
  forecast, HF    cache/r16_bench__{both_weeks_jit,testweek}.pkl (v2, v2_s, dlt)  J / T
  hidden-future   cache/r17_afrw.pkl (AFR-W) when computed
Usage: python methods/r17_loop.py  -> reports/figures/round17_loop.txt, cache/r17_loop.pkl
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C  # noqa: E402
import evaluation as ev  # noqa: E402
from methods import r8_stats as S  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round17_loop.txt")
PKL = os.path.join(ev.CACHE_DIR, "r17_loop.pkl")
HOLD = "2026-09-05"

# kind -> side -> list of (bench, layout)
BENCHES = {
    "hidden": {"Sat": [("J", "Sat"), ("T", "Fri")], "Fri": [("J", "Fri"), ("T", "Sat")]},
    "forecast": {"Sat": [("J", "Sat"), ("T", "Sat")], "Fri": [("J", "Fri"), ("T", "Fri")]},
    "hidden-future": {"Sat": [("J", "Sat"), ("T", "Fri")], "Fri": [("J", "Fri"), ("T", "Sat")]},
}
NAMES = {("hidden", "J", "Sat"): "HJ-Sat", ("hidden", "T", "Fri"): "HT-D18", ("hidden", "J", "Fri"): "HJ-Fri",
         ("hidden", "T", "Sat"): "HT-BG19"}


def bname(kind, b, lay):
    return NAMES.get((kind, b, lay), f"{b}-{lay}")


def base_rec(s: pd.Series) -> pd.Series:
    return (s.str.replace(r"@.*$", "", regex=True).str.replace(r"#[SF]\+\d+$", "", regex=True))


def event_key(d: pd.DataFrame, kind: str) -> np.ndarray:
    r = base_rec(d.recording)
    if kind in ("hidden", "missing"):
        return (r + "|" + d.unit + "|" + d.blk.astype(int).astype(str)).values
    nowrel = d.now_minute_of_day.astype(int).astype(str)
    # jitter copies: the same base cycle has `now` within +-2 min; the cycle rank inside the recording merges them
    rank = d.groupby("recording").now_minute_of_day.rank(method="dense").astype(int).astype(str)
    return (r + "|" + rank).values


# ------------------------------------------------------------------------------------------------ judging
def own_day(q, a, b):
    out = {}
    for day, g in q.groupby("day"):
        dd = np.abs(g.y - g[a]) - np.abs(g.y - g[b])
        if (np.abs(g[a] - g[b]) > 1e-6).any():
            out[day] = float(dd.sum() / np.abs(g.y - g.ref_score).sum())
    return out


def judge(tabs: dict, kind: str, side: str, a: str, b: str, say, shape_timing: bool, label: str):
    """tabs: (bench, layout) -> rows of that kind (Sep 5 already removed). Returns the verdict dict."""
    other = "Fri" if side == "Sat" else "Sat"
    res = {"per": {}, "days": {}, "harm": []}
    parts = []
    for (bn, lay) in BENCHES[kind][side] + BENCHES[kind][other]:
        q = tabs.get((bn, lay))
        if q is None or not len(q):
            continue
        q = q[np.isfinite(q[a]) & np.isfinite(q[b])].reset_index(drop=True)
        p = S.paired(q, a, b)
        nch = int((np.abs(q[a] - q[b]) > 1e-6).sum())
        od = own_day(q, a, b)
        nm = bname(kind, bn, lay)
        res["per"][nm] = p
        if S.harm(p) and nch:
            res["harm"].append(nm)
        say(f"    {nm:8s} {S.fmt(p)}  rows changed {nch:5d}/{len(q):5d}  harm {S.harm(p) and nch > 0}  own-day "
            + ", ".join(f"{k[5:]} {v:+.3f}" for k, v in od.items()))
        if (bn, lay) in BENCHES[kind][side]:
            for k, v in od.items():
                res["days"][(nm, k)] = v
            parts.append(q.assign(recording=bn + "|" + q.recording, _ev=bn + "|" + event_key(q, kind)))
    pool = pd.concat(parts, ignore_index=True)
    pp = S.paired(pool, a, b)
    den = np.abs(pool.y - pool.ref_score).sum()
    pe = (pd.Series(np.abs(pool.y - pool[a]) - np.abs(pool.y - pool[b])).groupby(pool._ev.values).sum() / den)
    best = float(pe.min()) if len(pe) else 0.0
    wo_best = pp[1] - best
    days = res["days"]
    c1 = pp[1] <= -0.008 and pp[1] < -pp[2] and pp[3] >= 0.80
    c2 = not res["harm"]
    c3 = all(v <= 0 for v in days.values()) and len(days) >= 1 and wo_best <= 0
    tw = any(k[1] >= "2026-09-18" for k in days)
    d17 = (not shape_timing) or (len(days) >= 2 and all(v <= 0 for v in days.values()) and tw)
    ok = c1 and c2 and c3 and d17
    say(f"    pool {side}-type: {S.fmt(pp)}; best event {best:+.4f}, without it {wo_best:+.4f}; days {len(days)}"
        f" (test-week day {'yes' if tw else 'no'})")
    say(f"    -> c1 gain {'ok' if c1 else 'NO'}, c2 no harm {'ok' if c2 else 'NO ' + str(res['harm'])}, c3 not one "
        f"day/event {'ok' if c3 else 'NO'}, D17 {'ok' if d17 else 'NO'}{'' if shape_timing else ' (level: n/a)'}"
        f"  => {label}: {'ACCEPTED' if ok else 'rejected'}")
    res.update(pool=pp, best=best, wo_best=wo_best, c1=c1, c2=c2, c3=c3, d17=d17, ok=ok, n_events=len(pe),
               n_better=int((pe < 0).sum()))
    return res


# ------------------------------------------------------------------------------------------------ tables
def hidden_tabs(keep_hold=False):
    out = {}
    for b in ("J", "T"):
        d = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r17_hidden__{b}.pkl"))
        r16 = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r16_bench__{ {'J': 'both_weeks_jit', 'T': 'testweek'}[b]}.pkl"))["df"]
        r16 = r16[r16.kind == "hidden"].drop_duplicates("id").set_index("id")
        d = d.assign(cycle=r16.cycle.reindex(d.id).values, weekday=r16.weekday.reindex(d.id).values)
        d = d[d.unit.isin(ev.SCORED_UNITS) & np.isfinite(d.y)]
        if not keep_hold:
            d = d[d.day != HOLD]
        for lay in ("Fri", "Sat"):
            out[(b, lay)] = d[d.layout == lay].reset_index(drop=True).copy()
    return out


def w1_apply(q, col, lam=0.5):
    """designs I5: p' = p exp(lam (f_c - log p_c)) inside each block with f, block sum restored."""
    p = q[col].values.astype(float)
    out = p.copy()
    bk = (q.recording + "|" + q.unit + "|" + q.blk.astype(int).astype(str)).values
    f = q.w1_f.values
    for k in np.unique(bk):
        i = np.flatnonzero((bk == k) & np.isfinite(f) & (q.blk.values >= 0))
        if len(i) < 3:
            continue
        lp = np.log(np.clip(p[i], 0.1, None))
        new = p[i] * np.exp(lam * ((f[i] - f[i].mean()) - (lp - lp.mean())))
        out[i] = new * p[i].sum() / new.sum()
    return out


def fwd_tabs(keep_hold=False):
    out = {}
    for b, d in (("J", "both_weeks_jit"), ("T", "testweek")):
        x = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r16_bench__{d}.pkl"))["df"]
        x = x[x.kind.isin(ev.FORWARD_KINDS) & x.unit.isin(ev.SCORED_UNITS) & np.isfinite(x.y)]
        if not keep_hold:
            x = x[x.day != HOLD]
        for kind in ev.FORWARD_KINDS:
            for lay in ("Fri", "Sat"):
                out[(kind, b, lay)] = x[(x.kind == kind) & (x.layout == lay)].reset_index(drop=True).copy()
    return out


def i1_col(q):
    """designs I1: v2_s in cycles with now in Isha + 30..45 and the onset fit used (dlt != 0), v2 elsewhere."""
    isha = np.array([ev.prayer_times(x)["isha"] for x in q.day])
    rel = q.now_minute_of_day.values - isha
    m = (rel >= 30) & (rel <= 45) & (np.abs(q.dlt.values) > 0) & q.weekday.str.startswith("Sat").values
    return np.where(m, q.v2_s.values, q.v2.values), m


def i1_col_fri(q):
    isha = np.array([ev.prayer_times(x)["isha"] for x in q.day])
    rel = q.now_minute_of_day.values - isha
    m = (rel >= 30) & (rel <= 45) & (np.abs(q.dlt.values) > 0)
    return np.where(m, q.v2_s.values, q.v2.values), m


# ------------------------------------------------------------------------------------------------ main
def main(steps):
    lines = []
    say = C.say_to(lines)
    res = {}
    if "hidden" in steps:
        T = hidden_tabs()
        say("## Hidden ideas (base = LV = H6 + LV-CL, the files' Saturday D and Friday B/G method); Sep 5 rows held out")
        say("\n### I4 LV-WD (level from same-weekday sources), Saturday D")
        res["I4"] = judge(T, "hidden", "Sat", "LVWD", "LV", say, False, "I4 Saturday")
        say("\n### I5 W1 (minute shape from the same weekday one week earlier), Saturday D, on the base")
        for k, q in T.items():
            q["W1"] = w1_apply(q, "LV")
        res["I5"] = judge(T, "hidden", "Sat", "W1", "LV", say, True, "I5 Saturday")
        for k, q in T.items():
            say(f"      coverage {k}: rows with a W1 path {np.isfinite(q.w1_f).mean():.2f}")
    if "fwd" in steps:
        F = fwd_tabs()
        say("\n## I1 Isha realignment, post-onset cycle only (v2_s where now = Isha+30..45 and onset used), Saturday")
        for kind in ev.FORWARD_KINDS:
            tabs = {}
            for (k, b, lay), q in F.items():
                if k != kind:
                    continue
                q = q.copy()
                q["I1"], m = i1_col(q)
                tabs[(b, lay)] = q
                say(f"      {kind} {b}-{lay}: rows in the I1 subset {int(m.sum())} (days {sorted(q.day[m].unique())})")
            say(f"\n### I1 {kind}")
            res[f"I1-{kind}"] = judge(tabs, kind, "Sat", "I1", "v2", say, True, f"I1 Saturday {kind}")
    if "afrw" in steps:
        from methods import r13_hf_bench as HB
        HP = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r13_hf_parts.pkl"))["B"]
        AW = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r17_afrw.pkl"))
        tabs = {}
        say("\n## I2 AFR-W (same-weekday ratio sources), hidden-future; Saturday decision on D rows (base v2);"
            " Friday-type rows: AFR-W vs AFR (the Friday base), for harm")
        for b in ("J", "T"):
            d = HP[b]
            d = d[d.unit.isin(ev.SCORED_UNITS) & np.isfinite(d.y) & (d.day != HOLD)].copy()
            x = AW[b].reindex(d.id).values
            d["AFRW"] = np.where(np.isfinite(x), HB.geo(d.v2, x), d.v2)
            for lay in ("Fri", "Sat"):
                q = d[d.layout == lay].reset_index(drop=True)
                isD = (q.unit == "cam_D").values
                q["base"] = np.where(isD, q.v2, q.AFR)
                q["I2"] = np.where(isD, q.AFRW, np.where(np.isfinite(AW[b].reindex(q.id).values), q.AFRW, q.AFR))
                tabs[(b, lay)] = q
                say(f"      {b}-{lay}: units {sorted(q.unit.unique())}, AFR-W coverage {np.isfinite(AW[b].reindex(q.id).values).mean():.2f}")
        res["I2"] = judge(tabs, "hidden-future", "Sat", "I2", "base", say, False, "I2 Saturday")
        say("    diagnostic, round 13's AFR on the same D rows (all-weekday sources):")
        for (b, lay), q in tabs.items():
            if (q.unit == "cam_D").any():
                qd = q[q.unit == "cam_D"].reset_index(drop=True)
                say(f"      {b}-{lay} D: AFR vs v2 {S.fmt(S.paired(qd, 'AFR', 'v2'))}; AFR-W vs v2 {S.fmt(S.paired(qd, 'AFRW', 'v2'))}")
        say("    why AFR helps B/G and not D: v2's own HF ratio by camera group (same rows)")
        for (b, lay), q in tabs.items():
            for g, qq in q.groupby(q.unit.isin(["cam_B", "cam_G"])):
                say(f"      {b}-{lay} {'B/G' if g else 'D'}: v2 {S.ratio(qq, 'v2'):.3f}, AFR {S.ratio(qq, 'AFR'):.3f}, "
                    f"level v2/truth {qq.v2.sum() / qq.y.sum():.3f}, AFR/truth {qq.AFR.sum() / qq.y.sum():.3f}")
    if "heldout" in steps:
        say("\n## Held-out day Sep 5 (information only: no idea was accepted, so there is no cumulative version to check)")
        T = hidden_tabs(keep_hold=True)
        for (b, lay), q in T.items():
            q = q[q.day == HOLD].reset_index(drop=True)
            if len(q):
                q["W1"] = w1_apply(q, "LV")
                say(f"  hidden {bname('hidden', b, lay)} Sep 5: I4 LV-WD {S.fmt(S.paired(q, 'LVWD', 'LV'))}; "
                    f"I5 W1 {S.fmt(S.paired(q, 'W1', 'LV'))}")
        F = fwd_tabs(keep_hold=True)
        for (kind, b, lay), q in F.items():
            q = q[q.day == HOLD].reset_index(drop=True)
            if len(q):
                q["I1"], m = i1_col(q)
                say(f"  {kind} {b}-{lay} Sep 5: I1 rows {int(m.sum())}: {S.fmt(S.paired(q, 'I1', 'v2'))}")
    pd.to_pickle(res, PKL + ".".join([""] + steps))
    with open(OUT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
