"""Round 4: evidence tables for hidden and hidden-future (reports/round_04_designs.md).

Run from the project root after methods/r4_run.py:  python methods/r4_evidence.py
Writes reports/figures/round4_numbers.txt.

Evidence sources:
  E1 harness Saturday layout   (both_weeks_jit, layout Sat: cam_D hidden, B and G visible)
  E2 harness Friday layout     (both_weeks_jit, layout Fri: cam_B + cam_G hidden)
  E3a test week, Fri Sep 18    (testweek, layout "Fri": cam_D hidden inside the released blocks)
  E3b test week, Sat Sep 19    (testweek, layout "Sat": cam_B + cam_G hidden inside the blocks)
  supplementary: next_day_jit  (breaks the week gap; full-day training; hidden only)
On E3 the board's reference cannot be computed (its source camera is truly hidden that day), so
E3 is reported as plain MAE (people) and paired MAE differences, never as a ratio.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import hidden as H  # noqa: E402

N_BOOT = 2000
OUT_PATH = os.path.join(ev.ROOT, "reports", "figures", "round4_numbers.txt")
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _out.append(s)


def cached(key, design):
    return pd.read_pickle(os.path.join(ev.CACHE_DIR, f"{key}__{design}__fold_full__s0.pkl"))


def load_variants(design):
    """dict name -> Result (each with the variant on hidden / hidden-future and the reference
    elsewhere), plus v1 and v2 spliced the same way."""
    path = os.path.join(ev.CACHE_DIR, f"r4_hidden__{design}.pkl")
    if not os.path.exists(path):
        path = os.path.join(ev.CACHE_DIR, f"r4_hidden_nofc__{design}.pkl")
    res, store = pd.read_pickle(path)
    R = H.results_from_store(res, store)
    for k in ("v1r2", "v2"):
        try:
            R[k.replace("r2", "")] = H.splice(res, cached(k, design))
        except FileNotFoundError:
            pass
    return res, R


def sub(res, kind, unit=None):
    h = res.holes[(res.holes.kind == kind) & ((res.holes.unit == unit) if unit else True)]
    return ev.Result(None, h.reset_index(drop=True), res.design, res.seed, res.ref_mode)


# ---------------------------------------------------------------------------------------
# Harness (ratio) and test-week (MAE) statistics
# ---------------------------------------------------------------------------------------
def ratio_stats(res, kind, layout, unit=None):
    """Point ratio and bootstrap std on one layout (optionally one camera)."""
    h = sub(res, kind, unit).holes
    h = h[h.layout == layout]
    if not len(h):
        return np.nan, np.nan
    point = np.abs(h.y - h.pred).sum() / np.abs(h.y - h.ref_score).sum()
    D = ev._boot_draws(h, ["pred"], N_BOOT, 0)["pred"]
    return point, float(D[(layout, kind)].std())


def paired(res_a, res_b, kind, layout, unit=None):
    """Harness: ratio(a) - ratio(b), bootstrap std, P(a better)."""
    a, b = sub(res_a, kind, unit), sub(res_b, kind, unit)
    a.holes, b.holes = a.holes[a.holes.layout == layout], b.holes[b.holes.layout == layout]
    if not len(a.holes):
        return np.nan, np.nan, np.nan
    t = ev.compare(a, b, N_BOOT, 0)
    r = t.loc[(layout, kind)]
    return float(r["diff"]), float(r["std"]), float(r["P(a better)"])


def _cycle_keys(h):
    base = h.recording.str.replace(r"[+-]\d+$", "", regex=True).values
    rank = h.groupby("recording").cycle.rank(method="dense").astype(int).values
    key, uniq = pd.factorize(pd.Series(base) + "|" + pd.Series(rank).astype(str))
    return key, np.array([u.split("|")[0] for u in uniq])


def mae_boot(h, cols, seed=0):
    """Bootstrap draws of MAE for each prediction column, resampling cycles (blocks) per base day."""
    rng = np.random.default_rng(seed)
    key, base_of_key = _cycle_keys(h)
    nk = len(base_of_key)
    cnt = np.bincount(key, minlength=nk).astype(float)
    S = {c: np.bincount(key, weights=np.abs(h.y - h[c]).values, minlength=nk) for c in cols}
    groups = [np.flatnonzero(base_of_key == b) for b in np.unique(base_of_key)]
    W = np.zeros((N_BOOT, nk))
    for i in range(N_BOOT):
        for ks in groups:
            np.add.at(W[i], rng.choice(ks, len(ks)), 1)
    n = W @ cnt
    return {c: (W @ S[c]) / n for c in cols}


def tw_stats(res_a, kind, layout, unit=None, res_b=None):
    """Test week: MAE (people) of a with bootstrap std; with res_b also the paired difference
    MAE(a) - MAE(b), its std and P(a better)."""
    h = sub(res_a, kind, unit).holes
    h = h[h.layout == layout].copy()
    if not len(h):
        return {}
    cols = ["pred"]
    if res_b is not None:
        h["pred_b"] = res_b.holes.set_index("id").pred.reindex(h.id).values
        cols.append("pred_b")
    D = mae_boot(h, cols)
    out = dict(mae=float(np.abs(h.y - h.pred).mean()), mae_std=float(D["pred"].std()))
    if res_b is not None:
        d = D["pred"] - D["pred_b"]
        out.update(diff=float(np.abs(h.y - h.pred).mean() - np.abs(h.y - h.pred_b).mean()),
                   diff_std=float(d.std()), p_better=float((d < 0).mean()))
    return out


CAMS = {"Fri": ("cam_B", "cam_G"), "Sat": ("cam_D",)}
TW_CAMS = {"Fri": ("cam_D",), "Sat": ("cam_B", "cam_G")}


# ---------------------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------------------
def baselines(R, Rtw, kind):
    say(f"\n## Baselines, {kind}: ratio +- bootstrap std (harness) / MAE +- std (test week)")
    say("method      | E2 Fri all | E2 Fri cam_B | E2 Fri cam_G | E1 Sat cam_D | E3a Sep18 D MAE | E3b Sep19 B+G MAE | E3b B | E3b G")
    for name, key in (("reference", "ref" if kind == "hidden" else "hf:ref"), ("v1", "v1"), ("v2", "v2")):
        r, t = R[key], Rtw[key]
        cells = [ratio_stats(r, kind, "Fri"), ratio_stats(r, kind, "Fri", "cam_B"),
                 ratio_stats(r, kind, "Fri", "cam_G"), ratio_stats(r, kind, "Sat", "cam_D")]
        tw = [tw_stats(t, kind, "Fri"), tw_stats(t, kind, "Sat"), tw_stats(t, kind, "Sat", "cam_B"),
              tw_stats(t, kind, "Sat", "cam_G")]
        say(f"{name:11s} | " + " | ".join(f"{p:.3f} +- {s:.3f}" for p, s in cells) + " | "
            + " | ".join(f"{x['mae']:.2f} +- {x['mae_std']:.2f}" for x in tw))


def candidates(R, Rtw, kind, names, base="v2", Rnd=None):
    say(f"\n## Candidates, {kind}, against {base} (diff = candidate - {base}; negative = better)")
    say("candidate                          | E1 Sat D ratio | diff, P(better) | E2 Fri ratio | diff, P(better) | "
        "E2 B / G ratio | E3a Sep18 D: MAE, diff, P(better) | E3b Sep19 B+G: MAE, diff, P(better) | supp. next_day Sat / Fri")
    rows = []
    for n in names:
        if n not in R:
            continue
        r, t = R[n], Rtw.get(n)
        sat, fri = ratio_stats(r, kind, "Sat")[0], ratio_stats(r, kind, "Fri")[0]
        ds = paired(r, R[base], kind, "Sat")
        df = paired(r, R[base], kind, "Fri")
        b_, g_ = ratio_stats(r, kind, "Fri", "cam_B")[0], ratio_stats(r, kind, "Fri", "cam_G")[0]
        if t is not None:
            ta, tb = tw_stats(t, kind, "Fri", res_b=Rtw[base]), tw_stats(t, kind, "Sat", res_b=Rtw[base])
        else:
            ta = tb = dict(mae=np.nan, diff=np.nan, p_better=np.nan)
        nd = ""
        if Rnd is not None and n in Rnd:
            nd = f"{ratio_stats(Rnd[n], kind, 'Sat')[0]:.3f} / {ratio_stats(Rnd[n], kind, 'Fri')[0]:.3f}"
        say(f"{n:34s} | {sat:.3f} | {ds[0]:+.3f}, P={ds[2]:.2f} | {fri:.3f} | {df[0]:+.3f}, P={df[2]:.2f} | "
            f"{b_:.3f} / {g_:.3f} | {ta['mae']:.2f}, {ta['diff']:+.2f}, P={ta['p_better']:.2f} | "
            f"{tb['mae']:.2f}, {tb['diff']:+.2f}, P={tb['p_better']:.2f} | {nd}")
        rows.append(dict(name=n, sat=sat, sat_diff=ds[0], p_sat=ds[2], fri=fri, fri_diff=df[0], p_fri=df[2],
                         tw_fri_p=ta["p_better"], tw_sat_p=tb["p_better"]))
    return pd.DataFrame(rows)


def accept(row):
    """The rule of reports/round_04_designs.md, section 3."""
    ok_sat = row.p_sat >= 0.90
    ok_fri = (1 - row.p_fri) < 0.90
    ok_tw = all((1 - p) < 0.90 for p in (row.tw_fri_p, row.tw_sat_p) if np.isfinite(p))
    return ok_sat and ok_fri and ok_tw


def week_shift():
    """Ratios of each hidden camera to the cameras visible in both weeks, on prayer-aligned
    matched minutes: Sep 11 -> Sep 18 for cam_D, Sep 12 -> Sep 19 for cam_B and cam_G."""
    full, released, _ = ev.load_data()
    say("\n## Week shift of the partner relations (prayer-aligned matched minutes, sum ratios)")
    say("pair        | week 1 day | week 2 day | ratio wk1 | ratio wk2 | wk2 / wk1 | minutes")
    pairs = [("cam_D", c, "20260911_1100", "20260918_1100") for c in ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H")]
    pairs += [(u, c, "20260912_1100", "20260919_1100") for u in ("cam_B", "cam_G")
              for c in ("cam_A", "cam_C", "cam_E", "cam_F", "cam_H")]
    pairs += [("cam_B", "cam_G", "20260912_1100", "20260919_1100")]
    for u, c, w1, w2 in pairs:
        A, B = full[w1], released[w2]
        t2 = np.arange(1440)
        t1 = np.rint(ev.prayer_warp(B.day, A.day, t2)).astype(int)
        ok = (t1 >= 0) & (t1 < 1440)
        t1, t2 = t1[ok], t2[ok]
        y1, x1 = A.values[t1, ev.UI[u]], A.values[t1, ev.UI[c]]
        y2, x2 = B.values[t2, ev.UI[u]], B.values[t2, ev.UI[c]]
        m = np.isfinite(y1) & np.isfinite(x1) & np.isfinite(y2) & np.isfinite(x2)
        r1, r2 = y1[m].sum() / x1[m].sum(), y2[m].sum() / x2[m].sum()
        say(f"{u[-1]}/{c[-1]}         | {w1[:8]} | {w2[:8]} | {r1:.3f} | {r2:.3f} | {r2 / r1:.3f} | {m.sum()}")
    # the hidden relation itself between weeks 0 and 1 (the only weeks where D, B, G coexist)
    say("\nD/B and D/G (sum ratios) per recording, the relation the private board depends on:")
    for n, r in full.items():
        V = r.values
        for c in ("cam_B", "cam_G"):
            y, x = V[:, ev.UI["cam_D"]], V[:, ev.UI[c]]
            m = np.isfinite(y) & np.isfinite(x)
            if m.sum() > 30:
                say(f"  {n} {r.weekday[:3]} D/{c[-1]} = {y[m].sum() / x[m].sum():.3f}  ({m.sum()} min)")


def main():
    _, R = load_variants("both_weeks_jit")
    _, Rtw = load_variants("testweek")
    try:
        _, Rnd = load_variants("next_day_jit")
    except FileNotFoundError:
        Rnd = None
    for k in ("hidden", "hidden-future"):
        baselines(R, Rtw, k)
    week_shift()

    hid_pre = [n for n in H.PRE_REGISTERED if n != "ref"]
    hid_post = list(H.POST_HOC)
    best_pre = min(hid_pre, key=lambda n: R[n].table.loc["Sat", "hidden"])
    say(f"\nbest pre-registered hidden method on E1 (Saturday ratio): {best_pre}")
    for n in hid_pre + hid_post:
        for RR in (R, Rtw) + ((Rnd,) if Rnd else ()):
            if n in RR and "v2" in RR:
                RR[f"blend {n} + v2"] = H.blend(RR[n], RR["v2"], 0.5, kinds=("hidden",))
    tab = candidates(R, Rtw, "hidden", ["ref", "v1"] + hid_pre + hid_post
                     + [f"blend {best_pre} + v2"] + [f"blend {n} + v2" for n in hid_pre + hid_post if n != best_pre],
                     Rnd=Rnd)
    tab["accepted"] = tab.apply(accept, axis=1)
    say("\nhidden, acceptance (rule of round_04_designs.md):")
    say(tab[["name", "sat_diff", "p_sat", "fri_diff", "p_fri", "tw_fri_p", "tw_sat_p", "accepted"]].round(3).to_string(index=False))

    hf_names = sorted(n for n in R if n.startswith("hf:") and n != "hf:ref")
    for n in hf_names:
        for RR in (R, Rtw):
            if n in RR:
                RR[f"blend {n} + v2"] = H.blend(RR[n], RR["v2"], 0.5, kinds=("hidden-future",))
    tabf = candidates(R, Rtw, "hidden-future", ["hf:ref", "v1"] + hf_names + [f"blend {n} + v2" for n in hf_names])
    tabf["accepted"] = tabf.apply(accept, axis=1)
    say("\nhidden-future, acceptance (rule of round_04_designs.md):")
    say(tabf[["name", "sat_diff", "p_sat", "fri_diff", "p_fri", "tw_fri_p", "tw_sat_p", "accepted"]].round(3).to_string(index=False))
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(_out) + "\n")
    return R, Rtw, tab, tabf


if __name__ == "__main__":
    main()
