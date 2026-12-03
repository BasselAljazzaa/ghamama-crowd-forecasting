"""Round 5, tasks B and C: score every pre-registered candidate (reports/round_05_designs.md) and
re-judge the round 4 candidates under the new acceptance rule.

Run from the project root:  python methods/r5_bench.py
Needs the round 4 caches (cache/r4_hidden__{both_weeks_jit,testweek}.pkl, cache/v2__*__s0.pkl).
Writes reports/figures/round5_numbers.txt and cache/r5_bench.pkl.

Every candidate is spliced into v2: v2's predictions everywhere except the kind being judged.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import growth as G  # noqa: E402
from methods import hidden as H  # noqa: E402
from methods import r4_evidence as R4  # noqa: E402

OUT = os.path.join(ev.ROOT, "reports", "figures", "round5_numbers.txt")
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def v2_and_store(design):
    v2 = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"v2__{design}__fold_full__s0.pkl"))
    res, store = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r4_hidden__{design}.pkl"))
    return v2, res, store


def run_variants(design):
    """Results (spliced into v2) for every growth variant on one design, plus their logs."""
    v2, res4, store = v2_and_store(design)
    base = dict(zip(v2.holes.id, v2.holes.pred))
    f2 = {i: d["hf:v2hid:partner_fc"] for i, d in store.items() if "hf:v2hid:partner_fc" in d}
    out, logs = {}, {}
    for name in G.HIDDEN_VARIANTS:
        log = []
        r = ev.evaluate(lambda s, n=name, lg=log: G.GrowthHidden(base, hidden=n, hf="base", hf_base=f2, log=lg),
                        design=design)
        out[name] = H.splice(v2, r, kinds=("hidden",))
        logs[name] = log
    for name in ("C1", "C0", "base"):
        log = []
        r = ev.evaluate(lambda s, n=name, lg=log: G.GrowthHidden(base, hidden="base", hf=n, hf_base=f2, log=lg),
                        design=design)
        key = {"base": "F2"}.get(name, name)
        out[key] = H.splice(v2, r, kinds=("hidden-future",))
        logs[key] = log
    out["v2"] = v2
    # round 4 candidates, spliced into v2 the same way
    R = H.results_from_store(res4, store)
    for n, r in R.items():
        kind = "hidden-future" if n.startswith("hf:") else "hidden"
        out["r4:" + n] = H.splice(v2, r, kinds=(kind,))
    for n in list(R):
        kind = "hidden-future" if n.startswith("hf:") else "hidden"
        out[f"r4:blend {n} + v2"] = H.blend(out["r4:" + n], v2, 0.5, kinds=(kind,))
    out["F4"] = out["r4:blend hf:v2hid:partner_fc + v2"]
    # C2 (addendum of round_05_designs.md): 50/50 of the prayer family's partner move and F2
    p = os.path.join(ev.CACHE_DIR, f"r5_prayer_hf__{design}.pkl")
    if os.path.exists(p):
        res_p, store_p = pd.read_pickle(p)
        Rp = H.results_from_store(res_p, store_p)
        out["prayer_pfc"] = H.splice(v2, Rp["hf:prayer:partner_fc"], kinds=("hidden-future",))
        out["C2"] = H.blend(out["prayer_pfc"], out["F2"], 0.5, kinds=("hidden-future",))
    return out, logs


def judge(Rb, Rtw, name, kind, base="v2"):
    """All numbers of the new rule for one candidate."""
    r, b = Rb[name], Rb[base]
    sat = R4.ratio_stats(r, kind, "Sat")[0]
    fri = R4.ratio_stats(r, kind, "Fri")[0]
    ds = R4.paired(r, b, kind, "Sat")
    df = R4.paired(r, b, kind, "Fri")
    per = {u: R4.ratio_stats(r, kind, "Fri", u)[0] for u in ("cam_B", "cam_G")}
    row = dict(name=name, kind=kind, sat=sat, sat_diff=ds[0], sat_std=ds[1], p_sat=ds[2],
               fri=fri, fri_diff=df[0], fri_std=df[1], p_fri=df[2], fri_B=per["cam_B"], fri_G=per["cam_G"])
    if Rtw is not None and name in Rtw:
        for lay, tag in (("Fri", "e3a"), ("Sat", "e3b")):
            t = R4.tw_stats(Rtw[name], kind, lay, res_b=Rtw[base])
            row[f"{tag}_mae"], row[f"{tag}_diff"], row[f"{tag}_p"] = t["mae"], t["diff"], t["p_better"]
    harm = lambda d, s, p: (p < 0.20) or (d > 2 * s)
    row["c2_sat_better"] = bool(ds[0] < 0)
    row["c3_no_harm"] = not (harm(*ds) or harm(*df))     # E1 and E2 occur in the test; E3 do not
    return row


def table(rows, title):
    say(f"\n## {title}")
    say("candidate | E1 Sat ratio | diff vs v2 ± std, P(better) | E2 Fri ratio | diff ± std, P(better) | Fri B / G | "
        "E3a Sep18 D MAE diff, P | E3b Sep19 B+G MAE diff, P | cond.2 Sat better | cond.3 no clear harm")
    for r in rows:
        say(f"{r['name']} | {r['sat']:.3f} | {r['sat_diff']:+.3f} ± {r['sat_std']:.3f}, P={r['p_sat']:.2f} | "
            f"{r['fri']:.3f} | {r['fri_diff']:+.3f} ± {r['fri_std']:.3f}, P={r['p_fri']:.2f} | "
            f"{r['fri_B']:.3f} / {r['fri_G']:.3f} | "
            f"{r.get('e3a_diff', np.nan):+.2f}, P={r.get('e3a_p', np.nan):.2f} | "
            f"{r.get('e3b_diff', np.nan):+.2f}, P={r.get('e3b_p', np.nan):.2f} | "
            f"{'yes' if r['c2_sat_better'] else 'no'} | {'yes' if r['c3_no_harm'] else 'NO'}")


def main():
    Rb, logs = run_variants("both_weeks_jit")
    Rtw, logs_tw = run_variants("testweek")
    pd.to_pickle((Rb, logs, Rtw, logs_tw), os.path.join(ev.CACHE_DIR, "r5_bench.pkl"))

    say("# Round 5 bench numbers (every candidate spliced into v2; diff = candidate - v2)")
    say("E1 = both_weeks_jit Saturday layout (D hidden, B and G visible): occurs in the test (private board)")
    say("E2 = both_weeks_jit Friday layout (B + G hidden, D visible): occurs in the test (public board)")
    say("E3a/E3b = test week with D hidden while B, G absent / B + G hidden while D absent: do NOT occur (report only)")
    say("clear harm = P(better) < 0.20 or diff > 2 std on E1 or E2")

    # growth levels the methods used (what each variant believed)
    say("\n## What the growth methods estimated (hidden, per target recording; g = expected log growth vs history)")
    say("variant | target | camera | history day | own growth on other weekday | gap | expected growth | L = own/v2 | cover")
    for name in ("G1", "G3", "L1"):
        seen = set()
        for x in logs[name]:
            key = (x["rec"].split("@")[0], x["unit"])
            if key in seen or not x["rec"].endswith(("Fri", "Sat")):
                continue
            seen.add(key)
            say(f"{name} | {x['rec']} | {x['unit']} | {x['hist_day']} | {R4_pct(x['own_other'])} | "
                f"{100 * x['gap'] if x['gap'] is not None and np.isfinite(x['gap']) else float('nan'):+.1f} | "
                f"{R4_pct(x['g'])} | {x['L']:.3f} | {x['cover']:.2f}")
    # truth: actual growth of the hidden camera on the bench targets (what a perfect growth would be)
    say("\nActual log growth of the hidden camera on bench targets (truth, for reading the table above):")
    full, _, _ = ev.load_data()
    hist = G.day_grid(full.values())
    for day, hd, cam in (("2026-09-12", "2026-09-05", "cam_D"), ("2026-09-05", "2026-09-12", "cam_D"),
                         ("2026-09-11", "2026-09-04", "cam_B"), ("2026-09-04", "2026-09-11", "cam_B"),
                         ("2026-09-11", "2026-09-04", "cam_G"), ("2026-09-04", "2026-09-11", "cam_G")):
        g, n = G.log_growth(hist[day][1], day, hist[hd][1], hd, cam)
        say(f"  {cam} {day} vs {hd}: {R4_pct(g)} ({n} min)")

    hid_rows = [judge(Rb, Rtw, n, "hidden") for n in G.HIDDEN_VARIANTS]
    table(hid_rows, "Hidden: round 5 growth candidates (pre-registered)")
    r4h = ["r4:" + n for n in H.HIDDEN_METHODS if n != "ref"] + \
          ["r4:blend " + n + " + v2" for n in H.HIDDEN_METHODS if n != "ref"]
    r4h_rows = [judge(Rb, Rtw, n, "hidden") for n in r4h]
    table(r4h_rows, "Hidden: round 4 candidates re-judged under the new rule")

    hf_rows = [judge(Rb, Rtw, n, "hidden-future") for n in ("F2", "F4", "C1", "C0", "C2", "prayer_pfc") if n in Rb]
    table(hf_rows, "Hidden-future: round 4 partner move (F2), its blend (F4), round 5 C1 / C0 / C2 "
                   "(prayer_pfc = C2's prayer half alone, for reading C2)")
    if "C2" in Rb:
        d = R4.paired(Rb["C2"], Rb["F2"], "hidden-future", "Sat")
        say(f"C2 - F2 on E1 Saturday: {d[0]:+.3f} ± {d[1]:.3f}, P(C2 better) = {d[2]:.2f}")
        d = R4.paired(Rb["C2"], Rb["F2"], "hidden-future", "Fri")
        say(f"C2 - F2 on E2 Friday:   {d[0]:+.3f} ± {d[1]:.3f}, P(C2 better) = {d[2]:.2f}")
    r4f = sorted(n for n in Rb if n.startswith("r4:hf:") or n.startswith("r4:blend hf:"))
    r4f = [n for n in r4f if "hf:ref" not in n]
    table([judge(Rb, Rtw, n, "hidden-future") for n in r4f], "Hidden-future: every round 4 variant re-judged")

    # by horizon, Saturday, for the hidden-future candidates
    say("\n## Hidden-future by horizon, E1 Saturday (ratio)")
    for n in [x for x in ("v2", "F2", "F4", "C1", "C0", "C2") if x in Rb]:
        h = Rb[n].holes
        h = h[(h.kind == "hidden-future") & (h.layout == "Sat")]
        cells = []
        for a, b in ((1, 5), (6, 10), (11, 15)):
            m = (h.horizon >= a) & (h.horizon <= b)
            cells.append(f"{np.abs(h.y - h.pred)[m].sum() / np.abs(h.y - h.ref_score)[m].sum():.3f}")
        say(f"{n} | h1-5 {cells[0]} | h6-10 {cells[1]} | h11-15 {cells[2]}")

    # Saturday bench split by target (Sep 12 trained on week 0; Sep 5 trained on week 1)
    say("\n## E1 split by target day (hidden ratio; holes where own history exists vs all)")
    for n in ("v2", "G1", "G3", "L1", "M1", "r4:blend prayer + v2"):
        h = Rb[n].holes
        h = h[(h.kind == "hidden") & (h.layout == "Sat")]
        cells = []
        for tag in ("20260912", "20260905"):
            m = h.recording.str.startswith(tag)
            cells.append(f"{tag}: {np.abs(h.y - h.pred)[m].sum() / np.abs(h.y - h.ref_score)[m].sum():.3f}"
                         f" (bias {100 * (h.pred[m].sum() / h.y[m].sum() - 1):+.0f}%)")
        say(f"{n} | " + " | ".join(cells))
    # the same, only on holes where own history exists (G1 differs from v2 there)
    say("\n## E1, Sep 12 target, only the holes where own history (Sep 5) exists")
    hv = Rb["v2"].holes.set_index("id")
    hg = Rb["G1"].holes.set_index("id")
    m = ((hv.kind == "hidden") & (hv.layout == "Sat") & hv.recording.str.startswith("20260912")
         & (np.abs(hg.pred.reindex(hv.index) - hv.pred) > 1e-9))
    say(f"covered holes: {int(m.sum())} of {int(((hv.kind == 'hidden') & (hv.layout == 'Sat') & hv.recording.str.startswith('20260912')).sum())}")
    for n in ("v2", "G1", "G3", "L1", "M1"):
        h = Rb[n].holes.set_index("id").loc[m[m].index]
        say(f"{n} | ratio {np.abs(h.y - h.pred).sum() / np.abs(h.y - h.ref_score).sum():.3f} | "
            f"bias {100 * (h.pred.sum() / h.y.sum() - 1):+.0f}%")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(_out) + "\n")
    return Rb, Rtw, hid_rows, r4h_rows, hf_rows


def R4_pct(lg):
    try:
        return f"{100 * (np.exp(lg) - 1):+.1f}%" if lg is not None and np.isfinite(lg) else "n/a"
    except TypeError:
        return "n/a"


if __name__ == "__main__":
    main()
