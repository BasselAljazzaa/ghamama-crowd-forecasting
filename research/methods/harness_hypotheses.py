"""Round 3, task A, hypotheses 2 and 4 (evidence for reports/round_03_report.md).

H2: does one event dominate the harness missing score? (Friday layout of both_weeks_jit;
    an event = one camera gap on one base day, pooled over the five jitter copies)
H4: are the real test gaps like the harness gaps? (how much the partner camera bends away from
    its own straight line during the gap, real Sep 18/19 gaps vs harness vs test-week gaps)
Run from the project root after the harness results are cached:
    python methods/harness_hypotheses.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, evaluation as ev
from methods.missing import MissingAlgorithm, gap_bounds, helper_ratio, line
pd.set_option("display.width", 220)
L = lambda k: pd.read_pickle(f"cache/{k}__both_weeks_jit__fold_full__s0.pkl").holes
g, v1, v2 = L("miss_group"), L("v1r2"), L("v2")
h = g[g.kind == "missing"][["id", "recording", "layout", "unit", "minute_of_day", "y", "ref_score", "cycle", "pred"]].rename(columns={"pred": "group"})
h["v1"] = v1.set_index("id").pred.reindex(h.id).values; h["v2"] = v2.set_index("id").pred.reindex(h.id).values
h["base"] = h.recording.str.replace(r"[+-]\d+$", "", regex=True)
h = h.sort_values(["recording", "unit", "minute_of_day"])
h["gap"] = (h.groupby(["recording", "unit"]).minute_of_day.diff() != 1).cumsum()
for c in ["ref_score", "group", "v1", "v2"]: h["e_" + c] = (h.y - h[c]).abs()
print("== H2: concentration (Fri layout, events = same base day, camera, cycle, pooled over jitters) ==")
h["crank"] = h.groupby("recording").cycle.rank(method="dense").astype(int)
h["day"] = h.base.str.split("@").str[0]
f = h[h.layout == "Fri"]
ev_ = f.groupby(["day", "unit", "crank"]).agg(n=("y", "size"), e_ref=("e_ref_score", "sum"), e_group=("e_group", "sum"), e_v1=("e_v1", "sum"), e_v2=("e_v2", "sum"))
ev_["gain_group"] = ev_.e_ref - ev_.e_group; ev_["gain_v1"] = ev_.e_ref - ev_.e_v1; ev_["gain_v2"] = ev_.e_ref - ev_.e_v2
tot = ev_[["e_ref", "gain_group", "gain_v1", "gain_v2"]].sum()
print("events:", len(ev_), "total ref error", round(tot.e_ref), "gains group/v1/v2", tot[["gain_group", "gain_v1", "gain_v2"]].round(0).to_dict())
for col in ["e_ref", "gain_group", "gain_v1", "gain_v2"]:
    s = ev_[col].sort_values(ascending=False)
    print(f"  {col}: top1 {s.iloc[0]/s.sum():.2f}  top3 {s.iloc[:3].sum()/s.sum():.2f}  top5 {s.iloc[:5].sum()/s.sum():.2f}  (share of total)")
top = ev_.sort_values("gain_group", ascending=False).head(6).copy()
top["t"] = [f"{int(m)//60:02d}:{int(m)%60:02d}" for m in f.groupby(["day", "unit", "crank"]).minute_of_day.min().reindex(top.index)]
print(top.round(0))
# ratio without the top event(s)
for drop in [0, 1, 3]:
    k = ev_.sort_values("gain_group", ascending=False).iloc[drop:]
    print(f"  without top {drop} group-gain events: group {k.e_group.sum()/k.e_ref.sum():.3f}  v1 {k.e_v1.sum()/k.e_ref.sum():.3f}  v2 {k.e_v2.sum()/k.e_ref.sum():.3f}")
print("ratios per base day (Fri):"); print(f.groupby("base")[["e_ref_score", "e_group", "e_v1", "e_v2"]].sum().pipe(lambda d: d[["e_group", "e_v1", "e_v2"]].div(d.e_ref_score, axis=0)).round(3))

print("\n== H4: partner movement during real test gaps vs harness gaps ==")
full, rel, holes = ev.load_data()
m = MissingAlgorithm("group").fit(ev.real_fold().train)
def gap_stats(V, gaps):
    out = []
    for u, a, b in gaps:
        for c in m.helpers.get(u, [])[:1]:
            ts = np.arange(a + 1, b)
            if not (np.isfinite(V[a, ev.UI[c]]) and np.isfinite(V[b, ev.UI[c]])): continue
            hr = helper_ratio(V, [c], a, b, ts, 1)
            x = V[ts, ev.UI[c]]; ln = line(V[:, ev.UI[c]], a, b, ts, 1)
            ok = np.isfinite(hr)
            if ok.any():
                out.append(dict(unit=u, partner=c, L=b - a - 1, abs_logratio=np.nanmean(np.abs(np.log(hr[ok]))),
                                partner_dev_rel=np.nanmean(np.abs(x - ln)[ok]) / np.nanmean(ln[ok]), level=np.nanmean(ln[ok])))
    return pd.DataFrame(out)
def gaps_of(V, hh):
    gs = set()
    for x in hh.itertuples():
        a, b = gap_bounds(V[:, ev.UI[x.unit]], int(x.minute_of_day)); 
        if a is not None and b is not None: gs.add((x.unit, a, b))
    return sorted(gs)
rows = []
for lay, rname in ev.LAYOUTS.items():
    V = rel[rname].values; hh = holes[(holes.recording == rname) & (holes.kind == "missing") & holes.unit.isin(["cam_A", "cam_E", "cam_F", "cam_B", "cam_G"])]
    st = gap_stats(V, gaps_of(V, hh)); st["where"] = f"real {lay} ({rname[:8]})"; rows.append(st)
for f_ in ev.build_folds("both_weeks_jit"):
    for t in f_.targets:
        if t.view.name.endswith(("-2", "-1", "+1", "+2")): continue   # jitter 0 only
        hh = t.holes[(t.holes.kind == "missing") & t.holes.unit.isin(["cam_A", "cam_E", "cam_F", "cam_B", "cam_G"])]
        st = gap_stats(t.view.values, gaps_of(t.view.values, hh)); st["where"] = f"harness {t.layout} ({t.view.name.split('@')[0][:8]})"; rows.append(st)
for f_ in ev.build_folds("testweek"):
    t = f_.targets[0]
    if "#S" not in t.view.name: continue
    hh = t.holes[(t.holes.kind == "missing") & t.holes.unit.isin(["cam_A", "cam_E", "cam_F", "cam_B", "cam_G"])]
    st = gap_stats(t.view.values, gaps_of(t.view.values, hh)); st["where"] = f"testweek {t.layout}"; rows.append(st)
S_ = pd.concat(rows)
print(S_.groupby("where").agg(gaps=("L", "size"), mean_len=("L", "mean"), partner_abs_logratio=("abs_logratio", "mean"),
                              partner_dev_rel=("partner_dev_rel", "mean"), partner_level=("level", "mean")).round(3))
print(S_[S_.unit.isin(["cam_A", "cam_E"])].groupby("where").agg(gaps=("L", "size"), partner_abs_logratio=("abs_logratio", "mean"), level=("level", "mean")).round(3))
