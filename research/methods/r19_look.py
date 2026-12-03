"""Round 19: first look at the test week's block levels (analysis only, nothing written but stdout)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from methods import r14_common as C
import evaluation as ev
full, rel, h = ev.load_data()
safe = pd.read_csv(os.path.join(ev.ROOT, "submissions", "sub_r14_fri_jumua.csv")).set_index("id").people
FRI, SAT = C.FRI, C.SAT
P = {r: ev.prayer_times(v.day) for r, v in {**full, **rel}.items()}
cams = ["cam_A", "cam_B", "cam_C", "cam_D", "cam_E", "cam_F", "cam_G", "cam_H"]
def blocks(V):
    ok = np.isfinite(V[:, :8]).any(1)
    m = np.flatnonzero(ok)
    br = np.flatnonzero(np.diff(m) > 1)
    st = np.r_[m[0], m[br + 1]]; en = np.r_[m[br], m[-1]]
    return list(zip(st, en))
for r in [FRI, SAT]:
    V = rel[r].values
    print("\n##", r, "prayers", {k: round(v) for k, v in P[r].items()})
    for a, e in blocks(V):
        mm = np.nanmean(V[a:e + 1, :8], 0)
        print(f"{a:5d}-{e:5d} ({a//60:02d}:{a%60:02d}) n={e-a+1:3d} " + " ".join(f"{c[-1]}={x:6.1f}" for c, x in zip(cams, mm)))
# safe pick Friday B/G hidden per block
hh = h[(h.recording == FRI) & (h.kind == "hidden")].copy()
hh["p"] = safe.reindex(hh.id).values
print("\n## safe pick Friday hidden block means")
V = rel[FRI].values
for a, e in blocks(V):
    q = hh[(hh.minute_of_day >= a) & (hh.minute_of_day <= e)]
    b = q[q.unit == "cam_B"].p.mean(); g = q[q.unit == "cam_G"].p.mean()
    d = np.nanmean(V[a:e+1, ev.UI["cam_D"]]); E = np.nanmean(V[a:e+1, ev.UI["cam_E"]])
    print(f"{a:5d}-{e:5d} B={b:6.2f} G={g:6.2f}  0.8581*D={0.8581*d:6.2f}  0.0312*E={0.0312*E:6.2f}  B/D={b/d:.3f}")
# training days block-level ratios B/D, G/E
for r, rec in full.items():
    V = rec.values
    print("\n## train", r, rec.weekday)
    t = np.flatnonzero(np.isfinite(V[:, 0]))
    for a in range(t[0], t[-1], 30):
        sl = slice(a, a + 30)
        B, D, G, E = (np.nanmean(V[sl, ev.UI[c]]) for c in ["cam_B", "cam_D", "cam_G", "cam_E"])
        A, F = (np.nanmean(V[sl, ev.UI[c]]) for c in ["cam_A", "cam_F"])
        print(f"{a//60:02d}:{a%60:02d} B={B:6.1f} D={D:6.1f} G={G:5.1f} E={E:6.1f} A={A:6.1f} B/D={B/D:.3f} G/E*100={100*G/E:.2f} B/A*100={100*B/A:.2f}")
