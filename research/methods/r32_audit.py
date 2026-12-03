"""Round 32: causality audit of the one-crowd forecast (compose sources fc:R32CROWDFRI / fc:R32CROWDSAT).
v2 refitted on the real fold; its forecasts recomputed with every value after each `now` scrambled (x U(0.2, 5), 10%
removed) and given to the model UNtruncated; the last value recomputed from the same scrambled view with
evaluation.last_value. The one-crowd values built from these must equal the file values.  python methods/r32_audit.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import evaluation as ev
from methods import compose as CP
from methods.r28_files import scrambler


def main():
    from baselines import V2Algorithm
    f = ev.real_fold()
    a = V2Algorithm(0).fit(f.train)
    out = []
    for t in f.targets:
        h = t.holes[(t.holes.kind == "forecast")].reset_index(drop=True)
        tt = ev.Target(t.view, None, h, t.layout)
        clean = ev.predict_target(a, tt)
        sc = scrambler(7)
        scr = ev.predict_target(a, tt, view_fn=sc)
        # last value from a scrambled view, per now
        lv = np.full(len(h), np.nan)
        for now, g in h.groupby("now_minute_of_day"):
            v = sc(t.view, int(now))
            for i in g.index:
                lv[i] = ev.last_value(v.values[:, ev.UI[h.at[i, "unit"]]], int(now), ev.FORECAST_MAX_AGE)[0]
        hh = h.copy()
        hh["reference"] = lv
        q0 = CP.r32_crowd_frame(pd.Series(np.round(clean, 3), index=h.id), h, (t.view.name,))
        q1 = CP.r32_crowd_frame(pd.Series(np.round(scr, 3), index=h.id), hh, (t.view.name,))
        d_v2 = float(np.abs(clean - scr).max())
        d_ref = float(np.nanmax(np.abs(lv - h.reference.values)))
        d = float(np.abs(q0.set_index("id").crowd - q1.set_index("id").crowd.reindex(q0.id).values).max())
        filev = pd.read_csv(os.path.join(ev.ROOT, "submissions",
                                         "sub_r32_fri_crowd.csv" if t.layout == "Fri" else "sub_r32_sat_mh_crowd_hedge.csv")).set_index("id").people
        d_file = float(np.abs(np.round(q0.crowd.values, 3) - filev.reindex(q0.id).values).max())
        out.append((t.view.name, len(q0), d_v2, d_ref, d, d_file))
        print(f"{t.view.name}: rows {len(q0)}; max |change| v2 {d_v2:.1e}, last value {d_ref:.1e}, one-crowd {d:.1e}; "
              f"rebuilt vs file {d_file:.1e}")
    assert all(x[2] == 0 and x[3] == 0 and x[4] == 0 and x[5] < 5e-4 for x in out)
    print("AUDIT PASSED")


if __name__ == "__main__":
    main()
