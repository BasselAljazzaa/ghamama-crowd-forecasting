"""Round 46 section 4a/b: the Saturday Maghrib cycle (now 1119) and the Friday 18:33 cycle (now 1113): A/E/F forecast rows,
level at now (= the forecast reference, last released value), v2, F1 at x1.5 / x3, ratio to the level at now."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

def main():
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))  # noqa: E731
    full, rel, h = ev.load_data()
    rd = lambda f: pd.read_csv(os.path.join("submissions", f)).set_index("id").people
    v2, p1, p2 = rd("submission_v2.csv"), rd("sub_r46_pick1_final.csv"), rd("sub_r46_pick2_final.csv")
    g15, gopt, noi = rd("sub_r41_fri_flow_g15.csv"), rd("sub_r42_fri_flow_gopt.csv"), rd("sub_r40_fri_flow_noisha.csv")
    for rec, now, files in (("20260919_1100", 1119, (("pick 1 (x1.5)", p1), ("pick 2 (x3)", p2))),
                            ("20260918_1100", 1113, (("noIsha x1 (0.711)", noi), ("g15 (0.706)", g15), ("gopt x3 (0.702)", gopt)))):
        g = h[(h.recording == rec) & (h.kind == "forecast") & (h.now_minute_of_day == now) & h.unit.isin(["cam_A", "cam_E", "cam_F"])].copy()
        day = g.day.iloc[0]
        mg = ev.prayer_times(day)["maghrib"]
        say(f"\n## {rec} now {now} (Maghrib adhan {mg:.1f}; now = adhan + {now - mg:.1f}; window adhan + {now + 1 - mg:.0f} .. + {now + 15 - mg:.0f})")
        g["last"] = g.reference
        g["v2"] = v2.reindex(g.id).values
        for nm, f in files:
            g[nm] = f.reindex(g.id).values
        for u, q in g.groupby("unit"):
            q = q.sort_values("horizon")
            say(f"  {u}: level at now {q['last'].iloc[0]:.1f}; by horizon (v2 | " + " | ".join(nm for nm, _ in files) + ") as x level at now:")
            say("     " + "  ".join(f"h{int(r.horizon)}: {r.v2 / r['last']:.2f}|" + "|".join(f"{r[nm] / r['last']:.2f}" for nm, _ in files)
                                  for _, r in q.iterrows() if int(r.horizon) in (1, 3, 5, 8, 10, 12, 15)))
            say(f"     window mean / level at now: v2 {q.v2.mean() / q['last'].iloc[0]:.2f}; " + "; ".join(
                f"{nm} {q[nm].mean() / q['last'].iloc[0]:.2f}" for nm, _ in files))
        tot = {nm: float(g[nm].sum()) for nm, _ in files}
        say(f"  cycle sums (A/E/F, 45 rows): level at now x15 {g['last'].sum():.0f}, v2 {g.v2.sum():.0f}; " + "; ".join(
            f"{nm} {s:.0f} ({s - g.v2.sum():+.0f} vs v2)" for nm, s in tot.items()))
    # Saturday released rows around the Asr and Maghrib adhan vs Sat 12 (timing)
    say("\n## Saturday 19 vs Saturday 12 (and Fri 18 vs Fri 11): A+E+F around the Asr and Maghrib adhan (released minutes), x mean of adhan-20..-10")
    pairs = (("20260919_1100", "2026-09-19", "20260912_1100"), ("20260918_1100", "2026-09-18", "20260911_1100"))
    for rec, day, trrec in pairs:
        V = rel[rec].values
        T = full[trrec].values
        tday = full[trrec].day
        for pr in ("asr", "maghrib"):
            a, at = ev.prayer_times(day)[pr], ev.prayer_times(tday)[pr]
            cols = [ev.UI[c] for c in ("cam_A", "cam_E", "cam_F")]
            def curve(M, adh):
                out = {}
                base = np.nanmean(M[int(round(adh - 20)):int(round(adh - 9)), :][:, cols].sum(1)) if np.isfinite(M[int(round(adh - 20)):int(round(adh - 9)), :][:, cols]).all(1).any() else np.nan
                for off in range(-20, 61, 4):
                    t = int(round(adh + off))
                    x = M[t:t + 4][:, cols]
                    ok = np.isfinite(x).all(1)
                    out[off] = x[ok].sum(1).mean() / base if ok.any() and np.isfinite(base) else np.nan
                return out
            c, ct = curve(V, a), curve(T, at)
            say(f"  {day} {pr}: offset from adhan (4-min means) test | training same weekday")
            say("     " + "  ".join(f"{o:+d}: {c[o]:.2f}|{ct[o]:.2f}" if np.isfinite(c[o]) else f"{o:+d}: --|{ct[o]:.2f}" for o in c))
    open(os.path.join("reports", "figures", "round46_maghrib.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")

if __name__ == "__main__":
    main()
