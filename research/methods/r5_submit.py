"""Round 5: real-test predictions, the upload files, and their harness predictions.

Run from the project root (after methods/r5_bench.py and methods/r5_run_prayer_hf.py):
    python methods/r5_submit.py [--hf F2|C2] [--write] [--log]
Writes reports/figures/round5_submit.txt; with --write the three files in submissions/; with
--log their rows in submissions/prediction_log.csv (BEFORE upload).

Files (every row not listed is byte-identical to submissions/submission_v2.csv):
  probe_r5_friB_level.csv   Friday cam_B hidden rows x f, f = sum(own) / sum(v2) over Friday
                            B's hidden minutes, own = B on Sep 11 x B's expected Friday growth
                            (B's Saturday Sep 19 growth minus the Friday-to-Saturday gap)
  sub_r5_hf.csv             hidden-future rows replaced by the accepted method (--hf)
  sub_r5_full.csv           hidden rows = H6 (50/50 prayer-corrected least squares + v2) and
                            hidden-future rows as in sub_r5_hf.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from methods import growth as G  # noqa: E402
from methods import hidden as H  # noqa: E402

V2_FILE = os.path.join(ev.ROOT, "submissions", "submission_v2.csv")
OUT = os.path.join(ev.ROOT, "reports", "figures", "round5_submit.txt")
REAL_STORE = os.path.join(ev.CACHE_DIR, "r5_real_store.pkl")
_out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _out.append(s)


def real_store():
    """Every hidden / hidden-future variant of the `prayer` and `v2hid` families on the real test
    (fitted on all training days + released test rows, forward holes on views truncated at now)."""
    if os.path.exists(REAL_STORE):
        return pd.read_pickle(REAL_STORE)
    store = {}
    ev.make_submission(lambda s: H.HiddenAlgorithm(s, store=store, partner_fc=True, hf_models=("prayer", "v2hid")))
    pd.to_pickle(store, REAL_STORE)
    return store


class PartnerMoveHF:
    """Hidden-future = w x (prayer family's partner move) + (1 - w) x (v2's hidden model's partner
    move, F2). w = 0.5 is C2, w = 0 is F2. Other kinds: the reference. Used for the scramble audit
    of exactly the code that fills the upload's hidden-future rows."""

    def __init__(self, seed=0, w=0.5):
        self.w = w
        fams = ("prayer", "v2hid") if w > 0 else ("v2hid",)
        self.h = H.HiddenAlgorithm(seed, store={}, partner_fc=True, hf_models=fams)

    def fit(self, train):
        self.h.fit(train)
        return self

    def predict(self, rec, holes):
        self.h.store = {}
        self.h.predict(rec, holes)
        pred = holes["reference"].values.astype(float).copy()
        hf = (holes.kind == "hidden-future").values
        for i in np.flatnonzero(hf):
            d = self.h.store[holes.id.values[i]]
            pv = d["hf:prayer:partner_fc"] if self.w > 0 else 0.0
            pred[i] = self.w * pv + (1 - self.w) * d["hf:v2hid:partner_fc"]
        return pred


def growth_log_real(v2):
    """L1 on the real test: the level factors and growths per hidden camera."""
    log = []
    ev.make_submission(lambda s: G.GrowthHidden(dict(v2), hidden="L1", hf="base", log=log))
    return pd.DataFrame(log)


def implied_growth(pred: pd.Series, holes, day, rec, cam, hist_day):
    """Median ratio of predictions to the camera's smoothed curve a week earlier (aligned)."""
    full, _, _ = ev.load_data()
    hist = G.day_grid(full.values())
    g = holes[(holes.recording == rec) & (holes.unit == cam) & (holes.kind == "hidden")]
    t = g.minute_of_day.values.astype(int)
    th = np.rint(ev.prayer_warp(day, hist_day, t)).astype(int)
    S = G.smooth(hist[hist_day][1][:, [ev.UI[cam]]])[th, 0]
    ok = np.isfinite(S) & (S >= 1)
    p = pred.reindex(g.id).values
    return float(np.median(p[ok] / S[ok])), float(p.mean())


def harness_rows(hf_choice):
    """Harness predictions (design "recommended": forecast + missing from the test week, hidden +
    hidden-future from both_weeks_jit) for v2 and the three files."""
    Rb, _, _, _ = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r5_bench.pkl"))
    v2b = Rb["v2"]
    v2tw = pd.read_pickle(os.path.join(ev.CACHE_DIR, "v2__testweek__fold_full__s0.pkl"))
    # probe: v2 with L1's predictions on the Friday cam_B hidden holes only
    h = v2b.holes.copy()
    l1 = Rb["L1"].holes.set_index("id").pred
    m = ((h.kind == "hidden") & (h.layout == "Fri") & (h.unit == "cam_B")).values
    h.loc[m, "pred"] = l1.reindex(h.id[m]).values
    probe = ev.Result(ev.score_table(h), h, v2b.design, 0, v2b.ref_mode)
    hfr = Rb[hf_choice]
    full = H.splice(Rb["r4:blend prayer + v2"], hfr, kinds=("hidden-future",))

    def rec(res_b):
        return ev.combine_kinds({"forecast": v2tw, "missing": v2tw, "hidden": res_b, "hidden-future": res_b},
                                "recommended")
    return {"v2": rec(v2b), "probe": rec(probe), "hf": rec(H.splice(v2b, hfr, kinds=("hidden-future",))),
            "full": rec(full), "probe_bw": probe, "v2_bw": v2b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="F2")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--audit", action="store_true", help="scramble audit of the hidden-future method on the real test")
    a = ap.parse_args()
    if a.audit:
        w = 0.5 if a.hf == "C2" else 0.0
        aud = ev.scramble_audit(lambda s: PartnerMoveHF(s, w), real=True)
        say(f"# Scramble audit on the real test, hidden-future method {a.hf}")
        say(aud.to_string(index=False))
        with open(OUT.replace(".txt", "_audit.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(_out) + "\n")
        return
    _, _, holes = ev.load_data()
    v2 = pd.read_csv(V2_FILE).set_index("id").people
    assert v2.index.equals(pd.Index(holes.id))

    # ---------------- probe factor for Friday B ----------------
    lg = growth_log_real(v2)
    say("# Real test: growth level factors (L1 = own history x own growth, against v2's level)")
    say(lg[["rec", "unit", "hist_day", "own_other", "gap", "g", "L", "cover"]].round(4).to_string(index=False))
    rowB = lg[(lg.rec == "20260918_1100") & (lg.unit == "cam_B")].iloc[0]
    f_level = float(rowB.L)
    # the brief's version: B's expected Friday growth / D's Friday growth
    full, released, _ = ev.load_data()
    hist = G.day_grid(full.values())
    gD, _ = G.log_growth(released["20260918_1100"].values, "2026-09-18", hist["2026-09-11"][1], "2026-09-11", "cam_D")
    f_growth = float(np.exp(rowB.g - gD))
    say(f"\nFriday B factor, level-matched (used): f = {f_level:.4f}")
    say(f"Friday B factor, brief's growth ratio exp(g_B {rowB.g:+.4f} - g_D {gD:+.4f}) = {f_growth:.4f}")

    # ---------------- implied growth of each file's hidden cameras ----------------
    store = real_store()
    ids = holes.id.values
    hidk = (holes.kind == "hidden").values
    hfk = (holes.kind == "hidden-future").values
    prayer = pd.Series({i: store[i]["prayer"] for i in ids[hidk]})
    h6 = 0.5 * prayer + 0.5 * v2.reindex(prayer.index)
    f2 = pd.Series({i: store[i]["hf:v2hid:partner_fc"] for i in ids[hfk]})
    c2 = 0.5 * pd.Series({i: store[i]["hf:prayer:partner_fc"] for i in ids[hfk]}) + 0.5 * f2
    hf_new = {"F2": f2, "C2": c2}[a.hf]
    say("\n# What each method implies on the real test (median ratio to the same camera a week earlier, aligned; mean level)")
    for name, s in (("reference", holes.set_index("id").reference), ("v2", v2), ("prayer", prayer), ("H6", h6)):
        cells = []
        for day, rec, cam, hd in (("2026-09-19", "20260919_1100", "cam_D", "2026-09-12"),
                                  ("2026-09-18", "20260918_1100", "cam_B", "2026-09-11"),
                                  ("2026-09-18", "20260918_1100", "cam_G", "2026-09-11")):
            r, mlev = implied_growth(s, holes, day, rec, cam, hd)
            cells.append(f"{cam[-1]} {rec[6:8]}: {100 * (r - 1):+.1f}% (mean {mlev:.1f})")
        say(f"{name:9s} | " + " | ".join(cells))
    for name, s in (("v2", v2), ("F2", f2), ("C2", c2)):
        for rec in ("20260918_1100", "20260919_1100"):
            m = hfk & (holes.recording == rec).values
            say(f"hidden-future mean level, {name}, {rec[:8]}: {s.reindex(ids[m]).mean():.2f}")

    # ---------------- build the files ----------------
    files = {}
    p = v2.copy()
    mB = ((holes.recording == "20260918_1100") & (holes.unit == "cam_B") & (holes.kind == "hidden")).values
    p[ids[mB]] = (v2[ids[mB]] * f_level).values
    files["probe_r5_friB_level.csv"] = p
    p = v2.copy()
    p[hf_new.index] = hf_new.values
    files["sub_r5_hf.csv"] = p
    p = v2.copy()
    p[hf_new.index] = hf_new.values
    p[h6.index] = h6.values
    files["sub_r5_full.csv"] = p
    say("\n# Files (rows changed against submission_v2.csv)")
    for name, s in files.items():
        s = s.round(3)
        assert len(s) == 4457 and s.index.is_unique and np.isfinite(s).all() and (s >= 0).all()
        diff = holes.assign(new=s.reindex(holes.id).values, old=v2.reindex(holes.id).values)
        ch = diff[np.abs(diff.new - diff.old) > 5e-4]
        say(f"{name}: {len(ch)} rows changed: " + ", ".join(
            f"{k[0][6:8]} {k[1]} {k[2]} {n}" for k, n in ch.groupby(["recording", "kind", "unit"]).size().items()))
        files[name] = s
        if a.write:
            out = pd.DataFrame({"id": holes.id.values, "people": s.reindex(holes.id).values})
            out.to_csv(os.path.join(ev.ROOT, "submissions", name), index=False, lineterminator="\n")

    # ---------------- harness predictions ----------------
    R = harness_rows(a.hf)
    say("\n# Harness predictions (design recommended), score Fri / Sat / All, and the changed kind")
    for k, r in R.items():
        t = r.table
        say(f"{k:9s} | {t.loc['Fri', 'score']:.4f} / {t.loc['Sat', 'score']:.4f} / {t.loc['All', 'score']:.4f} | "
            f"hidden Fri {t.loc['Fri', 'hidden']:.3f} Sat {t.loc['Sat', 'hidden']:.3f} | "
            f"hidden-future Fri {t.loc['Fri', 'hidden-future']:.3f} Sat {t.loc['Sat', 'hidden-future']:.3f}")
    if a.log:
        notes = {
            "probe": f"ROUND 5 probe: v2 with only Friday cam_B hidden rows x {f_level:.4f} (B's own Friday level "
                     "from its Sep 19 growth minus the Fri-Sat gap); score change x 4 = change in Friday hidden ratio; "
                     "harness: v2 with L1 on Friday B; logged BEFORE upload",
            "hf": f"ROUND 5: v2 with hidden-future rows = {a.hf} (partner move{', 50/50 with prayer family' if a.hf == 'C2' else ''}); "
                  "score change x 4 = change in Friday hidden-future ratio; logged BEFORE upload",
            "full": f"ROUND 5 candidate: v2 + hidden H6 (50/50 prayer-corrected LS + v2) + hidden-future {a.hf}; "
                    "logged BEFORE upload",
        }
        for k, fname in (("probe", "probe_r5_friB_level.csv"), ("hf", "sub_r5_hf.csv"), ("full", "sub_r5_full.csv")):
            ev.log_prediction(fname, R[k], note=notes[k] + "; harness design recommended")
        say("logged 3 rows in submissions/prediction_log.csv")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(_out) + "\n")


if __name__ == "__main__":
    main()
