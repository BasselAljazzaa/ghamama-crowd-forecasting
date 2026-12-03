"""
Round 44: the "final" build. One command once I say "final"; tested beforehand on a throw-away copy of the package.

    python methods/r44_final.py <package folder> [--rest none|p2|both] [--rest-k 0.95] [--missnet none|p2|both] [--hfg none|both]

Picks (ledger reports/final_ledger.md):
  pick 1 = noIsha F1 with gains x 1.5 (g15) on Saturday + I-M missing line, D level as today (H6LVALL, AFR / v2 HF)
  pick 2 = F1 x 3.0 on Saturday + I-M missing line + today's D hedge (H21SD at v2 x 1.07, causal HF growth hedge)
  optional board-test changes, applied to Saturday rows exactly as on the Friday test file:
    --rest     REST-class forecast rows x rest-k (round 44 test 1 / 2)        none | p2 (pick 2 only) | both
    --missnet  A/E/F missing rows = 50/50 X22 + camera-network fill (test 3)  none | p2 | both
    --hfg      D hidden-future rows x exp(0.75 x 1.5 x m1) (test 4)           none | both
Steps:
  1. methods/compose.py: a marked block (# >>> R44 FINAL ... # <<< R44 FINAL) with the Saturday sources and the two SPECS
     entries sub_r44_final_pick1.csv / sub_r44_final_pick2_hedge.csv; both files written to submissions/ and re-checked
     byte for byte; their Friday rows must equal those of the current package files (so each shows 0.734 on upload).
  2. <pkg>/methods/compose_final.py: the F1 block replaced by the same sources (self-contained); SPECS = the two files.
     <pkg>/build.py step 7c: the F1 causality audit for every F1 source of the picks (and for HF-g if used).
     <pkg>/methods/netfill.py: the camera-network fill (only if --missnet is used).
  3. <pkg>/expected/: old files moved to cache/r44/expected_replaced/, the two new files copied in.
  4. README.md / COMPLIANCE.md: the file names replaced; a "Final changes (round 44)" section rewritten (my "AI
     assistants" section is kept).
Then run:  python methods/r40_package_check.py <package folder>
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PICK1, PICK2 = "sub_r46_pick1_final.csv", "sub_r46_pick2_final.csv"   # round 46 names (r44 base pair: fixed specs)
OLD = ("sub_r40_sat_m_flow_noisha.csv", "sub_r40_sat_mh_flow_noisha_hedge.csv")


def opts():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("--rest", default="none", choices=("none", "p2", "both"))
    ap.add_argument("--rest-k", type=float, default=0.95)
    ap.add_argument("--missnet", default="none", choices=("none", "p2", "both"))
    ap.add_argument("--hfg", default="none", choices=("none", "both"))
    ap.add_argument("--hfog", default="none", choices=("none", "shrunk"),
                    help="round 46: HF-OG on the Saturday D hidden-future rows of both picks (K0 30, clip 0.30), last adjustment")
    ap.add_argument("--d1", type=float, default=1.0, help="pick 1 hidden-D level, x pick 1's H6LVALL level (1.00 = today)")
    ap.add_argument("--d2", type=float, default=None,
                    help="pick 2 hidden-D level, x pick 1's H6LVALL level; default = today's hedge (v2 x 1.07 = x1.106)")
    ap.add_argument("--damp", default="none", choices=("none", "p2", "both"),
                    help="round 46: Saturday Maghrib-cycle (now 1119) A/E/F forecast rises damped: last x (1 + (pred/last - 1) x DAMP_D)")
    ap.add_argument("--damp-d", type=float, default=1 / 3)
    ap.add_argument("--skip-repo", action="store_true", help="package only (repo block already written)")
    return ap.parse_args()


def describe(o):
    on = lambda flag, pick: flag == "both" or (flag == "p2" and pick == 2)  # noqa: E731
    d = {}
    for pick in (1, 2):
        parts = ["F1 gains x %s (noIsha)" % ("1.5" if pick == 1 else "3.0"), "I-M missing = straight line"]
        if on(o.rest, pick):
            parts.append(f"REST-class forecast rows x {o.rest_k}")
        if on(o.missnet, pick):
            parts.append("A/E/F missing = 50/50 X22 + camera-network fill")
        if on(o.hfg, pick):
            parts.append("D hidden-future x exp(0.75 x 1.5 x m1) (HF-g)")
        if on(o.damp, pick):
            parts.append(f"Saturday Maghrib-cycle A/E/F forecast rises damped to {o.damp_d:.3f}")
        if pick == 1:
            parts.append("D hidden H6LVALL" + (f" x {o.d1:.3f}" if o.d1 != 1.0 else " x 1.00") + "; D HF v2")
        else:
            parts.append("D hidden H21SD shape at " + (f"x {o.d2:.3f} of pick 1's H6LVALL level" if o.d2 is not None else
                                                      "v2 x 1.07 (x 1.106 of pick 1)") + "; D HF v2 x causal growth hedge")
        if o.hfog == "shrunk":
            parts.append("then HF-OG on the D hidden-future rows (own-growth level from this file's own HF values, K0 30, clip 0.30)")
        d[pick] = dict(rest=on(o.rest, pick), missnet=on(o.missnet, pick), hfg=on(o.hfg, pick), damp=on(o.damp, pick),
                       text="; ".join(parts))
    return d


# ------------------------------------------------------------------------------------------------ repo compose.py
def repo_block(o, D):
    def chain(pick):
        mult = "1.5" if pick == 1 else "3.0"
        fc = f'_f1_live41((SAT,), mult={mult})'
        lines = [f'    "fc:FIN{pick}SAT0": {fc},']
        fc_name = f"fc:FIN{pick}SAT0"
        if D[pick]["rest"]:
            lines.append(f'    "fc:FIN{pick}SAT1": _r44_rest("fc:FIN{pick}SAT0", (SAT,), {o.rest_k}),')
            fc_name = f"fc:FIN{pick}SAT1"
        if D[pick]["damp"]:
            lines.append(f'    "fc:FIN{pick}SAT2": _r46_damp("{fc_name}", (SAT,), {o.damp_d!r}),')
            fc_name = f"fc:FIN{pick}SAT2"
        lines.append(f'    "miss:FIN{pick}S0": _r42_im_line("miss:X22S", (SAT,)),')
        ms = f"miss:FIN{pick}S0"
        if D[pick]["missnet"]:
            lines.append(f'    "miss:FIN{pick}S1": _r44_missnet_aef("miss:FIN{pick}S0", (SAT,)),')
            ms = f"miss:FIN{pick}S1"
        hf = "hf:AFRFRI"
        if D[pick]["hfg"]:
            lines.append(f'    "hf:FIN{pick}S1": _r44_hfg("hf:AFRFRI", (SAT,), ("cam_D",)),')
            hf = f"hf:FIN{pick}S1"
        return lines, fc_name, ms, hf
    l1, f1, m1, h1 = chain(1)
    l2, f2, m2, h2 = chain(2)
    a1, a2 = adj_text(o)
    return f'''# >>> R44 FINAL (written by methods/r44_final.py; options: {opt_text(o)})
from methods.hfog import HFOG  # noqa: E402
SOURCES.update({{
{chr(10).join(l1 + l2)}
}})
SPECS.update({{
    "{PICK1}": Spec(forecast="{f1}", missing="{m1}", hidden="H6LVALL", hidden_future="{h1}",
                     adjustments={a1},
                     purpose="FINAL PICK 1: {D[1]['text']}"),
    "{PICK2}": Spec(forecast="{f2}", missing="{m2}", hidden="H21SD", hidden_future="{h2}",
                     adjustments={a2},
                     purpose="FINAL PICK 2: {D[2]['text']}"),
}})
# <<< R44 FINAL


'''


def opt_text(o):
    return (f"rest={o.rest} k={o.rest_k} missnet={o.missnet} hfg={o.hfg} hfog={o.hfog} d1={o.d1} d2={o.d2} damp={o.damp} "
            f"damp_d={o.damp_d:.4f}")


def adj_text(o):
    """the adjustment tuples of the two picks (same names in compose.py and compose_final.py)"""
    a1 = "(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G"
    if o.d1 != 1.0:
        a1 += f', LevelTo(SAT_D_HID, "H6LVALL", {o.d1!r}, "pick 1 hidden-D level x d1")'
    a2 = "(ADJ_FRI_B, ADJ_JUMUA_B, ADJ_JUMUA_G, "
    if o.d2 is None:
        a2 += "ADJ_SAT_D_CAUSAL[0]"
    else:
        a2 += f'LevelTo(SAT_D_HID, "H6LVALL", {o.d2!r}, "pick 2 hidden-D level x d2 of pick 1\'s H6LVALL level")'
    a2 += ", ADJ_SAT_D_CAUSAL[1]"
    if o.hfog == "shrunk":
        a1 += ', HFOG(SAT, "cam_D")'
        a2 += ', HFOG(SAT, "cam_D")'
    return a1 + ")", a2 + ")"


def write_repo(o, D):
    p = os.path.join(ROOT, "methods", "compose.py")
    raw = open(p, "rb").read()
    assert b"\r\n" in raw
    s = raw.decode("utf-8").replace("\r\n", "\n")
    s = re.sub(r"# >>> R44 FINAL.*?# <<< R44 FINAL\n\n\n", "", s, flags=re.S)
    anchor = "# Round 12 clean-up (reports/round_12_cleanup.md)"
    assert s.count(anchor) == 1
    s = s.replace(anchor, repo_block(o, D) + anchor)
    compile(s, p, "exec")
    open(p, "wb").write(s.replace("\n", "\r\n").encode("utf-8"))
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    subprocess.run([sys.executable, "-W", "ignore", os.path.join(ROOT, "methods", "compose.py"), "--write", PICK1, PICK2],
                   check=True, cwd=ROOT, env=env)
    code = ("import sys; sys.path.insert(0, '.'); from methods import compose as C; import pandas as pd; "
            f"r = C.check(['{PICK1}', '{PICK2}']); print(r.to_string(index=False)); assert r.bytes_equal.all()")
    subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=True, cwd=ROOT, env=env)
    # Friday rows identical to the current package files (each scored 0.734)
    code = ("import sys; sys.path.insert(0, '.'); import pandas as pd, numpy as np; import evaluation as ev; "
            "h = ev.load_data()[2]; fri = h.id[h.recording == ev.LAYOUTS['Fri']].values; "
            f"a = pd.read_csv('submissions/{PICK1}').set_index('id').people; b = pd.read_csv('submissions/{PICK2}').set_index('id').people; "
            f"o1 = pd.read_csv('submissions/{OLD[0]}').set_index('id').people; o2 = pd.read_csv('submissions/{OLD[1]}').set_index('id').people; "
            "d1 = float((a.reindex(fri) - o1.reindex(fri)).abs().max()); d2 = float((b.reindex(fri) - o2.reindex(fri)).abs().max()); "
            "print('Friday rows vs the current package files: max |diff|', d1, d2); assert d1 == 0 and d2 == 0; "
            "sat = h[h.recording == ev.LAYOUTS['Sat']].set_index('id'); "
            "c1 = sat.assign(d=(a.reindex(sat.index) - o1.reindex(sat.index)).abs()).query('d > 5e-4').groupby(['kind']).size().to_dict(); "
            "c2 = sat.assign(d=(b.reindex(sat.index) - o2.reindex(sat.index)).abs()).query('d > 5e-4').groupby(['kind']).size().to_dict(); "
            "print('Saturday rows changed vs the current package files: pick 1', c1, '; pick 2', c2)")
    subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=True, cwd=ROOT, env=env)


# ------------------------------------------------------------------------------------------------ package
NETFILL = '''"""The camera-network fill for missing holes (round 43, methods/r43_missnet.py dep_NEAR): reads the released table only
(missing holes may use the whole released day)."""
import numpy as np

import evaluation as ev

AEF = ["cam_A", "cam_E", "cam_F"]


def interp_edges(V, j, a, e, t):
    x0, x1 = V[a - 1, j], V[e + 1, j]
    w = (t - (a - 1)) / (e + 1 - (a - 1))
    return x0 + w * (x1 - x0)


def anchors(u, V, a, e):
    cand = [c for c in AEF if c != u] if u in AEF + ["cam_B", "cam_D"] else [c for c in ev.UNITS if c != u]
    return [c for c in cand if np.isfinite(V[a - 1, ev.UI[c]]) and np.isfinite(V[e + 1, ev.UI[c]])]


def net_fill(h, V, b=0.75):
    """h: missing rows (unit, minute_of_day) of one recording; returns (line, net) arrays in h's order."""
    line = np.full(len(h), np.nan)
    net = np.full(len(h), np.nan)
    units, mins = h.unit.values, h.minute_of_day.values.astype(int)
    for u in np.unique(units):
        j = ev.UI[u]
        m = np.sort(np.unique(mins[units == u]))
        for p in np.split(m, np.flatnonzero(np.diff(m) > 1) + 1):
            a, e = int(p[0]), int(p[-1])
            while a - 1 >= 0 and not np.isfinite(V[a - 1, j]):
                a -= 1
            while e + 1 < 1440 and not np.isfinite(V[e + 1, j]):
                e += 1
            t = np.arange(a, e + 1)
            ln = interp_edges(V, j, a, e, t)
            cs = anchors(u, V, a, e)
            dep = np.zeros(len(t))
            if cs:
                M = np.full((len(t), len(cs)), np.nan)
                for k, c in enumerate(cs):
                    jc = ev.UI[c]
                    M[:, k] = np.log(np.clip(V[t, jc], 0.5, None) / np.clip(interp_edges(V, jc, a, e, t), 0.5, None))
                with np.errstate(all="ignore"):
                    dep = np.nan_to_num(np.nanmean(M, 1))
            sel = np.flatnonzero((units == u) & (mins >= p[0]) & (mins <= p[-1]))
            line[sel] = ln[mins[sel] - a]
            net[sel] = ln[mins[sel] - a] * np.exp(b * dep[mins[sel] - a])
    return line, net
'''


def pkg_block(o, D):
    def chain(pick):
        mult = "1.5" if pick == 1 else "3.0"
        lines = [f'SOURCES["fc:FIN{pick}SAT0"] = _f1_sat({mult})']
        fc = f"fc:FIN{pick}SAT0"
        if D[pick]["rest"]:
            lines.append(f'SOURCES["fc:FIN{pick}SAT1"] = _rest("fc:FIN{pick}SAT0", {o.rest_k})')
            fc = f"fc:FIN{pick}SAT1"
        if D[pick]["damp"]:
            lines.append(f'SOURCES["fc:FIN{pick}SAT2"] = _damp("{fc}", {o.damp_d!r})')
            fc = f"fc:FIN{pick}SAT2"
        lines.append(f'SOURCES["miss:FIN{pick}S0"] = _im_line("miss:X22S")')
        ms = f"miss:FIN{pick}S0"
        if D[pick]["missnet"]:
            lines.append(f'SOURCES["miss:FIN{pick}S1"] = _missnet_aef("miss:FIN{pick}S0")')
            ms = f"miss:FIN{pick}S1"
        hf = "hf:AFRFRI"
        if D[pick]["hfg"]:
            lines.append(f'SOURCES["hf:FIN{pick}S1"] = _hfg("hf:AFRFRI")')
            hf = f"hf:FIN{pick}S1"
        return lines, fc, ms, hf
    l1, f1, m1, h1 = chain(1)
    l2, f2, m2, h2 = chain(2)
    a1, a2 = adj_text(o)
    return f'''# >>> F1 forecast and final changes (rounds 44-46; options: {opt_text(o)})
from methods.hfog import HFOG  # noqa: E402
# Saturday forecast = v2 x exp(g x S3) (methods/flow_f1.py; strict (b): inputs from rows <= now only); the first pick uses the
# gains x 1.5, the second x 3.0; both leave the Isha cycle at v2.
F1_MULTS = {{"fc:FIN1SAT0": 1.5, "fc:FIN2SAT0": 3.0}}


def _f1_sat(mult):
    def fn() -> pd.Series:
        from methods import flow_f1 as F1M
        out = source("v2").copy()
        g = {{k: mult * v for k, v in F1M.F1_GAINS.items()}}
        p = F1M.predict(source("v2"), [SAT], gains=g, skip_isha=True)
        out.loc[p.index] = p.values
        return out
    return fn


def _f1_kws():
    """the options of every F1 source of the two picks (build.py step 7c audits each)"""
    from methods import flow_f1 as F1M
    return {{n: dict(gains={{k: m * v for k, v in F1M.F1_GAINS.items()}}, skip_isha=True) for n, m in F1_MULTS.items()}}


def _f1_class(h: pd.DataFrame) -> np.ndarray:
    from methods import flow_f1 as F1M
    ph = np.array([F1M.phase_of(d, w, int(t)) for d, w, t in zip(h.day, h.weekday, h.minute_of_day)])
    return (h.unit.isin(list(F1M.UP)).values & (ph == "after"))


def _rest(base, k):
    """REST-class Saturday forecast rows (not cameras A/E/F in the after phase), all 13 cameras, x k (round 44 test 1)."""
    def fn() -> pd.Series:
        out = source(base).copy()
        h = holes()
        g = h[(h.recording == SAT) & (h.kind == "forecast")]
        ids = g.id.values[~_f1_class(g)]
        out.loc[ids] = out.loc[ids].values * k
        return out
    return fn


def _im_line(base):
    """Saturday missing rows of cameras I-M = the straight line (the organizers' missing recipe, from released values)."""
    def fn() -> pd.Series:
        out = source(base).copy()
        h = holes()
        g = h[(h.recording == SAT) & (h.kind == "missing") & ~h.unit.isin(_SCORED_UNITS)]
        assert np.isfinite(g.reference).all() and set(g.id) <= set(out.index)
        out.loc[g.id.values] = g.reference.values
        return out
    return fn


def _missnet_aef(base, lam=0.5):
    """Saturday missing rows of cams A/E/F = (1 - lam) x base + lam x the camera-network fill (methods/netfill.py)."""
    def fn() -> pd.Series:
        from methods import netfill as NF
        out = source(base).copy()
        full, rel, h = ev.load_data()
        g = h[(h.recording == SAT) & (h.kind == "missing") & h.unit.isin(NF.AEF)].reset_index(drop=True)
        line, net = NF.net_fill(g, rel[SAT].values)
        assert np.abs(line - g.reference.values).max() < 1e-6
        out.loc[g.id.values] = (1 - lam) * out.loc[g.id.values].values + lam * net
        return out
    return fn


def _hfg_factor(view, g):
    from methods import flow_f1 as F1M
    R = F1M.frame(view, g)
    gain = np.array([F1M.F1_GAINS.get(("cam_A", p, hb), 0.0) for p, hb in zip(R.phase, R.hb)])
    skip = np.array([F1M.is_isha_now(view.day, int(n)) for n in R.now_minute_of_day])
    return np.exp(0.75 * 1.5 * np.where(skip, 0.0, gain * R.S3.values))


def _hfg(base):
    """Saturday D hidden-future rows x exp(0.75 x 1.5 x m1), m1 = F1's log move at gain x 1 read at `now` (round 44 test 4)."""
    def fn() -> pd.Series:
        out = source(base).copy()
        full, rel, h = ev.load_data()
        g = h[(h.recording == SAT) & (h.kind == "hidden-future") & (h.unit == "cam_D")].reset_index(drop=True)
        out.loc[g.id.values] = out.loc[g.id.values].values * _hfg_factor(rel[SAT], g)
        return out
    return fn


def _damp(base, d):
    """Saturday Maghrib cycle (now 1119): forecast rows of cameras A/E/F whose prediction is above the last released value
    (the forecast reference, read at now) move to last x (1 + (pred / last - 1) x d)."""
    def fn() -> pd.Series:
        from methods import flow_f1 as F1M
        out = source(base).copy()
        h = holes()
        g = h[(h.recording == SAT) & (h.kind == "forecast") & h.unit.isin(list(F1M.UP)) & (h.now_minute_of_day == 1119)]
        last = g.reference.values
        p = out.loc[g.id.values].values
        up = np.isfinite(last) & (last > 0) & (p > last)
        out.loc[g.id.values[up]] = last[up] * (1 + (p[up] / last[up] - 1) * d)
        return out
    return fn


HFG_USED = {bool(D[1]["hfg"] or D[2]["hfg"])}
HFOG_USED = {o.hfog == "shrunk"}
{chr(10).join(l1 + l2)}
# <<< F1 forecast and final changes


SPECS = {{
    "{PICK1}": Spec(forecast="{f1}", missing="{m1}", hidden="H6LVALL", hidden_future="{h1}",
              adjustments={a1},
              purpose="FIRST PICK: {D[1]['text']}"),
    "{PICK2}": Spec(forecast="{f2}", missing="{m2}", hidden="H21SD", hidden_future="{h2}",
              adjustments={a2},
              purpose="SECOND PICK: {D[2]['text']}"),
}}
'''


STEP7C = '''    step("7c. F1: Saturday forecast = v2 x exp(g x S3) (methods/flow_f1.py) for each pick, and its causality audit")
    from methods import flow_f1 as F1M
    for nm, kw in C._f1_kws().items():
        f1 = C.source(nm)
        d_f1 = F1M.audit(C.source("v2"), [C.SAT], **kw)
        print(f"      {nm}: F1 rows changed vs v2: {int(((f1 - C.source('v2')).abs() > 1e-9).sum())}; audit (rows after now "
              f"replaced by random values): max |change| {d_f1:.2e}")
        assert d_f1 == 0.0
    if C.HFG_USED:
        import numpy as _np
        full_, rel_, h_ = C.ev.load_data()
        g_ = h_[(h_.recording == C.SAT) & (h_.kind == "hidden-future") & (h_.unit == "cam_D")].reset_index(drop=True)
        base_ = C._hfg_factor(rel_[C.SAT], g_)
        rng_ = _np.random.default_rng(7)
        worst_ = 0.0
        for now_ in sorted(g_.now_minute_of_day.unique().astype(int)):
            V_ = rel_[C.SAT].values.copy()
            V_[now_ + 1:] = rng_.uniform(0, 500, V_[now_ + 1:].shape)
            alt_ = C._hfg_factor(C.ev.Recording(C.SAT, rel_[C.SAT].day, rel_[C.SAT].weekday, V_), g_)
            m_ = (g_.now_minute_of_day == now_).values
            worst_ = max(worst_, float(_np.abs(alt_[m_] - base_[m_]).max()))
        print(f"      HF-g factor audit (Saturday rows after now replaced by random values): max |change| {worst_:.2e}")
        assert worst_ == 0.0
    if C.HFOG_USED:
        import dataclasses as _dc
        from methods import hfog as HG
        for name_, spec_ in C.SPECS.items():
            pre_ = _dc.replace(spec_, adjustments=tuple(a for a in spec_.adjustments if not isinstance(a, HG.HFOG)))
            n_, w_, s_ = HG.audit(C.compose(pre_), HG.DAYS and "2026-09-19", "cam_D")
            print(f"      HF-OG audit {name_}: {n_} Saturday D hidden-future rows; target-day cells after now -> U(0, 500), "
                  f"later cycles' values -> U(0, 100): max |change| {w_:.2e} (other test day scaled at random: {s_:.2f}, declared input)")
            assert w_ == 0.0
'''


def write_pkg(o, D):
    pkg = os.path.abspath(o.pkg)
    assert pkg.startswith(ROOT) and os.path.exists(os.path.join(pkg, "build.py")), pkg
    shutil.copyfile(os.path.join(ROOT, "methods", "flow_f1.py"), os.path.join(pkg, "methods", "flow_f1.py"))
    shutil.copyfile(os.path.join(ROOT, "methods", "hfog.py"), os.path.join(pkg, "methods", "hfog.py"))
    nf = os.path.join(pkg, "methods", "netfill.py")
    if D[1]["missnet"] or D[2]["missnet"]:
        open(nf, "wb").write(NETFILL.encode("utf-8"))
    elif os.path.exists(nf):
        os.remove(nf)
    cf = os.path.join(pkg, "methods", "compose_final.py")
    s = open(cf, "rb").read().decode("utf-8")
    assert "\r\n" not in s
    a = s.index("# >>> F1 forecast")
    b = s.index("# Intermediate file")
    s = s[:a] + pkg_block(o, D) + s[b:]
    s = s.replace('"""\nThe composer, trimmed to the two selected files (sub_r40_sat_m_flow_noisha.csv and sub_r40_sat_mh_flow_noisha_hedge.csv).',
                  f'"""\nThe composer, trimmed to the two selected files ({PICK1} and {PICK2}).')
    compile(s, cf, "exec")
    open(cf, "wb").write(s.encode("utf-8"))
    bp = os.path.join(pkg, "build.py")
    t = open(bp, "rb").read().decode("utf-8")
    a = t.index('    step("7c. F1')
    b = t.index('    step("8. composing the two files")')
    t = t[:a] + STEP7C + t[b:]
    for old, new in zip(OLD, (PICK1, PICK2)):
        t = t.replace(old, new)
    compile(t, bp, "exec")
    open(bp, "wb").write(t.encode("utf-8"))
    keep = os.path.join(ROOT, "cache", "r44", "expected_replaced")
    os.makedirs(keep, exist_ok=True)
    for f in os.listdir(os.path.join(pkg, "expected")):
        shutil.move(os.path.join(pkg, "expected", f), os.path.join(keep, os.path.basename(pkg) + "_" + f))
    for f in (PICK1, PICK2):
        shutil.copy2(os.path.join(ROOT, "submissions", f), os.path.join(pkg, "expected", f))
    sec = ("\n## Final changes (round 44)\n"
           f"- `{PICK1}` (first pick): {D[1]['text']}.\n"
           f"- `{PICK2}` (second pick): {D[2]['text']}.\n"
           "- F1 = v2 x exp(g x S3) on cameras A, E, F after the prayers (`methods/flow_f1.py`); S3 is read from the view cut at "
           "`now`; build step 7c audits every F1 source (rows after `now` replaced by random values: no change).\n"
           "- I-M missing = the straight line between the camera's released values (the organizers' own missing recipe).\n"
           + ("- REST-class forecast rows (every camera outside A/E/F in the after phase) x the factor above: a fixed level "
              "factor, no data read.\n" if (D[1]["rest"] or D[2]["rest"]) else "")
           + ("- A/E/F missing: 50/50 of the round-22 mix and the camera-network fill (`methods/netfill.py`): the gap's straight "
              "line x exp(0.75 x the mean log departure of the other A/E/F cameras from their own straight lines); released "
              "values of the same day only, as allowed for missing holes.\n" if (D[1]["missnet"] or D[2]["missnet"]) else "")
           + ("- Saturday D hidden-future x exp(0.75 x 1.5 x m1), m1 = F1's log move read at `now` (audited in step 7c).\n"
              if (D[1]["hfg"] or D[2]["hfg"]) else "")
           + ("- **HF-OG** (`methods/hfog.py`, both picks, applied last): each Saturday D hidden-future cycle is rescaled to the "
              "own-growth level: D's growth on Friday 18 vs Friday 11 (Friday 18 is an earlier day, read in full), times the gap "
              "between Saturday's and Friday's growth of cameras A, C, E, F, H, where **Saturday 19 is read only up to `now`**, "
              "divided by the growth implied by the file's own hidden-future values of the cycles up to `now`; shrunk by "
              "k / (k + 30) (k = rows used) and clipped to ±0.30 in log. Inputs: Saturday 19 rows <= `now`, Friday 18, the "
              "training days and the file's own values of cycles <= `now` - the same inputs as the causal growth factor. Audited "
              "in build step 7c (Saturday cells after `now` and later cycles' values replaced by random numbers: no change). A "
              "Friday copy (B/G hidden-future, which read Saturday 19 as a fitted level) was uploaded only as a leaderboard test "
              "(0.696 against 0.702); no Friday row of either selected file uses it.\n" if o.hfog == "shrunk" else "")
           + (f"- Saturday D hidden level: first pick x {o.d1:.3f} of H6 + LV-CL; second pick "
              + (f"x {o.d2:.3f} of the first pick's level" if o.d2 is not None else "v2 x 1.07 (x 1.106 of the first pick)")
              + ".\n" if (o.d1 != 1.0 or o.d2 is not None) else "")
           + (f"- Saturday Maghrib cycle (now 1119), cameras A/E/F: a predicted rise above the last released value is damped to "
              f"{o.damp_d:.3f} of its size (`_damp`; the last value is read at `now`).\n" if (D[1]["damp"] or D[2]["damp"]) else ""))
    for doc in ("README.md", "COMPLIANCE.md"):
        p = os.path.join(pkg, doc)
        d = open(p, "rb").read().decode("utf-8")
        for old, new in zip(OLD, (PICK1, PICK2)):
            d = d.replace(old, new)
        d = re.sub(r"\n## Final changes \(round 44\)\n.*?(?=\n## |\Z)", "", d, flags=re.S)
        if doc == "COMPLIANCE.md":
            m = re.search(r"\n## [^\n]*AI assistants", d)
            i = m.start() if m else -1
            d = (d[:i] + sec + d[i:]) if i >= 0 else (d.rstrip("\n") + "\n" + sec)
        else:
            d = d.rstrip("\n") + "\n" + sec
        open(p, "wb").write(d.encode("utf-8"))
    print("package switched:", ascii(pkg), "->", PICK1, PICK2)


def main():
    o = opts()
    D = describe(o)
    print("pick 1:", D[1]["text"])
    print("pick 2:", D[2]["text"])
    if not o.skip_repo:
        write_repo(o, D)
    write_pkg(o, D)
    print("next: python methods/r40_package_check.py", o.pkg)


if __name__ == "__main__":
    main()
