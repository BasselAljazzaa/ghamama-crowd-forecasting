"""
Round 9, ideas 3, 5 and 6 for forecast and hidden-future, built on v2's own training examples.
Reasons, variants and predicted directions: reports/round_09_designs.md (written before scoring).

One v2 fit per fold produces every column, so the variants differ from v2 only in what they add:

  v2         v2 itself (blend 0.8 model + 0.2 baseline); must equal the cached v2 bench runs
  *_raw, b   the unblended model prediction and v2's own baseline (last value for forecast; scale x
             source camera's last value for hidden-future), so blends can be refitted offline (idea 5)
  F-LL       forecast LightGBM with the lead-lag columns LL added (idea 3)
  F-SAT      forecast LightGBM trained WITHOUT Friday examples whose target minute lies in the
             Jumu'ah window (Dhuhr -45..+75 on a Friday); used for Saturday holes only (idea 6)
  HF-LL      hidden-future LightGBM with the LL columns added (idea 3)

LL columns (leaders = cam_A, cam_E, cam_F; only rows <= now are read):
  m3_c(t)  = mean of camera c over [t-2, t]                      (trailing, causal)
  ll3, ll5, ll8   mean over leaders of log m3_c(now) - log m3_c(now - k)
  ll_rep4, ll_rep5  mean over leaders of log m3_c(now - L + min(h, L)) - log m3_c(now - L): the move the
                  leaders made L minutes ago that a follower (B, D, G lag A/E/F by 4-5 minutes at
                  prayer exits, round 9 fact L2) is expected to replay over horizon h

The patch wraps lib.causal_state / lib.fc_rows / lib.hf_rows only while this algorithm fits or
predicts; v2's own models never see the new columns (they are added to models.DROP during the fit).
The hidden and missing LightGBM models of v2 are not fitted (not needed here; the example building,
which consumes the random generator, is unchanged, so the forecast and hidden-future examples are
exactly v2's).
"""
from __future__ import annotations

import contextlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from baselines import V2Algorithm  # noqa: E402

LEADERS = (ev.UI["cam_A"], ev.UI["cam_E"], ev.UI["cam_F"])
LL = ["ll3", "ll5", "ll8", "ll_rep4", "ll_rep5"]
BLEND = 0.8
JUMUAH_WIN = (-45, 75)
RICH = [("20260904_1105", "Fri"), ("20260905_1124", "Sat"), ("20260905_1900", "Sat")]
DENSE_JITTERS = (-24, -18, -12, -6, 0, 6, 12, 18, 24)


def _m3(V, t, c):
    if t < 2:
        return np.nan
    seg = V[t - 2:t + 1, c]
    seg = seg[np.isfinite(seg)]
    return float(seg.mean()) if len(seg) else np.nan


def ll_state(V, now):
    """Leader moves, from rows <= now only (V is the view; indices > now are never read)."""
    out = {}
    with np.errstate(all="ignore"):
        cur = np.array([_m3(V, now, c) for c in LEADERS])
        for k in (3, 5, 8):
            past = np.array([_m3(V, now - k, c) for c in LEADERS])
            out[f"ll{k}"] = float(np.nanmean(np.log(cur) - np.log(past))) if np.isfinite(cur - past).any() else np.nan
        for L in (4, 5):
            base = np.array([_m3(V, now - L, c) for c in LEADERS])
            rep = {}
            for s in range(0, L + 1):
                x = np.array([_m3(V, now - L + s, c) for c in LEADERS])
                d = np.log(x) - np.log(base)
                rep[s] = float(np.nanmean(d)) if np.isfinite(d).any() else np.nan
            out[f"rep{L}"] = rep
    return out


@contextlib.contextmanager
def patched(lib):
    cs0, fr0, hr0 = lib.causal_state, lib.fc_rows, lib.hf_rows

    def causal_state(rec, now, prof):
        st = cs0(rec, now, prof)
        st["LL"] = ll_state(rec.V, now)
        return st

    def add(rows, st):
        L = st["LL"]
        for r in rows:
            h = int(r["h"])
            r["ll3"], r["ll5"], r["ll8"] = L["ll3"], L["ll5"], L["ll8"]
            r["ll_rep4"] = L["rep4"][min(h, 4)]
            r["ll_rep5"] = L["rep5"][min(h, 5)]
        return rows

    def fc_rows(rec, now, j, hs, prof, st):
        rows, base = fr0(rec, now, j, hs, prof, st)
        return add(rows, st), base

    def hf_rows(rec, now, j, hs, prof, st):
        return add(hr0(rec, now, j, hs, prof, st), st)

    lib.causal_state, lib.fc_rows, lib.hf_rows = causal_state, fc_rows, hf_rows
    try:
        yield
    finally:
        lib.causal_state, lib.fc_rows, lib.hf_rows = cs0, fr0, hr0


def _fit_fh_only(s):
    """models.Stack.fit restricted to the forecast and hidden-future models (same lines as v2)."""
    feats, fit = s._models.feats, s._models.fit
    F = s.b["F"]
    s.fF = feats(F)
    s.mF = fit(F[s.fF], np.log(F.y / F.base), F.base.clip(2), s.r["F"])
    H = s.b["HF"]
    s.fH = feats(H)
    pa = s.hbase(H)
    s.mH = fit(H[s.fH], np.log(H.y) - pa, np.exp(pa).clip(2), s.r["HF"], params=dict(min_data_in_leaf=30))


class R9Algo(V2Algorithm):
    def fit(self, train):
        t0 = time.time()
        lib, models = self.v1["lib"], self.v1["models"]
        n0 = len(models.DROP)
        models.DROP.extend(LL)
        fit0 = models.Stack.fit
        models.Stack._models = models
        models.Stack.fit = _fit_fh_only
        try:
            with patched(lib):
                super().fit(train)
        finally:
            del models.DROP[n0:]
            models.Stack.fit = fit0
        st = self.stack
        assert not set(st.fF) & set(LL) and not set(st.fH) & set(LL)
        F, H = st.b["F"], st.b["HF"]
        seeds = (1 + 2 * self.seed, 2 + 2 * self.seed)
        yF, wF = np.log(F.y / F.base), F.base.clip(2)
        self.m_fll = models.fit(F[st.fF + LL], yF, wF, self.ROUNDS["F"], seeds=seeds)
        keep = ~((F.fri == 1) & (F.d_dhuhr >= JUMUAH_WIN[0]) & (F.d_dhuhr <= JUMUAH_WIN[1]))
        self.n_fsat_dropped = int((~keep).sum())
        self.n_f = len(F)
        self.m_fsat = models.fit(F[st.fF][keep], yF[keep], wF[keep], self.ROUNDS["F"], seeds=seeds)
        pa = st.hbase(H)
        self.m_hll = models.fit(H[st.fH + LL], np.log(H.y) - pa, np.exp(pa).clip(2), self.ROUNDS["HF"], seeds=seeds,
                                params=dict(min_data_in_leaf=30))
        self.fit_seconds = time.time() - t0
        return self

    def predict_forward(self, view, holes: pd.DataFrame) -> pd.DataFrame:
        """All columns for the forecast and hidden-future holes of one truncated view (one `now`)."""
        lib, models = self.v1["lib"], self.v1["models"]
        st = self.stack
        m = self._rec(view)
        h = holes.copy()
        h["j"] = h.unit.map(ev.UI)
        out = pd.DataFrame(index=h.index, dtype=float)
        f = h[h.kind == "forecast"]
        if len(f):
            groups = list(f.groupby(["now_minute_of_day", "j"], sort=False))
            items = [(int(n), int(j), list(g.horizon.astype(int))) for (n, j), g in groups]
            with patched(lib):
                X, base = lib.forecast_X(m, items, st.prof)
            order = pd.concat([g for _, g in groups]).index
            b = self._baseline(m, h.loc[order])
            raw = {"v2_raw": base * np.exp(models.pred(st.mF, X[st.fF])),
                   "F-LL_raw": base * np.exp(models.pred(self.m_fll, X[st.fF + LL])),
                   "F-SAT_raw": base * np.exp(models.pred(self.m_fsat, X[st.fF]))}
            out.loc[order, "b"] = b
            for k, v in raw.items():
                out.loc[order, k] = v
            for c in LL:
                out.loc[order, "x_" + c] = X[c].to_numpy()
        f = h[h.kind == "hidden-future"]
        if len(f):
            groups = list(f.groupby(["now_minute_of_day", "j"], sort=False))
            items = [(int(n), int(j), list(g.horizon.astype(int))) for (n, j), g in groups]
            with patched(lib):
                X = lib.hf_X(m, items, st.prof)
            pa = st.hbase(X).to_numpy()
            order = pd.concat([g for _, g in groups]).index
            out.loc[order, "b"] = self._baseline(m, h.loc[order])
            out.loc[order, "v2_raw"] = np.exp(models.pred(st.mH, X[st.fH]) + pa)
            out.loc[order, "HF-LL_raw"] = np.exp(models.pred(self.m_hll, X[st.fH + LL]) + pa)
            for c in LL:
                out.loc[order, "x_" + c] = X[c].to_numpy()
        return out


def finish(df: pd.DataFrame) -> pd.DataFrame:
    """Blended columns (v2's 0.8 / 0.2 blend, clipped at 0)."""
    df = df.copy()
    blend = lambda c: np.clip(BLEND * df[c] + (1 - BLEND) * df.b, 0, None)  # noqa: E731
    df["v2"] = blend("v2_raw")
    fc = df.kind == "forecast"
    df["F-LL"] = np.where(fc, blend("F-LL_raw"), df.v2)
    sat = fc & (df.layout == "Sat")
    df["F-SAT"] = np.where(sat, blend("F-SAT_raw"), df.v2)
    hf = df.kind == "hidden-future"
    df["HF-LL"] = np.where(hf, blend("HF-LL_raw"), df.v2)
    # v2's own fallback (baselines.V1Algorithm.predict): a non-finite prediction becomes the hole's
    # released-only reference (happens only where the hidden-future source camera has no value)
    for c in ("v2", "F-LL", "F-SAT", "HF-LL"):
        bad = ~np.isfinite(df[c])
        df.loc[bad, c] = df.reference[bad]
    df["fallback"] = ~np.isfinite(df.v2_raw)
    return df


# ---------------------------------------------------------------------------------------
# Benches
# ---------------------------------------------------------------------------------------
def dense_fold() -> ev.Fold:
    """FBR+: the rich-training targets (Sep 4 @Fri, Sep 5 midday/evening @Sat) under layout shifts of
    DENSE_JITTERS minutes. Training: full Sep 11/12 + released Sep 18/19 (as early_week); the targets'
    own views are NOT training data (one fit serves every shift)."""
    full, released, holes = ev.load_data()
    tr_full = {r: x for r, x in full.items() if x.week == 1}
    tr_rel = {r: x for r, x in released.items()}
    targets = []
    for r, lay in RICH:
        for J in DENSE_JITTERS:
            view, h = ev.transplant(full[r], lay, "prayer", J)
            t = ev.Target(view, full[r], h, lay)
            vis = [u for u in ev.UNITS if np.isfinite(view.values[:, ev.UI[u]]).any()]
            hid = h[h.kind == "hidden"].unit.unique()
            t.sources = {u: ev.fit_hidden_source(list(tr_full.values()), u, vis) for u in hid}
            t.holes = ev.add_references(t.holes, view, full[r], t.sources)
            t.holes = t.holes[np.isfinite(t.holes.ref_score) & np.isfinite(t.holes.reference)].reset_index(drop=True)
            targets.append(t)
    tr = ev.TrainSet(tr_full, tr_rel, holes[holes.recording.isin(tr_rel)][ev.HOLE_COLUMNS].reset_index(drop=True),
                     name="dense_rich", target_week=0)
    return ev.Fold(tr.name, tr, targets)


def folds_of(design: str):
    if design == "dense":
        return [dense_fold()]
    if design == "real":
        return [ev.real_fold()]
    fs = ev.build_folds(design)
    return [f for f in fs if any(t.holes.kind.isin(ev.FORWARD_KINDS).any() for t in f.targets)]


def run_one(args):
    design, fi, view_mode = args
    fold = folds_of(design)[fi]
    algo = R9Algo(0)
    algo.fit(fold.train)
    rows = []
    rng = np.random.default_rng(0)
    for t in fold.targets:
        h = t.holes[t.holes.kind.isin(ev.FORWARD_KINDS)].copy()
        if not len(h):
            continue
        parts = []
        for now, g in h.groupby("now_minute_of_day"):
            if view_mode == "truncated":
                v = t.view.truncated(int(now))
            elif view_mode == "full":           # audit: the untruncated view
                v = t.view
            else:                               # audit: future scrambled
                vv = t.view.values.copy()
                tail = vv[int(now) + 1:]
                tail *= rng.uniform(0.2, 5, tail.shape)
                tail[rng.random(tail.shape) < 0.1] = np.nan
                vv[int(now) + 1:] = tail
                v = ev.Recording(t.view.name, t.view.day, t.view.weekday, vv)
            parts.append(algo.predict_forward(v, g[ev.HOLE_COLUMNS]))
        P = pd.concat(parts).reindex(h.index)
        h = pd.concat([h, P], axis=1)
        h["fold"] = fold.name
        if "layout" not in h:
            h["layout"] = t.layout
        rows.append(h)
    out = pd.concat(rows, ignore_index=True)
    out.attrs["info"] = dict(fold=fold.name, fit_s=algo.fit_seconds, n_f=algo.n_f, n_fsat_dropped=algo.n_fsat_dropped)
    return out


def run(design: str, workers: int = 10, view_mode: str = "truncated") -> pd.DataFrame:
    n = len(folds_of(design))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
        res = list(ex.map(run_one, [(design, i, view_mode) for i in range(n)]))
    info = [r.attrs["info"] for r in res]
    df = finish(pd.concat(res, ignore_index=True))
    df.attrs["info"] = info
    print(design, view_mode, len(df), f"{time.time() - t0:.0f}s", info, flush=True)
    return df


if __name__ == "__main__":
    for d in sys.argv[1:]:
        mode = "truncated"
        if ":" in d:
            d, mode = d.split(":")
        df = run(d, view_mode=mode)
        suffix = "" if mode == "truncated" else "__" + mode
        df.to_pickle(os.path.join(ev.CACHE_DIR, f"r9_fh__{d}{suffix}.pkl"))
