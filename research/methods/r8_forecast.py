"""
Round 8, Ideas 2 and 5 (forecast): exit-wave features ("FX") and hybrid models ("HY").
Reasons and predicted directions: reports/round_08_designs.md, section 3.

Everything is built on v2's own forecast training examples (same simulated holes, same profiles,
same seeds), so every variant is compared with v2 on identical information except what it adds.

Extra columns added to v2's forecast feature rows (lib.fc_rows / lib.causal_state are wrapped only
while this algorithm fits or predicts; v2's own model never sees them):

  FX (Idea 2)
    x_end_t, x_end_now   minutes from the EXPECTED END of the current prayer (adhan + my
                         adhan->iqama + prayer midpoint) to the target minute / to `now`;
                         "current prayer" = latest adhan <= minute + 45; clipped to [-45, 150]
    surge_dev            mean log(observed / weekday profile) over the core cameras in each earlier
                         surge window [end, end + 25] of the day that lies before `now`
    surge_rel            surge_dev - the core cameras' day level against the weekday profile
    lead                 shift s in [-6, 6] that best aligns the last 20 minutes of the core cameras
                         with the weekday profile (level removed per camera)
    pa_chg_lead          pa(t + s) - pa(now + s) for the camera itself
  HY (Idea 5)
    L_s                  day level up to `now`: mean of log y - ps (own camera)
    dev_s                log(base) - ps(now) - L_s: the current deviation from the level-adjusted
                         profile
  struct = ps_chg - (1 - phi^h) * dev_s   (parts 1-3: prayer shape, day level, AR(1) residual)

Columns of the output (one per method; all forecasts blended 0.8 model + 0.2 last value, as v2):
  v2       v2 itself (identical to its cached bench run; sanity check)
  v2+FX    v2's LightGBM with the FX features added
  HY-S     base x exp(struct)                                    (parts 1-3)
  HY-L     base x exp(struct + LightGBM fitted with init_score = struct)   (parts 1-4)
  HY-LX    HY-L with the FX features
  HY-G     HY-L with a dedicated A/E/F part-4 model, shared elsewhere
Blends (HY-L+v2, HY-S+v2) are formed at scoring time.

Only rows at or before `now` of the target day are read (the harness passes truncated views; the
profiles come from the fold's fully observed days, as in v2).
"""
from __future__ import annotations

import contextlib
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402
from baselines import V2Algorithm  # noqa: E402

EXP_END = {"fajr": 28.5, "dhuhr": 23.5, "asr": 23.5, "maghrib": 16.0, "isha": 23.5, "jumuah": 25.0}
PRAYERS = ("fajr", "dhuhr", "asr", "maghrib", "isha")
FX = ["x_end_t", "x_end_now", "surge_dev", "surge_rel", "lead", "pa_chg_lead"]
HYC = ["L_s", "dev_s"]
NEW_COLS = FX + HYC
PHI_GRID = (0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 1.0)
AEF = (0, 4, 5)
BLEND = 0.8
_PT: dict = {}


def _ptimes(day):
    if day not in _PT:
        _PT[day] = ev.prayer_times(day)
    return _PT[day]


def x_end(day: str, fri: bool, t: float) -> float:
    P = _ptimes(day)
    best = None
    for k in PRAYERS:
        if P[k] <= t + 45 and (best is None or P[k] > P[best]):
            best = k
    if best is None:
        return np.nan
    e = EXP_END["jumuah" if (best == "dhuhr" and fri) else best]
    return float(np.clip(t - (P[best] + e), -45, 150))


def _surge_windows(day, fri, now):
    P = _ptimes(day)
    out = []
    for k in PRAYERS:
        e = EXP_END["jumuah" if (k == "dhuhr" and fri) else k]
        a = int(round(P[k] + e))
        if a + 25 <= now:
            out.append((a, a + 25))
    return out


@contextlib.contextmanager
def patched(lib):
    """Wrap lib.causal_state and lib.fc_rows so that forecast rows carry the extra columns."""
    cs0, fr0 = lib.causal_state, lib.fc_rows
    CORE = lib.CORE

    def causal_state(rec, now, prof):
        st = cs0(rec, now, prof)
        ps, pa = lib.dprof(prof, rec)
        V = rec.V[:now + 1]
        with np.errstate(all="ignore"):
            logV = np.log(V)
            dev_ps = logV - ps[:now + 1]
            st["L_s"] = lib.nm(dev_ps, axis=0)
        fri = rec.wd == "Fri"
        # earlier surges of the day, against the weekday profile
        vals = []
        for a, b in _surge_windows(rec.day, fri, now):
            seg = dev_ps[max(a, 0):b + 1][:, CORE]
            good = np.isfinite(seg).sum(1) >= 2
            if good.sum() >= 8:
                vals.append(np.nanmean(seg[good]))
        st["surge_dev"] = float(np.mean(vals)) if vals else np.nan
        st["surge_rel"] = st["surge_dev"] - lib.nm(st["L_s"][CORE]) if vals else np.nan
        # timing lead against the weekday profile, last 20 minutes, core cameras
        lo = max(0, now - 19)
        y = logV[lo:now + 1][:, CORE]
        best, lead = np.inf, np.nan
        if np.isfinite(y).sum() >= 30 and (np.isfinite(y).sum(0) >= 10).sum() >= 3:
            tau = np.arange(lo, now + 1)
            for s in range(-6, 7):
                idx = np.clip(tau + s, 0, 1439)
                d = y - ps[idx][:, CORE]
                d = d - np.nanmean(d, 0, keepdims=True)
                err = np.nanmean(d ** 2) + 1e-6 * abs(s)
                if err < best:
                    best, lead = err, s
        st["lead"] = lead
        return st

    def fc_rows(rec, now, j, hs, prof, st):
        rows, base = fr0(rec, now, j, hs, prof, st)
        ps, pa = lib.dprof(prof, rec)
        fri = rec.wd == "Fri"
        xn = x_end(rec.day, fri, now)
        s = st["lead"]
        lb = np.log(base) if np.isfinite(base) and base > 0 else np.nan
        dev = lb - ps[now, j] - st["L_s"][j]
        for r in rows:
            t = r["t"]
            r["x_end_t"] = x_end(rec.day, fri, t)
            r["x_end_now"] = xn
            r["surge_dev"], r["surge_rel"], r["lead"] = st["surge_dev"], st["surge_rel"], s
            if np.isfinite(s):
                si = int(s)
                r["pa_chg_lead"] = pa[min(t + si, 1439), j] - pa[min(max(now + si, 0), 1439), j]
            else:
                r["pa_chg_lead"] = np.nan
            r["L_s"], r["dev_s"] = st["L_s"][j], dev
        return rows, base

    lib.causal_state, lib.fc_rows = causal_state, fc_rows
    try:
        yield
    finally:
        lib.causal_state, lib.fc_rows = cs0, fr0


def struct_of(X: pd.DataFrame, phi: float) -> np.ndarray:
    ps_chg = X.ps_chg.fillna(0).to_numpy(float)
    dev = X.dev_s.fillna(0).to_numpy(float)
    h = X.h.to_numpy(float)
    return ps_chg - (1 - phi ** h) * dev


class R8Forecast(V2Algorithm):
    """v2 (unchanged) + the FX and HY forecast variants, fitted on v2's own examples."""

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.timing: dict = {}

    def fit(self, train):
        t0 = time.time()
        lib, models = self.v1["lib"], self.v1["models"]
        n0 = len(models.DROP)
        models.DROP.extend(NEW_COLS)          # v2's own models never see the new columns
        try:
            with patched(lib):
                super().fit(train)
        finally:
            del models.DROP[n0:]
        self.timing["v2+build"] = time.time() - t0
        F = self.stack.b["F"]
        fF = list(self.stack.fF)
        assert not set(fF) & set(NEW_COLS)
        y = np.log(F.y / F.base).to_numpy(float)
        w = F.base.clip(2).to_numpy(float)
        seeds = (1 + 2 * self.seed, 2 + 2 * self.seed)
        rounds = self.ROUNDS["F"]
        # part 3: AR(1) coefficient of the residual, weighted L1 on the fold's training examples
        losses = {phi: float(np.sum(w * np.abs(y - struct_of(F, phi)))) for phi in PHI_GRID}
        self.phi = min(losses, key=losses.get)
        self.phi_losses = losses
        S = struct_of(F, self.phi)
        t0 = time.time()
        self.m_fx = models.fit(F[fF + FX], y, w, rounds, seeds=seeds)
        self.f_fx = fF + FX
        self.m_hyl = self._fit_init(models, F[fF], y, w, S, rounds, seeds)
        self.m_hylx = self._fit_init(models, F[fF + FX], y, w, S, rounds, seeds)
        sel = F.u.isin(AEF).to_numpy()
        self.m_hyg = self._fit_init(models, F[fF][sel], y[sel], w[sel], S[sel], rounds, seeds)
        self.fF = fF
        self.timing["variants"] = time.time() - t0
        return self

    @staticmethod
    def _fit_init(models, X, y, w, init, rounds, seeds):
        out = []
        for s in seeds:
            p = dict(models.P, seed=s)
            out.append(lgb.train(p, lgb.Dataset(X, y, weight=w, init_score=init), rounds))
        return out

    @staticmethod
    def _pred(ms, X):
        return np.mean([m.predict(X) for m in ms], axis=0)

    def _variants(self, view, holes):
        lib = self.v1["lib"]
        m = self._rec(view)
        f = holes.copy()
        f["j"] = f.unit.map(ev.UI)
        groups = list(f.groupby(["now_minute_of_day", "j"], sort=False))
        items = [(int(n), int(j), list(g.horizon.astype(int))) for (n, j), g in groups]
        with patched(lib):
            X, base = lib.forecast_X(m, items, self.stack.prof)
        order = pd.concat([g for _, g in groups]).index
        ref = self._baseline(m, f.loc[order])
        S = struct_of(X, self.phi)
        logr = {
            "v2+FX": self.v1["models"].pred(self.m_fx, X[self.f_fx]),
            "HY-S": S,
            "HY-L": S + self._pred(self.m_hyl, X[self.fF]),
            "HY-LX": S + self._pred(self.m_hylx, X[self.f_fx]),
        }
        hyg = logr["HY-L"].copy()
        sel = X.u.isin(AEF).to_numpy()
        if sel.any():
            hyg[sel] = S[sel] + self._pred(self.m_hyg, X[self.fF][sel])
        logr["HY-G"] = hyg
        out = pd.DataFrame(index=f.index, dtype=float)
        for name, lr in logr.items():
            p = base * np.exp(lr)
            out.loc[order, name] = np.clip(BLEND * p + (1 - BLEND) * ref, 0, None)
        for c in ("lead", "x_end_now", "surge_rel"):
            out.loc[order, "feat_" + c] = X[c].to_numpy()
        return out

    def predict_forward(self, views, holes):
        parts = []
        for now, g in holes.groupby("now_minute_of_day"):
            v = views[int(now)]
            r = pd.DataFrame({"v2": self.predict(v, g)}, index=g.index)
            fc = g[g.kind == "forecast"]
            if len(fc):
                r = r.join(self._variants(v, fc))
            parts.append(r)
        return pd.concat(parts)


def run_design(design: str, verbose=True) -> pd.DataFrame:
    """Forecast holes of every fold that has some, one column per method (views truncated at `now`)."""
    rows = []
    for fi, fold in enumerate(ev.build_folds(design)):
        tg = [t for t in fold.targets if (t.holes.kind == "forecast").any()]
        if not tg:
            continue
        t0 = time.time()
        algo = R8Forecast(0)
        algo.fit(fold.train)
        for t in tg:
            h = t.holes[t.holes.kind == "forecast"].copy()
            views = {int(n): t.view.truncated(int(n)) for n in h.now_minute_of_day.unique()}
            P = algo.predict_forward(views, h[ev.HOLE_COLUMNS]).reindex(h.index)
            h = pd.concat([h, P], axis=1)
            h["fold"] = fold.name
            h["phi"] = algo.phi
            rows.append(h)
        if verbose:
            print(f"  {design} fold {fi} {fold.name}: {time.time() - t0:.0f}s phi={algo.phi}", flush=True)
    return pd.concat(rows, ignore_index=True)


def run_real(view_fn=None) -> pd.DataFrame:
    fold = ev.real_fold()
    algo = R8Forecast(0)
    algo.fit(fold.train)
    rows = []
    for t in fold.targets:
        h = t.holes[t.holes.kind == "forecast"].copy()
        views = {int(n): (t.view.truncated(int(n)) if view_fn is None else view_fn(t.view, int(n)))
                 for n in h.now_minute_of_day.unique()}
        rows.append(pd.concat([h, algo.predict_forward(views, h[ev.HOLE_COLUMNS]).reindex(h.index)], axis=1))
    out = pd.concat(rows)
    out["phi"] = algo.phi
    return out


if __name__ == "__main__":
    for design in sys.argv[1:]:
        t0 = time.time()
        if design == "real":
            df = run_real()
        else:
            df = run_design(design)
        df.to_pickle(os.path.join(ev.CACHE_DIR, f"r8_fc__{design}.pkl"))
        print(design, len(df), f"{time.time() - t0:.0f}s", flush=True)
