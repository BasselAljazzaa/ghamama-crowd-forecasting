"""Round 20 fresh model: shared data loading, layouts, references and scoring.

Everything here is built from data/ only. Paths are relative to the project root
(the parent of this file's folder).
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CAMS = list("ABCDEFGHIJKLM")
CI = {c: i for i, c in enumerate(CAMS)}
SCORED = list("ABCDEFGH")
NM = 1440
KINDS = ["forecast", "hidden", "hidden-future", "missing"]
TRAIN_DAYS = ["2026-09-04", "2026-09-05", "2026-09-11", "2026-09-12"]
TEST_DAYS = ["2026-09-18", "2026-09-19"]
WEEKDAY = {"2026-09-04": "Fri", "2026-09-05": "Sat", "2026-09-11": "Fri", "2026-09-12": "Sat",
           "2026-09-18": "Fri", "2026-09-19": "Sat"}
HIDDEN = {"Fri": ["B", "G"], "Sat": ["D"]}


def _check_inside(p: Path):
    p = Path(p).resolve()
    if not str(p).startswith(str(ROOT)):
        raise RuntimeError(f"path outside project: {p}")
    return p


# ---------------------------------------------------------------- prayer times
# Astronomically computed (NOAA solar-position approximation), Madinah
# 24.4672 N, 39.6111 E, UTC+3; Asr shadow factor 1; Isha = Maghrib + 90 min
# (Umm al-Qura convention).  Public, free, not about the crowd.
LAT, LON, TZ = 24.4672, 39.6111, 3


def prayer_times(day: str) -> dict:
    doy = pd.Timestamp(day).dayofyear
    g = 2 * math.pi / 365 * (doy - 1)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    la = math.radians(LAT)

    def ha(alt):
        c = (math.sin(math.radians(alt)) - math.sin(la) * math.sin(decl)) / (math.cos(la) * math.cos(decl))
        return math.degrees(math.acos(c))
    noon = 720 - 4 * LON - eqt + TZ * 60
    sunset = noon + 4 * ha(-0.833)
    z = abs(la - decl)
    asr = noon + 4 * ha(math.degrees(math.atan(1 / (1 + math.tan(z)))))
    return {"dhuhr": noon, "asr": asr, "maghrib": sunset, "isha": sunset + 90}


def warp_map(target_day: str, source_day: str) -> np.ndarray:
    """For each target minute t (0..1439) the matching source-day minute (float),
    piecewise linear through the four prayer anchors."""
    pt, ps = prayer_times(target_day), prayer_times(source_day)
    keys = ["dhuhr", "asr", "maghrib", "isha"]
    xt = np.array([pt[k] for k in keys])
    xs = np.array([ps[k] for k in keys])
    t = np.arange(NM, dtype=float)
    out = np.interp(t, xt, xs)
    out[t < xt[0]] = t[t < xt[0]] + (xs[0] - xt[0])
    out[t > xt[-1]] = t[t > xt[-1]] + (xs[-1] - xt[-1])
    return out


# ---------------------------------------------------------------- data
def load():
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test.csv")
    days = {}
    for day, g in pd.concat([tr, te[te.people.notna()]]).groupby("day"):
        W = np.full((NM, len(CAMS)), np.nan)
        W[g.minute_of_day.values, [CI[u[-1]] for u in g.unit]] = g.people.values
        days[day] = W
    return days, tr, te


def test_layout(te: pd.DataFrame, day: str) -> pd.DataFrame:
    h = te[(te.day == day) & te.kind.notna()].copy()
    h["cam"] = h.unit.str[-1]
    h["m"] = h.minute_of_day.astype(int)
    h["now_m"] = h.now_minute_of_day
    return h[["id", "day", "cam", "m", "kind", "now_m", "horizon"]].reset_index(drop=True)


def released_mask(te, day):
    """Boolean (NM x cams): cell has a released value on the test day."""
    g = te[(te.day == day) & te.people.notna()]
    M = np.zeros((NM, len(CAMS)), bool)
    M[g.minute_of_day.values, [CI[u[-1]] for u in g.unit]] = True
    return M


def any_row_mask(te, day):
    g = te[te.day == day]
    M = np.zeros((NM, len(CAMS)), bool)
    M[g.minute_of_day.values, [CI[u[-1]] for u in g.unit]] = True
    return M


def simulate(truth: np.ndarray, te: pd.DataFrame, layout_day: str, shift: int, hidden: list,
             vday: str, cams=SCORED):
    """Copy the test day's hole layout (shifted by `shift` minutes) onto a day with
    known truth.  Returns (released wide, holes frame with truth).
    Hidden cameras get `hidden` (the validation day's weekday hidden set)."""
    lay = test_layout(te, layout_day)
    rel_t = released_mask(te, layout_day)
    lay_hidden = HIDDEN[WEEKDAY[layout_day]]
    # released pattern of the layout day; hidden cams of layout get the
    # pattern of the union of visible cams (minute released for anyone)
    any_rel = rel_t[:, [CI[c] for c in SCORED if c not in lay_hidden]].any(1)
    R = np.full_like(truth, np.nan)
    rows = []
    vis = [c for c in cams if c not in hidden]
    # per-minute kinds of layout
    k_of = {}
    for r in lay.itertuples():
        k_of[(r.m, r.cam)] = (r.kind, r.now_m)
    nows = sorted(lay.now_m.dropna().unique())
    for m in range(NM):
        ms = m - shift
        if ms < 0 or ms >= NM:
            continue
        for c in cams:
            j = CI[c]
            y = truth[m, j]
            if c in hidden:
                if any_rel[ms]:
                    rows.append((c, m, "hidden", np.nan, y))
                else:
                    # forecast-window minute of layout -> hidden-future
                    kk = None
                    for vc in [x for x in SCORED if x not in lay_hidden]:
                        if (ms, vc) in k_of and k_of[(ms, vc)][0] == "forecast":
                            kk = k_of[(ms, vc)]
                            break
                    if kk is not None:
                        rows.append((c, m, "hidden-future", kk[1] + shift, y))
                continue
            src = c if c not in lay_hidden else None
            if src is None:
                # layout hides this cam: use pattern of a visible proxy (A)
                src = "A"
            if rel_t[ms, CI[src]] and not (src != c and False):
                R[m, j] = y
            elif (ms, src) in k_of:
                kd, nw = k_of[(ms, src)]
                if kd in ("forecast", "missing"):
                    rows.append((c, m, kd, nw + shift if kd == "forecast" else np.nan, y))
    # non-scored cams (I..M) never released in simulation
    H = pd.DataFrame(rows, columns=["cam", "m", "kind", "now_m", "y"])
    H["day"] = vday
    H = H[H.y.notna()].reset_index(drop=True)
    H["horizon"] = np.where(H.kind.isin(["forecast", "hidden-future"]), H.m - H.now_m, np.nan)
    return R, H


# ---------------------------------------------------------------- references
def last_before(R, j, now):
    col = R[: int(now) + 1, j]
    idx = np.where(~np.isnan(col))[0]
    return col[idx[-1]] if len(idx) else np.nan


def hidden_ranking(train_wides: list, hidden_cam: str):
    """Best-matching visible camera ranking and scales from full-truth days."""
    j = CI[hidden_cam]
    res = []
    for c in SCORED:
        if c == hidden_cam:
            continue
        k = CI[c]
        a, b = [], []
        for W in train_wides:
            ok = ~np.isnan(W[:, j]) & ~np.isnan(W[:, k])
            a.append(W[ok, j]); b.append(W[ok, k])
        a = np.concatenate(a); b = np.concatenate(b)
        if len(a) < 100:
            continue
        s = a.sum() / b.sum()
        res.append((np.mean(np.abs(a - s * b)), c, s))
    res.sort()
    return [(c, s) for _, c, s in res]


def ref_hidden_series(R, ranking):
    out = np.full(NM, np.nan)
    for c, s in reversed(ranking):
        v = R[:, CI[c]] * s
        out = np.where(~np.isnan(v), v, out)
    return out


def references(R, H, ranking_by_cam):
    ref = np.full(len(H), np.nan)
    hser = {c: ref_hidden_series(R, rk) for c, rk in ranking_by_cam.items()}
    for i, r in enumerate(H.itertuples()):
        j = CI[r.cam]
        if r.kind == "forecast":
            ref[i] = last_before(R, j, r.now_m)
        elif r.kind == "hidden":
            ref[i] = hser[r.cam][r.m]
        elif r.kind == "hidden-future":
            s = hser[r.cam][: int(r.now_m) + 1]
            idx = np.where(~np.isnan(s))[0]
            ref[i] = s[idx[-1]] if len(idx) else np.nan
        elif r.kind == "missing":
            col = R[:, j]
            lo = np.where(~np.isnan(col[: r.m]))[0]
            hi = np.where(~np.isnan(col[r.m + 1:]))[0]
            if len(lo) and len(hi):
                a, b = lo[-1], r.m + 1 + hi[0]
                ref[i] = col[a] + (col[b] - col[a]) * (r.m - a) / (b - a)
            elif len(lo):
                ref[i] = col[lo[-1]]
            elif len(hi):
                ref[i] = col[r.m + 1 + hi[0]]
    return ref


def score(H, pred_col="pred", ref_col="ref"):
    out = {}
    for k in KINDS:
        g = H[(H.kind == k) & H.cam.isin(SCORED) & H[ref_col].notna() & H.y.notna()]
        if len(g) == 0:
            continue
        if g[pred_col].isna().any():
            raise ValueError(f"{g[pred_col].isna().sum()} missing predictions for {k}")
        out[k] = np.mean(np.abs(g[pred_col] - g.y)) / np.mean(np.abs(g[ref_col] - g.y))
    if len(out) == 4:
        out["score"] = np.mean([out[k] for k in KINDS])
    return out
