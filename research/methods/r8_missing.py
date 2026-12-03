"""
Round 8, Idea 4 (missing): gate M4's group half where group has no partner.

M4 = 0.5 v2 + 0.5 group (round 6). Group bends the straight line like a released strong partner;
where no partner is released (at that minute, at both gap ends), its prediction IS the straight
line. Then M4's group half adds nothing but the line.
  M4G      v2 where group equals the line (to 1e-6), M4 elsewhere
  M4AEF-G  the same gating applied to M4AEF (round 7: the v2 half from the dedicated A/E/F model)
Cameras C, D and H have no strong partner on the training days, so for them M4G is v2 everywhere;
the report separates them from the simultaneous-dropout cases on A, E, F, B, G.

Inputs (cached bench runs, no refit): v2__<design>, miss_group__<design>, r7_v2var__<design>
(column MB-AEF). Real test: compose.py sources "v2", "miss:group", cache/r7_real_v2var.pkl.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

AEF = ("cam_A", "cam_E", "cam_F")


def bench(design: str) -> pd.DataFrame:
    v2 = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"v2__{design}__fold_full__s0.pkl")).holes
    gr = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"miss_group__{design}__fold_full__s0.pkl")).holes
    r7 = pd.read_pickle(os.path.join(ev.CACHE_DIR, f"r7_v2var__{design}.pkl"))
    h = v2[v2.kind == "missing"].copy().rename(columns={"pred": "v2"})
    h["group"] = gr.set_index("id").pred.reindex(h.id).values
    h["MB-AEF"] = r7.set_index("id")["MB-AEF"].reindex(h.id).values
    assert np.isfinite(h[["group", "MB-AEF"]]).all().all()
    return add_variants(h)


def add_variants(h: pd.DataFrame) -> pd.DataFrame:
    h = h.copy()
    aef = h.unit.isin(AEF).values
    v2aef = np.where(aef, h["MB-AEF"], h.v2)
    h["M4"] = 0.5 * h.v2 + 0.5 * h.group
    h["M4AEF"] = 0.5 * v2aef + 0.5 * h.group
    h["no_partner"] = np.abs(h.group - h.reference) < 1e-6
    h["M4G"] = np.where(h.no_partner, h.v2, h.M4)
    h["M4AEF-G"] = np.where(h.no_partner, v2aef, h.M4AEF)
    return h


def real() -> pd.DataFrame:
    from methods import compose as C
    _, _, holes = ev.load_data()
    h = holes[holes.kind == "missing"].copy()
    h["v2"] = C.source("v2").reindex(h.id).values
    h["group"] = C.source("miss:group").reindex(h.id).values
    R = pd.read_pickle(os.path.join(ev.CACHE_DIR, "r7_real_v2var.pkl")).set_index("id")
    h["MB-AEF"] = R["MB-AEF"].reindex(h.id).values
    return add_variants(h)
