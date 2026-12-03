"""
Round 41, section 5A + 0b: a schematic site model, camera -> mount assignments scored against the data, and the corrected
camera map. Geometry in metres, origin = the centre of Masjid Al-Ghamama, x east, y north; measured on image 02
(Google Earth, 40 m = 174.3 px -> 4.36 px/m; image 01's 10 m bar gives the same building size) and the shot plan.
Mount positions: Pole 1 = shot-plan red square (about 10 m N of the NW corner, by the minaret: images 03, 40-46);
Pole 2 = E / SE by the Parking 2 entrance and the lattice wall (60, 61, 69; position uncertain by ~20 m); Pole 3 = in front
of Taiba hotel's curved facade (66); kiosk singles (50-52); lamp arm on the SE road (67, 68).
Assignment scoring (after the salam, round 39 lead-lag table, all days):
  S1 lag-0 grouping: share of strong lag-0 pairs (corr0 >= 0.45, |lag| <= 0.5) on the same mount, minus the share of
     same-mount pairs with |lag| >= 2 (a fixed head cannot see the same people minutes apart)
  S2 walking speed: straight distance between view centroids (mount + 20 m along the view) for the ordered pairs
     A->D (4.2 min), A->B (5.4), A->H (3.6), D->B (1.2); speed fitted through the origin; score 1 if 40-80 m/min, scaled
     down outside; plus R^2 of distance on lag
  S3 count vs view: Spearman correlation of the mean count (A 212, E 259, F 134, D 27, C 26, B 23, H 15, G 8) with the
     view width class of the assigned head (wide plaza 3, medium 2, narrow path 1)
  S4 side: A/E/F on the Haram side (x > 0 or y > 40) and B/D/G on the hotel side (x < 0 or y < -30): share satisfied
  total = S1 + S2 + S3 + S4 (each in [0, 1] or [-1, 1])
    python methods/r41_site.py -> cache/r41/site.json, reports/figures/round41_site_schematic.png,
                                  reports/figures/round41_camera_map.png (+ the same file as round39_camera_map.png),
                                  reports/figures/round41_site.txt
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

FIG = os.path.join(ev.ROOT, "reports", "figures")
OUT = os.path.join(ev.CACHE_DIR, "r41")
PXM = 174.3 / 40.0
CX, CY = 872, 830                      # mosque centre on image 02 (px)

NODES = {
    "mosque_centre": (0, 0), "mosque_NW": (-19, 15), "mosque_NE": (19, 15), "mosque_SE": (19, -15), "mosque_SW": (-19, -15),
    "arcade_doors_N": (0, 16), "minaret_NW": (-18, 13),
    "kiosk_row_W": (-45, 55), "kiosk_row_E": (45, 55), "kiosk_walkway": (0, 50),
    "abu_bakr": (-62, 37), "taiba_front": (-28, -40), "w_hotels": (-80, -10),
    "haram_gate_8": (93, 40), "umbrella_edge": (94, 0), "e_booth_row": (54, -15),
    "parking2_entrance": (102, -21), "exhibition": (140, -10), "se_road": (85, -45),
    "n_plaza": (0, 32), "e_plaza": (45, 0), "s_plaza": (5, -42), "w_plaza": (-38, 0),
}
EDGES = [  # (a, b, width m, kind, before the prayer, after the salam)
    ("haram_gate_8", "n_plaza", 20, "wide", "W->E (to the Haram)", "E->W (exit wave)"),
    ("umbrella_edge", "e_plaza", 30, "wide", "W->E", "E->W"),
    ("parking2_entrance", "e_booth_row", 10, "medium", "from the parking: E->W? (buses, cars) / to the Haram", "to the parking"),
    ("e_booth_row", "e_plaza", 12, "medium", "N-S", "N-S"),
    ("e_plaza", "s_plaza", 15, "wide", "S->E (hotels -> Haram)", "E->S (Haram -> hotels)"),
    ("s_plaza", "taiba_front", 6, "narrow", "SW->E", "E->SW"),
    ("taiba_front", "w_hotels", 8, "medium", "W->E", "E->W"),
    ("n_plaza", "kiosk_walkway", 4, "narrow", "along the kiosks to the Haram (image 54)", "from the Haram"),
    ("n_plaza", "minaret_NW", 10, "wide", "W->E", "E->W"),
    ("minaret_NW", "abu_bakr", 8, "medium", "NW->E", "E->NW (ziyarah stop)"),
    ("minaret_NW", "w_plaza", 3, "narrow", "strip along the W wall (barriers, 07-11)", "N->S"),
    ("w_plaza", "taiba_front", 6, "narrow", "", ""),
    ("w_plaza", "w_hotels", 10, "medium", "W->E", "E->W"),
    ("mosque_NE", "e_plaza", 3, "narrow", "strip along the E wall", ""),
    ("n_plaza", "e_plaza", 15, "wide", "", ""),
]
MOUNTS = {"P1": (-21, 24), "P2": (50, -12), "P3": (-25, -38), "K1": (-20, 52), "K2": (15, 52), "LAMP": (85, -42)}
# view headings available per mount (deg, 0 = east, 90 = north) with a width class
HEADS = {
    "P1": {"N": (90, 3), "E": (0, 3), "W": (180, 2), "S": (270, 1), "NE": (45, 3), "top": (None, 2)},
    "P2": {"W": (180, 3), "E": (0, 3), "NE": (45, 3), "N": (90, 2), "S": (270, 2)},
    "P3": {"NE": (30, 2), "E": (0, 2), "W": (190, 1), "N": (100, 1)},
    "K1": {"N": (90, 2)}, "K2": {"N": (90, 2)}, "LAMP": {"NW": (135, 1)},
}
COUNT = {"A": 212, "E": 259, "F": 134, "D": 27, "C": 26, "B": 23, "H": 15, "G": 8}
HYP = {
    "H1: A/E/F Pole 2 (E, Haram side); B/D/G Pole 3 (Taiba); C, H Pole 1": {
        "A": ("P2", "E"), "E": ("P2", "NE"), "F": ("P2", "N"), "D": ("P3", "NE"), "B": ("P3", "W"), "G": ("P3", "N"),
        "C": ("P1", "E"), "H": ("P1", "W")},
    "H2: A/E/F Pole 1 (N plaza); B/D/G Pole 3; C Pole 2; H Pole 1 W": {
        "A": ("P1", "NE"), "E": ("P1", "N"), "F": ("P1", "E"), "D": ("P3", "NE"), "B": ("P3", "W"), "G": ("P3", "N"),
        "C": ("P2", "E"), "H": ("P1", "W")},
    "H3: A/E/F Pole 2; B/D/G Pole 1 (W / Abu Bakr side); C, H Pole 3": {
        "A": ("P2", "E"), "E": ("P2", "NE"), "F": ("P2", "N"), "D": ("P1", "S"), "B": ("P1", "W"), "G": ("P1", "top"),
        "C": ("P3", "NE"), "H": ("P3", "E")},
    "H4: A/E/F Pole 2; B/G Pole 3; D Pole 1 (S strip); C Pole 1 E; H kiosk": {
        "A": ("P2", "E"), "E": ("P2", "NE"), "F": ("P2", "N"), "D": ("P1", "S"), "B": ("P3", "W"), "G": ("P3", "N"),
        "C": ("P1", "E"), "H": ("K1", "N")},
}
LAGS = [("A", "D", 4.2), ("A", "B", 5.4), ("A", "H", 3.6), ("D", "B", 1.2)]


def leadlag_after():
    txt = open(os.path.join(FIG, "round39_leadlag.txt"), encoding="utf-8").read()
    sec = txt.split("## phase = after")[1].split("## phase")[0]
    out = {}
    for line in sec.splitlines():
        m = re.match(r"([A-H])-([A-H])\s*\|\s*([+-][\d.]+)±[\d.]+ c([\d.]+)", line)
        if m:
            out[(m.group(1), m.group(2))] = (float(m.group(3)), float(m.group(4)))
    return out


def centroid(mount, head, d=20.0):
    x, y = MOUNTS[mount]
    ang = HEADS[mount][head][0]
    if ang is None:
        return x, y
    return x + d * np.cos(np.radians(ang)), y + d * np.sin(np.radians(ang))


def score(hyp, LL):
    same = lambda a, b: hyp[a][0] == hyp[b][0]  # noqa: E731
    strong = [(a, b) for (a, b), (lag, c) in LL.items() if c >= 0.45 and abs(lag) <= 0.5]
    s1a = np.mean([same(a, b) for a, b in strong]) if strong else 0.0
    sm = [(a, b) for (a, b) in LL if same(a, b)]
    s1b = np.mean([abs(LL[p][0]) >= 2 for p in sm]) if sm else 0.0
    S1 = float(s1a - s1b)
    dist = np.array([np.hypot(*np.subtract(centroid(*hyp[a]), centroid(*hyp[b]))) for a, b, _ in LAGS])
    lag = np.array([l for _, _, l in LAGS])
    v = float((dist * lag).sum() / (lag * lag).sum())
    r2 = float(1 - ((dist - v * lag) ** 2).sum() / ((dist - dist.mean()) ** 2).sum())
    sp = 1.0 if 40 <= v <= 80 else max(0.0, 1 - abs(np.log(v / (40 if v < 40 else 80))) / np.log(4))
    S2 = float(0.5 * sp + 0.5 * max(r2, 0))
    from scipy.stats import spearmanr
    cams = list(COUNT)
    S3 = float(spearmanr([COUNT[c] for c in cams], [HEADS[hyp[c][0]][hyp[c][1]][1] for c in cams])[0])
    side = []
    for c in "AEF":
        x, y = MOUNTS[hyp[c][0]]
        side.append(x > 0 or y > 40)
    for c in "BDG":
        x, y = MOUNTS[hyp[c][0]]
        side.append(x < 0 or y < -30)
    S4 = float(np.mean(side))
    return dict(S1=S1, S1_same_strong=float(s1a), S1_same_lagged=float(s1b), speed=v, r2=r2, S2=S2, S3=S3, S4=S4,
                total=S1 + S2 + S3 + S4)


def px(x, y):
    return CX + PXM * x, CY - PXM * y


def draw_schematic(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle, Wedge
    fig, ax = plt.subplots(figsize=(13, 10))
    ax.set_facecolor("#f7f6f2")
    ax.add_patch(Circle((0, 0), 43, fc="#ece9df", ec="#9a978c", lw=1.5))
    ax.add_patch(Rectangle((-19, -15), 38, 30, fc="#3b3a36", ec="black"))
    ax.add_patch(Rectangle((-19, 12), 38, 4, fc="#8c7a5b", ec="black"))
    ax.text(0, 0, "Masjid\nAl-Ghamama", color="white", ha="center", va="center", fontsize=10)
    ax.text(0, 18, "arcade + doors (N)", ha="center", fontsize=8)
    ax.plot(-18, 13, "^", ms=10, color="#8c7a5b")
    for x0 in range(-45, 46, 15):
        ax.add_patch(Rectangle((x0 - 5, 54), 10, 5, fc="#c9b88f", ec="#6b5d3c"))
    ax.text(0, 62, "kiosk row (N)", ha="center", fontsize=9)
    ax.add_patch(Circle((-62, 37), 7, fc="#d8d3c4", ec="#6b5d3c"))
    ax.text(-62, 47, "Masjid Abu Bakr", ha="center", fontsize=9)
    ax.add_patch(Wedge((-60, -75), 45, 20, 80, width=10, fc="#b9c6d6", ec="#4b5a6b"))
    ax.text(-58, -52, "Taiba hotel\n(curved facade)", ha="center", fontsize=9)
    ax.add_patch(Rectangle((94, -10), 40, 110, fc="#efe6cf", ec="#b8a77a"))
    ax.text(114, 60, "Haram\numbrella\nplazas", ha="center", fontsize=9)
    ax.add_patch(Rectangle((120, -45), 50, 30, fc="#e0b3a3", ec="#a0533b"))
    ax.text(145, -30, "exhibition\n(red roofs)", ha="center", fontsize=8)
    ax.add_patch(Rectangle((96, -60), 10, 50, fc="#c8c8c8", ec="#7a7a7a"))
    ax.text(101, -64, "road +\nParking 2 entrance", ha="center", fontsize=8, va="top")
    for x0, y0 in ((54, 10), (54, -5), (54, -20), (54, -35), (54, -50)):
        ax.add_patch(Rectangle((x0 - 3, y0 - 4), 6, 8, fc="#c9b88f", ec="#6b5d3c"))
    ax.text(62, -55, "E booth row", fontsize=8)
    lw = {"wide": 7, "medium": 4, "narrow": 1.6}
    for a, b, w, k, bef, aft in EDGES:
        (x0, y0), (x1, y1) = NODES[a], NODES[b]
        ax.plot([x0, x1], [y0, y1], color="#2a78d6", lw=lw[k], alpha=0.55, solid_capstyle="round")
        L = np.hypot(x1 - x0, y1 - y0)
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{L:.0f} m", fontsize=7, color="#173f73")
    for (x0, y0, x1, y1) in ((92, 30, 50, 30), (50, 2, 8, -40), (5, -44, -26, -40), (40, 32, -20, 26)):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#eb6834", lw=2.2))
    ax.text(70, 36, "after the salam: exit wave E -> W / SW", color="#eb6834", fontsize=9)
    mc = {"P1": "#7a3db8", "P2": "#1baf7a", "P3": "#d12f2f", "K1": "#555", "K2": "#555", "LAMP": "#555"}
    for m, (x, y) in MOUNTS.items():
        ax.plot(x, y, "o", ms=13 if m.startswith("P") else 8, mfc=mc[m], mec="white", mew=2, zorder=5)
        ax.text(x + 2.5, y + 2.5, m, fontsize=11 if m.startswith("P") else 8, weight="bold", color=mc[m], zorder=6)
        for h, (ang, wc) in HEADS[m].items():
            if ang is None:
                continue
            r = 14 + 4 * wc
            ax.add_patch(Wedge((x, y), r, ang - 22, ang + 22, fc=mc[m], alpha=0.12, ec=mc[m], lw=0.6))
    ax.plot([-150, -130], [-95, -95], color="black", lw=4)
    ax.text(-150, -92, "20 m", fontsize=9)
    ax.annotate("N", xy=(160, 95), xytext=(160, 80), ha="center", arrowprops=dict(arrowstyle="-|>", lw=2))
    ax.set_xlim(-155, 175)
    ax.set_ylim(-100, 100)
    ax.set_aspect("equal")
    ax.set_title("Round 41: schematic of the plaza (metres; origin = mosque centre). Blue = paths (thick wide, thin narrow), "
                 "dots = camera mounts with their possible view cones", fontsize=10)
    ax.set_xticks(range(-150, 176, 25))
    ax.set_yticks(range(-100, 101, 25))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def draw_map(best, alt, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Wedge, FancyArrowPatch
    from PIL import Image
    X0, Y0, X1, Y1 = 380, 430, 1470, 1180
    im = Image.open(os.path.join(ev.ROOT, "reports", "ghamama", "02_aerial_wide.png")).convert("RGB")
    a = np.asarray(im.crop((X0, Y0, X1, Y1)))
    fig, ax = plt.subplots(figsize=(15, 10.4))
    ax.imshow(a, extent=(X0, X1, Y1, Y0))
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y1, Y0)
    ax.set_xticks([])
    ax.set_yticks([])
    halo = [pe.withStroke(linewidth=3, foreground="black")]
    for (x0, y0, x1, y1) in ((92, 30, 50, 30), (50, 2, 8, -40), (5, -44, -26, -40), (40, 32, -20, 26), (-20, 26, -60, 35)):
        ax.add_patch(FancyArrowPatch(px(x0, y0), px(x1, y1), arrowstyle="-|>", mutation_scale=22, lw=3, color="white", alpha=0.7))
    col = {"A": "#2a78d6", "E": "#2a78d6", "F": "#2a78d6", "D": "#eb6834", "B": "#eb6834", "G": "#eb6834", "C": "#e87ba4", "H": "#eda100"}
    conf = {"A": "-", "E": "-", "F": "-", "D": "--", "B": "--", "G": ":", "C": ":", "H": ":"}
    off = {}
    for c, (m, h) in best.items():
        x, y = MOUNTS[m]
        ang = HEADS[m][h][0]
        X, Y = px(x, y)
        k = off.get(m, 0)
        off[m] = k + 1
        ax.add_patch(Wedge((X, Y), 95 if c in "AEF" else 70, -ang - 18, -ang + 18, facecolor=col[c], alpha=0.25,
                           edgecolor=col[c], lw=2, ls=conf[c]))
        tx, ty = X + 75 * np.cos(np.radians(ang)), Y - 75 * np.sin(np.radians(ang))
        ax.text(tx, ty, c, color="white", fontsize=16, weight="bold", path_effects=halo, ha="center", va="center")
    for c, (m, h) in alt.items():
        if alt[c] == best[c]:
            continue
        x, y = MOUNTS[m]
        ang = HEADS[m][h][0] or 90
        X, Y = px(x, y)
        tx, ty = X + 45 * np.cos(np.radians(ang)), Y - 45 * np.sin(np.radians(ang))
        ax.annotate("", xy=(tx, ty), xytext=(X, Y), arrowprops=dict(arrowstyle="->", color=col[c], lw=1.8, ls="--"))
        ax.text(tx, ty, c + "'", color=col[c], fontsize=12, weight="bold", path_effects=halo)
    mc = {"P1": "#c084fc", "P2": "#34d399", "P3": "#f87171", "K1": "#d4d4d4", "K2": "#d4d4d4", "LAMP": "#d4d4d4"}
    lab = {"P1": "Pole 1 (NW, by the minaret)", "P2": "Pole 2 (E/SE, Parking 2; +-20 m)", "P3": "Pole 3 (Taiba hotel)",
           "K1": "kiosk cam", "K2": "kiosk cam", "LAMP": "lamp cam"}
    for m, (x, y) in MOUNTS.items():
        X, Y = px(x, y)
        ax.plot(X, Y, "s" if m.startswith("P") else "o", ms=13 if m.startswith("P") else 8, mfc=mc[m], mec="black", mew=1.5, zorder=6)
        ax.text(X + 10, Y + 22, lab[m], color=mc[m], fontsize=9, path_effects=halo, zorder=7)
    for (x, y, s) in ((-62, 45, "Masjid Abu Bakr"), (0, -5, "Ghamama"), (102, -30, "Parking 2"), (-55, -55, "Taiba hotel"),
                      (105, 70, "Haram umbrellas"), (0, 60, "kiosk row")):
        X, Y = px(x, y)
        ax.text(X, Y, s, color="#fde68a", fontsize=9, ha="center", path_effects=halo)
    ax.plot([400, 400 + 20 * PXM], [1160, 1160], color="white", lw=4)
    ax.text(400, 1150, "20 m", color="white", fontsize=10, path_effects=halo)
    hs = [Line2D([], [], marker="o", ls="", ms=11, mfc=v, mec="white", label=k) for k, v in
          (("A/E/F: Haram side, move first", "#2a78d6"), ("D/B/G: hotel side, +4-5 min", "#eb6834"),
           ("C: N plaza / arcade (Jumu'ah rows)", "#e87ba4"), ("H: Abu Bakr path", "#eda100"))]
    hs += [Line2D([], [], color="white", ls=v, lw=2, label=f"{k} confidence") for k, v in (("high", "-"), ("medium", "--"), ("low", ":"))]
    hs += [Line2D([], [], color="white", ls="--", lw=1.5, marker=">", label="X' = second-best assignment")]
    lg = ax.legend(handles=hs, loc="lower right", fontsize=9, facecolor="#1a1a19", edgecolor="#52514e", labelcolor="white")
    lg.get_frame().set_alpha(0.85)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    L = []
    say = lambda s="": (print(s), L.append(s))  # noqa: E731
    LL = leadlag_after()
    say("# Round 41 section 5A: site model and camera -> mount assignments (methods/r41_site.py)")
    say("## Measured distances (m, straight; origin = mosque centre)")
    for a, b in (("mosque_centre", "umbrella_edge"), ("mosque_centre", "kiosk_row_W"), ("mosque_centre", "abu_bakr"),
                 ("mosque_centre", "taiba_front"), ("mosque_centre", "parking2_entrance")):
        say(f"  {a} -> {b}: {np.hypot(*np.subtract(NODES[a], NODES[b])):.0f} m")
    for a, b in (("P1", "P2"), ("P1", "P3"), ("P2", "P3")):
        say(f"  {a} -> {b}: {np.hypot(*np.subtract(MOUNTS[a], MOUNTS[b])):.0f} m")
    say("## Paths (length, width, direction)")
    for a, b, w, k, bef, aft in EDGES:
        say(f"  {a} - {b}: {np.hypot(*np.subtract(NODES[a], NODES[b])):.0f} m, ~{w} m wide ({k}); before: {bef or '-'}; after: {aft or '-'}")
    say("## Assignment scores")
    res = {}
    for name, hyp in HYP.items():
        s = score(hyp, LL)
        res[name] = s
        say(f"  {name}\n     S1 lag-0 grouping {s['S1']:+.2f} (strong lag-0 pairs on one mount {s['S1_same_strong']:.2f}, same-mount "
            f"pairs with |lag| >= 2: {s['S1_same_lagged']:.2f}) | S2 speed {s['speed']:.0f} m/min, R2 {s['r2']:+.2f} -> {s['S2']:.2f} | "
            f"S3 count vs view {s['S3']:+.2f} | S4 side {s['S4']:.2f} | TOTAL {s['total']:+.2f}")
    rank = sorted(res, key=lambda k: -res[k]["total"])
    best, alt = HYP[rank[0]], HYP[rank[1]]
    say(f"  ranking: " + " > ".join(r.split(':')[0] for r in rank))
    site = dict(units="metres; origin = mosque centre; x east, y north", nodes=NODES,
                edges=[dict(a=a, b=b, length=round(float(np.hypot(*np.subtract(NODES[a], NODES[b]))), 1), width=w, kind=k,
                            before=bef, after=aft) for a, b, w, k, bef, aft in EDGES],
                mounts=MOUNTS, view_cones={m: {h: dict(direction_deg=a, width_class=c, range_m=20 + 5 * c) for h, (a, c) in hs.items()}
                                           for m, hs in HEADS.items()},
                assignments={k: {c: list(v) for c, v in h.items()} for k, h in HYP.items()},
                scores=res, best=rank[0], second=rank[1])
    json.dump(site, open(os.path.join(OUT, "site.json"), "w", encoding="utf-8"), indent=1)
    draw_schematic(os.path.join(FIG, "round41_site_schematic.png"))
    old = os.path.join(FIG, "round39_camera_map.png")
    bak = os.path.join(OUT, "round39_camera_map_before.png")
    if os.path.exists(old) and not os.path.exists(bak):
        shutil.copy(old, bak)
    draw_map(best, alt, os.path.join(FIG, "round41_camera_map.png"),
             f"Round 41 (corrects round 39: Pole 1 at the NW corner). Best: {rank[0].split(';')[0]}...; X' = {rank[1].split(':')[0]} "
             f"(scores {res[rank[0]]['total']:+.2f} vs {res[rank[1]]['total']:+.2f}: a near tie)")
    shutil.copy(os.path.join(FIG, "round41_camera_map.png"), old)
    open(os.path.join(FIG, "round41_site.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
