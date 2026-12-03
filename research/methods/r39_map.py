"""
Round 39, task 3: approximate camera map on image 02 (Google Earth, north up, 40 m = 174 px -> 4.36 px/m).
Spots / view directions / roles / confidence are the round 39 synthesis (reports/round_39_report.md section 3) of:
the after-salam order (methods/r39_leadlag.py), view size (mean counts), near-copies (A-E), Jumu'ah fingerprints
(methods/r39_fingerprints.py), the CCTV pole at the NE corner (image 03) and the paths in 01, 02, 07-11, 32.
    python methods/r39_map.py -> reports/figures/round39_camera_map.png
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluation as ev  # noqa: E402

PXM = 174.3 / 40.0
X0, Y0, X1, Y1 = 380, 430, 1470, 1180
ROLE_COL = {"Haram side": "#2a78d6", "hotel side": "#eb6834", "parking side": "#1baf7a", "mosque arcade": "#e87ba4",
            "Abu Bakr path": "#eda100", "unplaced (test week only)": "#c3c2b7"}
CONF_LS = {"high": "-", "medium": "--", "low": ":"}
# cam: (x, y, view angle deg (0 = east, 90 = north), cone half-width, role, confidence, label offset)
CAMS = {
    "A": (962, 772, 120, 28, "Haram side", "high", (14, -20)),
    "E": (968, 778, 100, 38, "Haram side", "high", (24, 4)),
    "F": (975, 790, 10, 30, "Haram side", "medium", (16, 22)),
    "D": (770, 868, 195, 25, "hotel side", "medium", (-48, -6)),
    "B": (842, 985, 250, 20, "hotel side", "low", (-30, 22)),
    "G": (852, 990, 290, 15, "hotel side", "low", (10, 26)),
    "C": (872, 770, 270, 30, "mosque arcade", "medium", (-40, -12)),
    "H": (735, 735, 145, 22, "Abu Bakr path", "low", (-34, -14)),
}
ALTS = {  # second hypotheses (hollow markers)
    "D'": (875, 1010, 270, "hotel side (S belt, image 08)"),
    "B'": (690, 610, 110, "Abu Bakr / Ali path (N)"),
    "G'": (700, 600, 110, "with B'"),
    "C'": (1240, 700, 0, "overflow prayer rows at the umbrella edge"),
    "H'": (1080, 960, 330, "parking side: E side by the library, road to Parking 2"),
    "F'": (1060, 700, 20, "N plaza, wide view toward the umbrellas"),
}
IM = (880, 600)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Wedge, FancyArrowPatch
    from PIL import Image
    im = Image.open(os.path.join(ev.ROOT, "reports", "ghamama", "02_aerial_wide.png")).convert("RGB")
    a = np.asarray(im.crop((X0, Y0, X1, Y1)))
    fig, ax = plt.subplots(figsize=(15, 10.4))
    ax.imshow(a, extent=(X0, X1, Y1, Y0))
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y1, Y0)
    ax.set_xticks([])
    ax.set_yticks([])
    halo = [pe.withStroke(linewidth=3, foreground="black")]
    # flows after the salam
    for (x0, y0, x1, y1) in ((1330, 690, 1010, 700), (1010, 700, 780, 760), (780, 760, 640, 900), (930, 905, 860, 1080),
                             (1010, 700, 640, 640)):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=22, lw=3,
                                     color="white", alpha=0.75))
    ax.text(1150, 760, "after the salam:\nHaram -> plaza -> hotels", color="white", fontsize=10, path_effects=halo)
    R = 60.0
    for c, (x, y, ang, hw, role, conf, off) in CAMS.items():
        col = ROLE_COL[role]
        w = Wedge((x, y), R * (1.5 if c in "AEF" else 1.0), -ang - hw, -ang + hw, facecolor=col, alpha=0.28,
                  edgecolor=col, lw=2, ls=CONF_LS[conf])
        ax.add_patch(w)
        ax.plot(x, y, "o", ms=11, mfc=col, mec="white", mew=2)
        ax.text(x + off[0], y + off[1], c, color="white", fontsize=17, weight="bold", path_effects=halo)
    for c, (x, y, ang, note) in ALTS.items():
        col = ROLE_COL["parking side"] if c == "H'" else ROLE_COL[CAMS[c[0]][4]]
        ax.plot(x, y, "o", ms=11, mfc="none", mec=col, mew=2.5)
        ax.annotate("", xy=(x + 34 * np.cos(np.radians(ang)), y - 34 * np.sin(np.radians(ang))), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color=col, lw=2))
        ax.text(x + 10, y - 14, c, color=col, fontsize=13, weight="bold", path_effects=halo)
    ax.plot(*IM, "s", ms=12, mfc="none", mec="#c3c2b7", mew=2.5)
    ax.text(IM[0] + 12, IM[1] - 8, "I-M ? (test week only)", color="white", fontsize=10, path_effects=halo)
    for (x, y, s) in ((610, 640, "Masjid Abu Bakr"), (872, 842, "Ghamama"), (1320, 960, "Parking 2"),
                      (620, 1000, "Taiba hotel"), (1330, 520, "Haram umbrellas"), (1000, 900, "library"),
                      (955, 760, "pole (img 03)")):
        ax.text(x, y, s, color="#fde68a", fontsize=9, ha="center", path_effects=halo)
    # scale bar 20 m
    ax.plot([400, 400 + 20 * PXM], [1160, 1160], color="white", lw=4)
    ax.text(400, 1150, "20 m", color="white", fontsize=10, path_effects=halo)
    ax.annotate("N", xy=(1445, 455), xytext=(1445, 520), color="white", fontsize=14, ha="center",
                arrowprops=dict(arrowstyle="-|>", color="white", lw=2), path_effects=halo)
    hs = [Line2D([], [], marker="o", ls="", ms=11, mfc=v, mec="white", label=k) for k, v in ROLE_COL.items()]
    hs += [Line2D([], [], color="white", ls=v, lw=2, label=f"view cone: {k} confidence") for k, v in CONF_LS.items()]
    hs += [Line2D([], [], marker="o", ls="", ms=11, mfc="none", mec="white", mew=2, label="second hypothesis (X')")]
    lg = ax.legend(handles=hs, loc="lower right", fontsize=9, facecolor="#1a1a19", edgecolor="#52514e", labelcolor="white")
    lg.get_frame().set_alpha(0.85)
    ax.set_title("Round 39: approximate camera spots and views on image 02 (north up). After the salam A/E/F move first; "
                 "H +3.6, D +4.2, B/G +5.4 min later", fontsize=11)
    fig.tight_layout()
    out = os.path.join(ev.ROOT, "reports", "figures", "round39_camera_map.png")
    assert os.path.abspath(out).startswith(ev.ROOT)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
