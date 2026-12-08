"""Animated schematic of the four R(2) detection lines of the CU2 test (DET plates off, E = 0): all four
B, J'=3 (P'=-) hyperfine levels in one diagram, and which J=2 hyperfine groups each line couples to.

    python scripts/det_r2_line_strengths.py      # zero-field strengths -> results/det_r2_line_strengths.json
    python scripts/plot_det_r2_lines_gif.py

Writes docs/state_cleanup/figures/slides/DET_R2_four_lines_E0.gif (one frame per line, then all four) and
DET_R2_four_lines_E0_all.png (last frame). Arrow width and the % labels are the zero-field line strength of
each component relative to the strongest component of the same line; eta is the probe photon yield per
molecule with CU2 off (24 mW probe OBE, Table "detection lines and probe yields" of the report).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "state_cleanup" / "figures" / "slides"
DATA = json.loads((ROOT / "results" / "det_r2_line_strengths.json").read_text())

mpl.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 15})
INK, MUTED, GREY = "#222222", "#6b6b68", "#b9b9b4"
COL = {"A": "#2a78d6", "B": "#d64550", "C": "#2e9e5b", "D": "#8e5cc2"}
EXC = {"A": (r"7/2", 4), "B": (r"7/2", 3), "C": (r"5/2", 3), "D": (r"5/2", 2)}
GROUPS = ["2.5,3", "2.5,2", "1.5,2", "1.5,1"]                      # high to low energy
GLAB = {"2.5,3": (r"$|F_1\!=\!5/2,\,F\!=\!3\rangle$", "lens (triplet)"),
        "2.5,2": (r"$|F_1\!=\!5/2,\,F\!=\!2\rangle$", "lens (singlet)"),
        "1.5,2": (r"$|F_1\!=\!3/2,\,F\!=\!2\rangle$", "pumped in by CU2"),
        "1.5,1": (r"$|F_1\!=\!3/2,\,F\!=\!1\rangle$", "pumped in by CU2")}
# probe photons per molecule with CU2 off (24 mW), lines x groups, from the report's table
ETA = {"A": [1.98, 0.01, 0.0, 0.0], "B": [0.73, 1.88, 0.21, 0.0],
       "C": [1.17, 0.01, 2.50, 0.04], "D": [0.17, 0.96, 1.24, 2.17]}
MIN_REL = 1e-3                                                       # draw components above this

E_MHZ = DATA["excited_MHz"]
lo, hi = min(E_MHZ.values()), max(E_MHZ.values())
Y_E = {k: 5.2 + 2.0 * (v - lo) / (hi - lo) for k, v in E_MHZ.items()}   # excited: to scale
Y_G = dict(zip(GROUPS, (2.80, 2.55, 2.30, 2.05)))                   # ground: order only (0.36 MHz)
X_G = dict(zip(GROUPS, (2.2, 4.3, 6.4, 8.5)))                        # column of each ground group
BAR_HALF = 0.8


def frame(active):
    fig = plt.figure(figsize=(14.0, 8.4), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 8.4)
    ax.set_axis_off()
    lines = list(EXC) if active == "all" else [active]

    # excited levels: one long bar each, labelled on the right
    for k, (F1p, Fp) in EXC.items():
        on = k in lines
        c = COL[k] if on else GREY
        ax.plot([1.1, 9.6], [Y_E[k]] * 2, color=c, lw=3.2 if on else 2.0, solid_capstyle="butt", zorder=2)
        ax.text(9.85, Y_E[k], rf"$|J'\!=\!3^-,\,F_1'\!=\!{F1p},\,F'\!=\!{Fp}\rangle$", va="center", ha="left",
                fontsize=15, color=c if on else MUTED)
        ax.text(13.85, Y_E[k], f"{E_MHZ[k]:+.1f} MHz", va="center", ha="right", fontsize=13,
                color=c if on else MUTED)
        ax.text(0.95, Y_E[k], k, va="center", ha="right", fontsize=17, fontweight="bold",
                color=c if on else GREY)
    ax.text(0.25, 7.62, r"$B\,^3\Pi_1$", fontsize=17, color=INK, va="center")
    ax.text(13.85, 7.6, r"energy from $F_1'=7/2,\ F'=4$ (to scale)", fontsize=11.5, color=MUTED,
            ha="right", va="center")

    # ground groups: one short bar per group in its own column (energy order only)
    for g in GROUPS:
        x, y = X_G[g], Y_G[g]
        ax.plot([x - BAR_HALF, x + BAR_HALF], [y, y], color=INK, lw=3.0, solid_capstyle="butt", zorder=3)
        ket, tag = GLAB[g]
        ax.text(x, 1.45, ket, ha="center", va="center", fontsize=14.5, color=INK)
        ax.text(x, 1.13, tag, ha="center", va="center", fontsize=12, color=MUTED)
    ax.text(0.25, 2.55, "$X\\,^1\\Sigma^+$\n$J=2^+$", fontsize=17, color=INK, va="center", linespacing=1.5)
    ax.text(9.85, 2.4, "J = 2 hyperfine groups span 0.36 MHz\n(drawn in energy order, not to scale)",
            fontsize=11.5, color=MUTED, va="center", ha="left")

    # arrows: each active line to every ground group it couples to
    n = len(lines)
    for j, k in enumerate(lines):
        S = DATA["strength"][k]
        smax = max(S.values())
        for ig, g in enumerate(GROUPS):
            rel = S[g] / smax
            dx = 0.0 if n == 1 else (j - (n - 1) / 2) * 0.32
            x0 = X_G[g] + dx
            if rel >= MIN_REL:
                ax.annotate("", xy=(x0, Y_E[k] - 0.03), xytext=(x0, Y_G[g] + 0.03),
                            arrowprops=dict(arrowstyle="-|>", color=COL[k], lw=1.0 + 5.0 * rel ** 0.5,
                                            mutation_scale=14 + 8 * rel ** 0.5, shrinkA=0, shrinkB=0),
                            zorder=4)
                if n == 1:
                    txt = f"{100 * rel:.0f} %" if rel >= 0.1 else f"{100 * rel:.1f} %"
                    ax.text(x0 + 0.12, (Y_G[g] + min(Y_E.values())) / 2 + 0.25, txt, color=COL[k],
                            fontsize=15, ha="left", va="center", fontweight="bold" if rel > 0.5 else "normal")
            if n == 1:                                       # photon yield with CU2 off, under the bar
                ax.text(X_G[g], Y_G[g] - 0.20, rf"$\eta = {ETA[k][ig]:.2f}$", ha="center", va="center",
                        fontsize=13.5, color=COL[k] if ETA[k][ig] > 0 else MUTED)

    if active == "all":
        title = "All four R(2) detection lines (DET plates off, E = 0)"
        for j, k in enumerate(EXC):
            F1p, Fp = EXC[k]
            ax.plot([1.1 + 3.0 * j, 1.5 + 3.0 * j], [0.55, 0.55], color=COL[k], lw=4)
            ax.text(1.6 + 3.0 * j, 0.55, rf"{k}: R(2) $F_1'={F1p},\ F'={Fp}$", fontsize=13, va="center",
                    color=COL[k])
    else:
        F1p, Fp = EXC[active]
        title = rf"Line {active}: R(2) $F_1'={F1p},\ F'={Fp}$  (DET plates off, E = 0)"
        ax.text(0.25, 0.55, "% : zero-field line strength of each component, relative to the strongest "
                "component of this line (arrow width).   η : probe photons per molecule with CU2 off (24 mW "
                "probe OBE).", fontsize=11, color=MUTED, va="center")
    ax.text(0.25, 8.15, title, fontsize=19, color=INK, va="center", fontweight="bold")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    if active == "all":
        fig.savefig(OUT / "DET_R2_four_lines_E0_all.png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    frames = [frame(k) for k in ("A", "B", "C", "D", "all")]
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    OUT.mkdir(parents=True, exist_ok=True)
    pal[0].save(OUT / "DET_R2_four_lines_E0.gif", save_all=True, append_images=pal[1:],
                duration=[2600, 2600, 2600, 2600, 4200], loop=0, optimize=True)
    print("wrote", OUT / "DET_R2_four_lines_E0.gif")


if __name__ == "__main__":
    main()
