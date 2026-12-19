"""
system_diagram.py
System/architecture overview figure, three panels left-to-right, following
the layout of Ameer's own Fig. 1 (SNN-SVM/Neurocomputing paper): a
block-flow panel ending in a boxed problem statement, a solver-phases panel
with an iterate loop, and a physical/hardware-mapping panel. Built fresh for
this project's own system (plant -> linearize -> QP -> two solver paths ->
applied control -> plant), not copied from his figure's content.

Usage:
    .venv/Scripts/python.exe tools/figures/system_diagram.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PANEL_BG = {"plant": "#f2f2f2", "solver": "#eef5fb", "hw": "#f5eef9"}
BOX_EDGE = "#333333"


def box(ax, xy, w, h, text, fc="white", ec=BOX_EDGE, fontsize=8, style="round,pad=0.02"):
    x, y = xy
    b = FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=fc, edgecolor=ec,
                        linewidth=1.1, zorder=2)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, zorder=3)
    return (x, y, w, h)


def arrow(ax, p0, p1, color=BOX_EDGE, style="-|>", lw=1.2, connectionstyle=None):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, color=color, linewidth=lw,
                         mutation_scale=12, zorder=1, connectionstyle=connectionstyle)
    ax.add_patch(a)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 5.2))
    for ax, title, bg in zip(
        axes,
        ["Plant → QP assembly", "Two solver paths\n(one shared QP)", "Applied control → physical system"],
        [PANEL_BG["plant"], PANEL_BG["solver"], PANEL_BG["hw"]],
    ):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_facecolor(bg)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#999999")
        ax.set_title(title, fontsize=10)

    # ---- Panel 1: plant -> linearize -> build_canonical_qp -> QP box ----
    ax = axes[0]
    box(ax, (0.7, 8.0), 8.6, 1.5,
        "Autoclave + laminate (ground truth)\n"
        "3 composite nodes, 4 tooling nodes,\n"
        "Arrhenius cure kinetics -- never linearized",
        fc="white", fontsize=7.5)
    arrow(ax, (5.0, 8.0), (5.0, 6.9))
    box(ax, (1.3, 5.6), 7.4, 1.1,
        "linearize($\\bar T,\\bar\\alpha$) $\\to$ $(A_p, B_p)$\n(single source of truth, both controllers)",
        fc="white", fontsize=7.5)
    arrow(ax, (5.0, 5.6), (5.0, 4.5))
    box(ax, (1.0, 3.2), 8.0, 1.1,
        "build_canonical_qp($A_p,B_p,x_0,u_{\\mathrm{prev}}$)",
        fc="white", fontsize=7.5)
    arrow(ax, (5.0, 3.2), (5.0, 2.2))
    box(ax, (0.6, 0.4), 8.8, 1.7,
        "$\\min_z \\frac{1}{2} z^\\top H z + f^\\top z$\n"
        "s.t. $A_{\\mathrm{ineq}} z \\leq b_{\\mathrm{ineq}}$\n"
        "(bit-identical $H,f,A_{\\mathrm{ineq}},b_{\\mathrm{ineq}}$ for both controllers)",
        fc="#ffffff", ec="#1a5276", fontsize=7.5)

    # ---- Panel 2: two solver paths, SNN side has an iterate loop ----
    ax = axes[1]
    box(ax, (1.0, 8.2), 8.0, 1.0, "Shared QP\n(from panel 1)", fc="white", fontsize=7.5)
    arrow(ax, (3.2, 8.2), (2.2, 7.3))
    arrow(ax, (6.8, 8.2), (7.8, 7.3))

    box(ax, (0.6, 5.9), 3.2, 1.2, "CVXPY / OSQP\n(direct dense solve)", fc="white", fontsize=7.2)
    arrow(ax, (2.2, 5.9), (2.2, 4.9))
    box(ax, (0.6, 3.9), 3.2, 0.9, "$u_0^{\\mathrm{cvx}}$", fc="white", fontsize=8)

    box(ax, (6.2, 5.9), 3.2, 1.2, "SNN-QP:\nJacobi precondition", fc="white", fontsize=7.2)
    arrow(ax, (7.8, 5.9), (7.8, 4.9))
    box(ax, (6.2, 3.7), 3.2, 1.1, "gradient step +\nprojection", fc="white", fontsize=7.2)
    # iterate loop-back arrow
    arrow(ax, (9.4, 4.25), (9.6, 5.3), connectionstyle="arc3,rad=0.9")
    ax.text(9.85, 4.8, "iterate", fontsize=6.5, rotation=90, ha="center", va="center")
    arrow(ax, (7.8, 3.7), (7.8, 2.9))
    box(ax, (6.2, 1.9), 3.2, 0.9, "$u_0^{\\mathrm{snn}}$ (mapped back,\nnever the scaled surrogate)", fc="white", fontsize=6.8)

    box(ax, (2.8, 0.4), 4.4, 1.1,
        "Only the applied move\n($u_0$ from either path) reaches the plant",
        fc="#fdf2e3", ec="#935116", fontsize=7)
    arrow(ax, (2.2, 3.9), (4.0, 1.5), connectionstyle="arc3,rad=-0.2")
    arrow(ax, (7.8, 1.9), (6.0, 1.5), connectionstyle="arc3,rad=0.2")

    # ---- Panel 3: applied control -> physical plant cross-section ----
    ax = axes[2]
    box(ax, (3.2, 8.3), 3.6, 1.0, "$u_0$ (one of $u_0^{\\mathrm{cvx}}, u_0^{\\mathrm{snn}}$)",
        fc="white", fontsize=7.5)
    arrow(ax, (5.0, 8.3), (5.0, 7.3))

    # cross-section: actuator -> 4 tooling nodes -> 3 composite nodes, heat diffusing inward
    box(ax, (4.0, 6.3), 2.0, 0.8, "$T_a$ (actuator)", fc="#fdebd0", fontsize=6.8)
    arrow(ax, (5.0, 6.3), (5.0, 5.6))
    labels_t = ["$T_{t,1}$", "$T_{t,2}$", "$T_{t,3}$", "$T_{t,4}$"]
    for i, lab in enumerate(labels_t):
        x0 = 0.7 + i * 2.15
        box(ax, (x0, 4.6), 1.9, 0.8, lab, fc="#ebf5fb", fontsize=7)
        if i > 0:
            arrow(ax, (x0, 5.0), (x0 - 0.25, 5.0))
    arrow(ax, (5.0, 4.6), (5.0, 3.6))
    labels_c = ["$T_{c,1}$ (surface)", "$T_{c,2}$", "$T_{c,3}$ (centre)"]
    for i, lab in enumerate(labels_c):
        x0 = 1.2 + i * 2.9
        box(ax, (x0, 2.6), 2.6, 0.8, lab, fc="#eafaf1", fontsize=6.8)
        if i > 0:
            arrow(ax, (x0, 3.0), (x0 - 0.3, 3.0))

    box(ax, (1.5, 0.5), 7.0, 1.4,
        "constraint checked: $|T_{c,1}-T_{c,3}| \\leq G_{\\max}$\n"
        "(relative degree 5: $T_a$ cannot influence $T_{c,1}$\nfor 6 steps or $T_{c,3}$ for 4)",
        fc="#fdedec", ec="#922b21", fontsize=7)
    arrow(ax, (3.0, 2.6), (3.0, 1.9))

    plt.tight_layout()
    out = PROJECT_ROOT / "paper" / "figures" / "system_diagram.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
