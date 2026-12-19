"""
certdiag_plot.py
Converts Table "Stiff-window non-convergence, classified by which certificate
half fails" (results/stiff_convergence_diagnosis.json) into a stacked-bar
figure, LTI vs LTV: formally converged / KKT-passes-but-plateau-blocks /
KKT-itself-fails, as a fraction of the 31 stiff-window steps.

Usage:
    .venv/Scripts/python.exe tools/figures/certdiag_plot.py
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    diag = json.load(open(PROJECT_ROOT / "results" / "stiff_convergence_diagnosis.json"))
    lti = diag["f45e2273_clean_lti_20260915_011818"]
    ltv = diag["f45e2273_clean_ltv_20260915_011806"]

    labels = ["LTI", "LTV"]
    converged = [lti["n_converged"], ltv["n_converged"]]
    kkt_pass = [lti["kkt_half_passes_blocked_by_plateau"]["n"],
                ltv["kkt_half_passes_blocked_by_plateau"]["n"]]
    kkt_fail = [lti["kkt_half_fails_genuinely_unresolved"]["n"],
                ltv["kkt_half_fails_genuinely_unresolved"]["n"]]
    total = lti["n_stiff_steps"]

    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    x = [0, 1]
    width = 0.5
    b1 = ax.bar(x, converged, width, label="Formally converged", color="#2c7a3d")
    b2 = ax.bar(x, kkt_pass, width, bottom=converged, label="KKT passes, plateau blocks", color="#5ba3cf")
    bottom2 = [c + k for c, k in zip(converged, kkt_pass)]
    b3 = ax.bar(x, kkt_fail, width, bottom=bottom2, label="KKT itself fails", color="#c0392b")

    for i, (c, kp, kf) in enumerate(zip(converged, kkt_pass, kkt_fail)):
        eff = c + kp
        ax.text(i, eff + 0.4, f"{eff}/{total}\n({100*eff/total:.1f}%)\neffectively correct",
                ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Stiff-window steps (of 31)")
    ax.set_title("Stiff-window non-convergence,\nclassified by which certificate half fails")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.set_ylim(0, total + 6)

    plt.tight_layout()
    out = PROJECT_ROOT / "paper" / "figures" / "certdiag_plot.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
