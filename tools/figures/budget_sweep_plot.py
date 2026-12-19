"""
budget_sweep_plot.py
Visualizes the max_projection_iters correctness-threshold finding: stiff-window
convergence rate and median solve time vs. max_projection_iters, from the open-loop
projection_budget sweep in results/solver_budget_experiment.json. Shows the
abort cliff below 5000 and the saturation at/above it.

Usage:
    .venv/Scripts/python.exe tools/figures/budget_sweep_plot.py
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    data = json.load(open(PROJECT_ROOT / "results" / "solver_budget_experiment.json"))
    sweep = data["sweeps"]["projection_budget"]
    sweep = sorted(sweep, key=lambda r: r["max_projection_iters"])

    budgets = [r["max_projection_iters"] for r in sweep]
    conv_pct = [r["converged_pct"] for r in sweep]
    median_ms = [r["median_ms"] for r in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.0))

    ax1.semilogx(budgets, conv_pct, "o-", color="#2c7a3d")
    ax1.axvline(2000, color="#c0392b", linestyle="--", linewidth=1,
                label="Revision-4 value (2000)")
    ax1.axvline(5000, color="#5ba3cf", linestyle="--", linewidth=1,
                label="Recommended (5000)")
    ax1.set_xlabel("max_projection_iters")
    ax1.set_ylabel("Stiff-window convergence (%)")
    ax1.set_title("(a) Convergence vs.\nprojection budget")
    ax1.legend(fontsize=7, loc="lower right")
    ax1.set_ylim(0, 30)

    ax2.semilogx(budgets, median_ms, "o-", color="#8e44ad")
    ax2.axvline(2000, color="#c0392b", linestyle="--", linewidth=1)
    ax2.axvline(5000, color="#5ba3cf", linestyle="--", linewidth=1)
    ax2.set_xlabel("max_projection_iters")
    ax2.set_ylabel("Median stiff-window solve time (ms)")
    ax2.set_title("(b) Solve time vs.\nprojection budget")

    plt.tight_layout()
    out = PROJECT_ROOT / "paper" / "figures" / "budget_sweep_plot.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")
    print("budgets:", budgets)
    print("conv_pct:", conv_pct)
    print("median_ms:", median_ms)


if __name__ == "__main__":
    main()
