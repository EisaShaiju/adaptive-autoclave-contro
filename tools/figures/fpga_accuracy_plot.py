"""
fpga_accuracy_plot.py
Per-step hardware-vs-software u0 agreement across all 320 exported steps,
colored by whether the software SNN solver itself certifies convergence at
8000 iterations. Visualizes the paper's actual claim: the hardware
reproduces the software solution on the steps the software solver
converges, and the steps it cannot represent are the SAME steps the
software solver also fails to certify -- not a new, hardware-specific
failure mode.

Usage:
    .venv/Scripts/python.exe tools/figures/fpga_accuracy_plot.py
"""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FPGA_DIR = PROJECT_ROOT / "results" / "fpga_replay_2026-11-07"


def main():
    rows = list(csv.DictReader(open(FPGA_DIR / "step_status_matrix.csv")))

    solved_conv, solved_nonconv, unrep = [], [], []
    for i, r in enumerate(rows):
        entry = (i, abs(float(r["hardware_u0"]) - float(r["u0_snn"])) if r["ran_on_board"] == "True" else None)
        if r["representable"] == "False" or r["ran_on_board"] == "False":
            unrep.append(i)
        elif r["software_converged_at_8000"] == "True":
            solved_conv.append(entry)
        else:
            solved_nonconv.append(entry)

    fig, ax = plt.subplots(figsize=(9.0, 4.0))

    if solved_conv:
        xs, ys = zip(*solved_conv)
        ax.semilogy(xs, [max(y, 1e-6) for y in ys], ".", color="#2c7a3d", markersize=4,
                    label=f"Software converged (n={len(solved_conv)})")
    if solved_nonconv:
        xs, ys = zip(*solved_nonconv)
        ax.semilogy(xs, [max(y, 1e-6) for y in ys], ".", color="#e67e22", markersize=4,
                    label=f"Software non-converged, still represented (n={len(solved_nonconv)})")
    for i in unrep:
        ax.axvline(i, color="#c0392b", alpha=0.3, linewidth=1.5)
    if unrep:
        ax.axvline(unrep[0], color="#c0392b", alpha=0.3, linewidth=1.5,
                   label=f"Not representable on hardware (n={len(unrep)})")

    ax.set_xlabel("Exported step index (320 total, both scenarios concatenated)")
    ax.set_ylabel("$|u_0^{\\mathrm{hw}} - u_0^{\\mathrm{snn}}|$ (\N{DEGREE SIGN}C, log scale)")
    ax.set_title("Hardware-vs-software applied-move agreement,\ncolored by software solver's own convergence status")
    ax.legend(fontsize=7, loc="upper left")

    plt.tight_layout()
    out = PROJECT_ROOT / "paper" / "figures" / "fpga_accuracy_plot.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")
    print(f"solved+converged: {len(solved_conv)}, solved+nonconverged: {len(solved_nonconv)}, "
          f"not representable: {len(unrep)}, total: {len(rows)}")


if __name__ == "__main__":
    main()
