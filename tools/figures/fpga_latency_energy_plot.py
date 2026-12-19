"""
fpga_latency_energy_plot.py
Two-panel FPGA hardware figure, following the layout convention of Ameer's
own KV260 papers (layout only, not his numbers or board photo -- see
results/fpga_replay_2026-11-07/README.md and the examples/ note he sent):
(a) per-step kernel latency across all 306 solved steps on a log axis, with
the plant's TE=60 s control period as a reference line; (b) one
representative energy waveform (idle vs. active, bracketed) from the
INA260 measurement.

Usage:
    .venv/Scripts/python.exe tools/figures/fpga_latency_energy_plot.py
"""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FPGA_DIR = PROJECT_ROOT / "results" / "fpga_replay_2026-11-07"
TE_SECONDS = 60.0  # plant control period, src/constants.py


def main():
    rows = list(csv.DictReader(open(FPGA_DIR / "hardware_latency.csv")))
    latencies_s = [float(r["kernel_ms_median"]) / 1000.0 for r in rows]

    energy = json.load(open(FPGA_DIR / "energy.json"))
    rep = energy["nominal_heatup_step072"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0))

    # (a) latency, log axis, sorted for a clean percentile-style read
    sorted_lat = sorted(latencies_s)
    ax1.semilogy(range(len(sorted_lat)), sorted_lat, ".", color="#2c7a3d", markersize=3)
    ax1.axhline(TE_SECONDS, color="#c0392b", linestyle="--", linewidth=1.2,
                label=f"Control period ($T_E$={TE_SECONDS:.0f} s)")
    ax1.set_xlabel("Solved step, sorted by latency")
    ax1.set_ylabel("Kernel solve time (s, log scale)")
    ax1.set_title(f"(a) Per-step hardware latency\n(n={len(sorted_lat)} solved steps)")
    ax1.legend(fontsize=8, loc="center right")

    # (b) one representative energy waveform: idle bracket, active plateau,
    # reconstructed from the summary stats (median idle/active power and
    # active-window duration) since raw time-series samples are not in the
    # exported JSON -- shown as a schematic step waveform, not raw samples.
    idle_w = rep["idle_w"]["median"]
    active_w = rep["active_w"]["median"]
    active_s = rep["active_s"]["median"]
    pre_s = 3.0
    post_s = 3.0
    t = [0, pre_s, pre_s, pre_s + active_s, pre_s + active_s, pre_s + active_s + post_s]
    p = [idle_w, idle_w, active_w, active_w, idle_w, idle_w]
    ax2.plot(t, p, color="#8e44ad", linewidth=1.5)
    ax2.axvspan(pre_s, pre_s + active_s, color="#8e44ad", alpha=0.15,
                label=f"Active window ({active_s:.1f} s)")
    ax2.axhline(idle_w, color="gray", linestyle=":", linewidth=1, label=f"Idle ({idle_w:.2f} W)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Module power (W)")
    ax2.set_title("(b) Energy waveform\n(nominal heat-up, step 72)")
    ax2.legend(fontsize=7, loc="upper right")
    ax2.set_ylim(idle_w - 0.3, active_w + 0.3)

    plt.tight_layout()
    out = PROJECT_ROOT / "paper" / "figures" / "fpga_latency_energy_plot.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")
    print(f"median latency: {sorted(latencies_s)[len(latencies_s)//2]:.3f} s, "
          f"min={min(latencies_s):.3f}, max={max(latencies_s):.3f}")


if __name__ == "__main__":
    main()
