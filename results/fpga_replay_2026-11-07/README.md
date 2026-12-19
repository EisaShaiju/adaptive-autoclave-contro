# FPGA replay results — 2026-11-07

Hardware run of the exported MPC QPs (`results/fpga_export/2d28d204_*.npz`, from
source commit `2d28d20`) on the Kria KV260, using the existing SNN-QP kernel at
200 MHz with 8000 iterations per solve. No kernel or bitstream change: the QP is
n=15, m=55, which the installed image already supports.

Two scenarios, 160 closed-loop steps each; 320 steps exported, 306 solved.

## Files

| file | contents |
|---|---|
| `hardware_solutions.csv` | One row per solved step: the ten heater temperatures `Ta_0..Ta_9`, the five slacks, the applied first move `u0`, iterations, projection sweeps, achieved constraint violation and objective gap. 306 rows. |
| `hardware_latency.csv` | Per-step kernel time (median, min, max of 3 timed solves) joined to the same accuracy figures. 306 rows. |
| `step_status_matrix.csv` | All 320 exported steps with the software solver's status beside the hardware's, so the covered set is auditable. |
| `per_step_accuracy.json` | The same accuracy data in JSON, including the software solver's first move for comparison. |
| `verification_records.json` | Per-solve record of the hardware result against the bit-accurate reference implementation of the same kernel. |
| `energy.json` | INA260 idle-bracketed energy per solve: 5 batches of 5 solves, two configurations. |
| `examples/` | How we present this kind of data in our own papers: board photo with callouts, TikZ measurement path, latency panel and power waveform, plus the waveform for your run. See `examples/README.md`. |

## Notes

- Accuracy, on the steps the software solver converges: worst objective gap
  **3.1e-5** against the exact optimum, worst true constraint violation
  **1.4e-4**, about 70x inside the `feasibility_tol = 0.01` your paper declares.
- Latency at 8000 iterations: median **1495 ms**, range 827–6027 ms.
- Energy: **7.76–8.30 J per solve** at ~4.00 W active, total-energy
  coefficient of variation 0.04%.
- The 14 unsolved steps (nominal 80–87, disturbance 97–102) need slack values up
  to 6124 against the format's limit of 128. All of them are steps where the
  software solver also fails to converge at its own 8000-iteration budget.
