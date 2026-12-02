# Paper V1: what is missing before 2026-12-04 23:59

In `main.tex`, red `[TBD: …]` marks a measurement still to fill, red `[REF: …]` marks a reference to find or verify, and grey boxes mark figures still to make.

## Measurements (person A, GPU)

| Item | Where in the paper |
|---|---|
| Resolve or explain the WSL2 clock disagreement (A0) | Section 3.8, Table 2, Limitations |
| F2G-Pose GPU energy per object (energy.py) | Table 1, Table 2, Table 4 (ablation), abstract |
| AUC50 and other accuracy metrics on ROPE, 872 objects, for the original and final configurations | Table 5 (accuracy), Table 4, abstract |
| CPU pre-processing time on the RTX 5060 | Section 3.1 |
| GPU outlier filter gain on the RTX 5060 | Section 3.3, Table 4 |
| Per-frame batching: implementation and measurement | Section 3.5, Table 4, Table 7 |
| Scalability: batch 1, 2, 4, 8, 16 (objects/s, latency per frame, J/object) | Section 4.3, Fig. 3, abstract, introduction |
| Cumulative ablation in one interleaved series, 6 runs, power traces saved | Table 4 |
| Optional: CPU/GPU pipeline for F2G-Pose (otherwise drop Section 3.6) | Section 3.6 |
| Optional: explain YOLO Ultralytics 0.85 ms vs trtexec 1.57 ms, or drop the NMS share | Appendix B |
| Optional: rerun the threaded detector pipeline on the RTX 5060, or drop it | Appendix B |

## Figures (person B)

- Fig. 1: done (`figures/fig1_overview.pdf`).
- Fig. 2: done (`figures/fig2_stages.pdf`); add GPU pre-processing and batching once measured.
- Fig. 3: after A2, run `python3 figures/plot_scalability.py scalability.csv` (columns in the script header).
- Fig. 5: done (`figures/fig5_yolo_energy.pdf`).
- Fig. 6: done (`figures/fig6_budget.pdf`); add the batched configuration once measured.
- Fig. 4 is done (`figures/speed_accuracy_v1.pdf`).

## References (person B)

- Two citable sources for the drone budgets (10 m/s → 1 m per 100 ms; 5–15 W).
- 3–5 verified works on drone or UAV detection deployment.
- 1–2 MoE inference systems.
- F2G-Pose: full reference, and verify 28 FPS on RTX 4090 and AUC50 28.19 in the paper.
- Verify every entry in `references.bib` (all are marked TO VERIFY or TO COMPLETE).

## Submission

- Replace the `\documentclass` line with the official PPoPP 2026 template if it differs; keep anonymous mode with line numbers.
- Check the 10-page limit for the main content once the figures are in.
- Anonymity pass: no names, repository links or identifying paths.
- OpenReview fields: title, keywords, TL;DR, abstract, PDF.
- Final read-through: numbers match the tables, every figure is referenced, units are consistent.
