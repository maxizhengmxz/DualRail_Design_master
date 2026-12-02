#!/usr/bin/env python3
"""Plot saved five-anchor S1 scores with the worst-anchor choice highlighted."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "output/ec_tuple_selection_slides/worst_case_selected_tuple/worst_case_selected_configuration.json"
OUTPUT = ROOT / "output/ec_tuple_selection_slides/worst_case_anchor_s1"


def main():
    record = json.loads(RECORD.read_text())
    raw = record["raw_gate_result"]
    screening = raw["anchor_screening"]
    x = np.asarray([row["readout_operating_frequency_GHz"] for row in screening], dtype=float)
    score = np.asarray([row["S1"] for row in screening], dtype=float)
    minimum = float(score.min())
    relative_ppm = 1e6 * (score - minimum)
    selected_id = raw["selected_anchor"]["anchor_id"]
    selected_index = next(i for i, row in enumerate(screening) if row["anchor_id"] == selected_id)

    fig, axis = plt.subplots(figsize=(9.6, 6.2), layout="constrained")
    axis.axvspan(x.min() - .05, x.max() + .05, color="#F1E5F7", alpha=.85, zorder=0)
    axis.scatter(x, relative_ppm, s=150, color="#F28E2B", edgecolor="white", lw=1.8, zorder=3,
                 label="Five readout-valid anchors")
    axis.scatter([x[selected_index]], [relative_ppm[selected_index]], s=240, facecolors="none",
                 edgecolors="#7B2CBF", lw=2.8, zorder=4, label="Selected maximum-$S_1$ anchor")
    axis.axvline(x[selected_index], color="#7B2CBF", lw=1.7, ls="--")
    for frequency, delta, value in zip(x, relative_ppm, score):
        axis.annotate(rf"$S_1={value:.6f}$", (frequency, delta), xytext=(0, 13),
                      textcoords="offset points", ha="center", fontsize=10.5)
    axis.set(xlim=(x.min() - .06, x.max() + .06), ylim=(-7, relative_ppm.max() + 20),
             xlabel=r"$f_A$ (GHz)", ylabel=r"Aggregate $S_1$ above five-anchor minimum (ppm)",
             title="Worst-anchor diagnostic: five-anchor $S_1$ comparison\n"
                   r"$E_C/h=(158,240,158,226)$ MHz, $g/h=5$ MHz")
    axis.grid(False)
    axis.legend(frameon=False, loc="upper left")
    axis.title.set_fontsize(17)
    axis.title.set_fontweight("semibold")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = "worst_case_five_anchor_s1_ec_158_240_158_226"
    fig.savefig(OUTPUT / f"{stem}.png", dpi=240, facecolor="white")
    fig.savefig(OUTPUT / f"{stem}.pdf", facecolor="white")
    plt.close(fig)
    summary = {"schema":"worst-case-five-anchor-s1-slide-v1", "selected_anchor_id":selected_id,
               "screening":screening, "figure_png":str((OUTPUT/f"{stem}.png").resolve()),
               "figure_pdf":str((OUTPUT/f"{stem}.pdf").resolve())}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"selected_anchor_id":selected_id, "scores":score.tolist()}, indent=2))


if __name__ == "__main__":
    main()
