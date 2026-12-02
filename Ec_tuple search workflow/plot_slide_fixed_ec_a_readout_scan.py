#!/usr/bin/env python3
"""Show the fixed-EC rail-A operating-frequency readout scan for slides."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
SCAN = HERE / "g5_corrected_cavity_A158_240_2026-11-17/readout_frequency_scan"
OUTPUT = HERE.parent / "output/ec_tuple_selection_slides/fixed_ec_a_readout_scan"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((SCAN / "summary.json").read_text())
    component = max(summary["intervals"], key=lambda item: item["sample_count"])
    lower = float(component["sampled_lower_ghz"])
    upper = float(component["sampled_upper_ghz"])

    # Keep enough failed samples on each side to show how the connected interval
    # emerges, without displaying the irrelevant full 4--8 GHz search domain.
    display_lower = lower - 0.15
    display_upper = upper + 0.15
    records = []
    for path in sorted(SCAN.glob("frequency_*.json")):
        record = json.loads(path.read_text())
        frequency = float(record["target_frequency_ghz"])
        if display_lower - 1e-9 <= frequency <= display_upper + 1e-9:
            records.append(record)

    passed = [record for record in records if record["status"] == "validated_pass"]
    failed = [record for record in records if record["status"] != "validated_pass"]
    pass_x = np.asarray([record["target_frequency_ghz"] for record in passed])
    pass_y = 1000.0 * np.asarray([record["point"]["splitting_ghz"] for record in passed])
    fail_x = np.asarray([record["target_frequency_ghz"] for record in failed])
    fail_y = np.full_like(fail_x, 139.78)

    fig, axis = plt.subplots(figsize=(10.4, 6.2), layout="constrained")
    axis.axvspan(lower, upper, color="#DDEFEA", alpha=0.9, zorder=0)
    axis.scatter(
        fail_x,
        fail_y,
        marker="x",
        s=68,
        linewidth=1.8,
        color="#C44E52",
        label="No validated readout configuration",
        zorder=2,
    )
    axis.scatter(
        pass_x,
        pass_y,
        s=72,
        color="#2A9D8F",
        edgecolor="white",
        linewidth=1.0,
        label="Readout-feasible configuration found",
        zorder=3,
    )

    arrow_y = 139.90
    axis.annotate(
        "",
        xy=(upper, arrow_y),
        xytext=(lower, arrow_y),
        arrowprops=dict(arrowstyle="<->", color="#177E89", linewidth=2.3),
    )
    axis.text(
        (lower + upper) / 2,
        arrow_y + 0.025,
        f"Largest connected readout-feasible range\n{lower:.3f}–{upper:.3f} GHz",
        ha="center",
        va="bottom",
        fontsize=11,
        color="#11636C",
    )
    axis.text(
        display_lower + 0.005,
        139.745,
        "Failed samples are placed on a separate row because no valid "
        r"$f_{L,A}$ exists.",
        ha="left",
        va="top",
        fontsize=9.5,
        color="#6B3335",
    )

    axis.set(
        xlim=(display_lower - 0.015, display_upper + 0.015),
        ylim=(139.70, 140.34),
        xlabel=r"Rail-A operating frequency $f_A$ (GHz)",
        ylabel=r"Rail-A logical frequency $f_{L,A}$ (MHz)",
        title=(
            "Readout-feasibility scan at fixed rail-A charging energies\n"
            r"$E_{C,A}/h=(158,240)$ MHz"
        ),
    )
    axis.legend(loc="upper left", frameon=False, fontsize=10.5)
    axis.tick_params(labelsize=11)
    axis.title.set_fontsize(17)
    axis.title.set_fontweight("semibold")
    for spine in axis.spines.values():
        spine.set_color("#26343D")
        spine.set_linewidth(1.0)

    stem = "fixed_ec_a_readout_frequency_scan"
    png = OUTPUT / f"{stem}.png"
    pdf = OUTPUT / f"{stem}.pdf"
    fig.savefig(png, dpi=240, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)

    output_record = {
        "schema": "slide-fixed-ec-a-readout-frequency-scan-v1",
        "source_scan": str(SCAN.resolve()),
        "ec_a_mhz": summary["settings"]["ec_mhz"],
        "rail_a_bare_resonator_ghz": summary["settings"]["bare_resonator_ghz"],
        "display_frequency_range_ghz": [display_lower, display_upper],
        "connected_readout_feasible_range_ghz": [lower, upper],
        "displayed_passed_samples": len(passed),
        "displayed_failed_samples": len(failed),
        "figure_png": str(png.resolve()),
        "figure_pdf": str(pdf.resolve()),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(output_record, indent=2) + "\n")
    print(json.dumps(output_record, indent=2))


if __name__ == "__main__":
    main()
