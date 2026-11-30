#!/usr/bin/env python3
"""Plot and summarize paired minimum-/maximum-S1 gate results without overlay."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(campaign: Path):
    output = campaign / "gate_output"
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise RuntimeError("Gate campaign is not complete")
    paths = sorted((output / "points").glob("*.json"))
    if len(paths) != manifest["total"]:
        raise RuntimeError("Checkpoint count mismatch")
    rows = []
    for path in paths:
        checkpoint = json.loads(path.read_text())
        result = checkpoint["result"]
        if not result.get("paired_anchor_extremes"):
            raise RuntimeError(f"Non-paired result in {path}")
        ec = checkpoint["payload"]["ec_GHz"]
        rows.append({
            "ec_b1_mhz": 1000.0 * ec[2],
            "ec_b2_mhz": 1000.0 * ec[3],
            "best": result["best_case"],
            "worst": result["worst_case"],
        })
    return rows


def branch_value(row, branch, key):
    result = row[branch]
    final = result.get("final") or {}
    if key == "anchor":
        return (result.get("selected_anchor") or {}).get("anchor_id")
    return final.get(key)


def passed(result):
    final = result.get("final") or {}
    return (
        result.get("status") == "calibrated"
        and final.get("raw_fidelity", 0) > 0.95
        and final.get("postselected_fidelity", 0) > 0.999
    )


def run(campaign: Path):
    rows = load(campaign)
    output = campaign / "gate_output"
    plots = output / "plots"
    plots.mkdir(exist_ok=True)
    anchors = json.loads((campaign / "rail_A_anchors.json").read_text())
    anchor_ids = [row["anchor_id"] for row in anchors]
    anchor_index = {name: index for index, name in enumerate(anchor_ids)}
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharex=True, sharey=True, layout="constrained")
    for row_index, (branch, label) in enumerate((("best", "Minimum-$S_1$ + fallback"), ("worst", "Maximum-$S_1$ diagnostic"))):
        panels = (
            ("raw_fidelity", "Raw CZ fidelity (%)", "viridis", 95.0, 100.0, 100.0),
            ("postselected_fidelity", "Post-selected CZ fidelity (%)", "magma", 99.9, 100.0, 100.0),
            ("anchor", "Selected rail-A anchor", "tab10", 0, max(1, len(anchor_ids)-1), 1.0),
        )
        for column, (key, title, cmap, low, high, scale) in enumerate(panels):
            axis = axes[row_index, column]
            values = []
            for row in rows:
                value = branch_value(row, branch, key)
                values.append(anchor_index.get(value, np.nan) if key == "anchor" else np.nan if value is None else scale * value)
            image = axis.scatter(
                [row["ec_b1_mhz"] for row in rows],
                [row["ec_b2_mhz"] for row in rows],
                c=values, cmap=cmap, vmin=low, vmax=high, marker="s", s=16,
                linewidths=0, edgecolors="none", antialiased=False, rasterized=True,
            )
            axis.set(title=f"{label}: {title}", xlabel=r"$E_{C,B1}/h$ (MHz)", ylabel=r"$E_{C,B2}/h$ (MHz)")
            axis.set_aspect("equal")
            axis.grid(False)
            fig.colorbar(image, ax=axis, fraction=.047, pad=.025)
    fig.suptitle("Readout-conditioned rail-B gate maps: best and worst aggregate-$S_1$ branches", fontsize=15)
    stem = "paired_best_worst_gate_maps"
    fig.savefig(plots / f"{stem}.png", dpi=220, facecolor="white")
    fig.savefig(plots / f"{stem}.pdf", facecolor="white")
    plt.close(fig)
    summary = {
        "schema": "paired-anchor-extremes-summary-v1",
        "tasks": len(rows),
        "gate_domain": "rail-B points independently validated for idle readout",
        "overlay_stage": "omitted_by_design",
        "hardware_reconciliation": "excluded",
        "best_gate_pass": sum(passed(row["best"]) for row in rows),
        "worst_gate_pass": sum(passed(row["worst"]) for row in rows),
        "both_gate_pass": sum(passed(row["best"]) and passed(row["worst"]) for row in rows),
        "best_selected_anchor_counts": dict(Counter(branch_value(row,"best","anchor") for row in rows)),
        "worst_selected_anchor_counts": dict(Counter(branch_value(row,"worst","anchor") for row in rows)),
        "figure_png": str((plots / f"{stem}.png").resolve()),
        "figure_pdf": str((plots / f"{stem}.pdf").resolve()),
    }
    (output / "paired_anchor_extremes_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.campaign.resolve()), indent=2))
