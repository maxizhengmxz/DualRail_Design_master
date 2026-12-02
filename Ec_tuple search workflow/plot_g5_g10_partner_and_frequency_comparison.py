#!/usr/bin/env python3
"""Compare CZ partner and rail-B idle/gate frequencies for g/h=5 and 10 MHz."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
G5 = HERE / "g5_corrected_cavity_A158_240_2026-11-17"
G10 = HERE / "g10_corrected_cavity_A158_240_2026-11-17"
B_RESULTS = HERE / "cavity_split_campaign_2026-11-09/readout/direct_ec/rail_b_step2_fr5p95/results.json"
OUT = HERE / "g5_vs_g10_A158_240_comparison_2026-11-17"
SELECTED_B = (158, 226)
SOURCES = ("00", "01", "10", "11")
SOURCE_COLORS = ("#E69F00", "#377EB8", "#2CA25F", "#984EA3")


def load_gate(root: Path):
    db = root / "gate_output/compact_anchor_results.sqlite"
    connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = {}
    for b1, b2, status, raw, post, text in connection.execute(
        "SELECT ec_b1_mhz,ec_b2_mhz,status,raw_fidelity,postselected_fidelity,result_json FROM gate_results"
    ):
        saved = json.loads(text)
        final = saved.get("final") or {}
        raw_value = float(final.get("raw_fidelity", raw or float("nan")))
        post_value = float(final.get("postselected_fidelity", post or float("nan")))
        rows[(round(b1), round(b2))] = {
            "pass": status == "calibrated" and raw_value > 0.95 and post_value > 0.999,
            "source": saved.get("logical_source") or final.get("logical_source"),
            "gate_frequency_ghz": final.get("fB_GHz"),
        }
    connection.close()
    rec_db = root / "fixed_hardware_reconciliation/fixed_hardware_results.sqlite"
    connection = sqlite3.connect(f"file:{rec_db}?mode=ro", uri=True)
    for b1, b2, passed, text in connection.execute(
        "SELECT ec_b1_mhz,ec_b2_mhz,reconciled_pass,details_json FROM reconciliation"
    ):
        key = (round(b1), round(b2))
        if key not in rows:
            continue
        details = json.loads(text)
        point = ((details.get("rail_b") or {}).get("point") or {})
        rows[key]["reconciled_pass"] = bool(passed)
        rows[key]["idle_frequency_ghz"] = point.get("operating_frequency_ghz")
    connection.close()
    return rows


def load_readout():
    rows = json.loads(B_RESULTS.read_text())
    idle = {}
    for row in rows:
        if row.get("status") != "validated_pass":
            continue
        point = row.get("point") or row.get("result") or {}
        value = point.get("operating_frequency_ghz", row.get("operating_frequency_ghz"))
        if value is not None:
            idle[(round(row["ec1_target_mhz"]), round(row["ec2_target_mhz"]))] = float(value)
    return idle


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g5, g10, idle = load_gate(G5), load_gate(G10), load_readout()
    if set(g5) != set(g10):
        raise RuntimeError("g=5 and g=10 gate grids do not match")
    common = sorted(
        k for k in g5
        if g5[k]["pass"] and g10[k]["pass"]
        and g5[k].get("reconciled_pass") is True
        and g10[k].get("reconciled_pass") is True
        and g5[k].get("idle_frequency_ghz") is not None
        and g10[k].get("idle_frequency_ghz") is not None
    )
    xs = sorted({x for x, _ in idle})
    ys = sorted({y for _, y in idle})
    extent = [min(xs)-1, max(xs)+1, min(ys)-1, max(ys)+1]
    valid = np.zeros((len(ys), len(xs)), dtype=bool)
    for x, y in idle:
        valid[ys.index(y), xs.index(x)] = True

    idle_values = np.array([r[k]["idle_frequency_ghz"] for r in (g5, g10) for k in common])
    gate_values = np.array([r[k]["gate_frequency_ghz"] for r in (g5, g10) for k in common])
    source_cmap = ListedColormap(SOURCE_COLORS)
    source_norm = BoundaryNorm(np.arange(-0.5, 4.5), source_cmap.N)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.7), sharex=True, sharey=True, layout="constrained")

    for row_index, (label, results) in enumerate(((r"$g/h=5$ MHz", g5), (r"$g/h=10$ MHz", g10))):
        source_grid = np.full((len(ys), len(xs)), np.nan)
        idle_grid = np.full_like(source_grid, np.nan)
        gate_grid = np.full_like(source_grid, np.nan)
        for x, y in common:
            source_grid[ys.index(y), xs.index(x)] = SOURCES.index(results[(x, y)]["source"])
            idle_grid[ys.index(y), xs.index(x)] = results[(x, y)]["idle_frequency_ghz"]
            gate_grid[ys.index(y), xs.index(x)] = results[(x, y)]["gate_frequency_ghz"]

        axes[row_index, 0].imshow(source_grid, origin="lower", interpolation="nearest", extent=extent,
                                  aspect="equal", cmap=source_cmap, norm=source_norm)
        idle_image = axes[row_index, 1].imshow(idle_grid, origin="lower", interpolation="nearest", extent=extent,
                                               aspect="equal", cmap="viridis", vmin=idle_values.min(), vmax=idle_values.max())
        gate_image = axes[row_index, 2].imshow(gate_grid, origin="lower", interpolation="nearest", extent=extent,
                                               aspect="equal", cmap="viridis", vmin=gate_values.min(), vmax=gate_values.max())
        for column in range(3):
            ax = axes[row_index, column]
            ax.contour(xs, ys, valid.astype(float), levels=[0.5], colors="black", linewidths=0.8)
            ax.scatter(*SELECTED_B, marker="*", s=150, facecolor="white", edgecolor="#d62728", linewidth=1.5, zorder=6)
            ax.set_title(label + "\n" + ("Selected CZ partner" if column == 0 else
                         "Rail-B idle operating frequency" if column == 1 else "Rail-B gate operating frequency"))
            ax.set_xlabel(r"$E_{C,B1}/h$ (MHz)")
            ax.set_ylabel(r"$E_{C,B2}/h$ (MHz)")
            ax.set_aspect("equal")
        fig.colorbar(idle_image, ax=axes[row_index, 1], shrink=0.78, label="GHz")
        fig.colorbar(gate_image, ax=axes[row_index, 2], shrink=0.78, label="GHz")

    handles = [Patch(color=SOURCE_COLORS[i], label=rf"$|{source}\rangle\leftrightarrow|\widetilde{{0020}}\rangle$")
               for i, source in enumerate(SOURCES)]
    handles += [Line2D([0], [0], marker="*", color="none", markerfacecolor="white",
                       markeredgecolor="#d62728", markersize=12, label=r"Selected $E_{C,B}=(158,226)$ MHz")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle(r"Coupling-strength comparison at fixed $E_{C,A}/h=(158,240)$ MHz"
                 "\nPoints passing gate and fixed-hardware reconciliation at both couplings", fontsize=14)
    png = OUT / "cz_partner_idle_gate_frequency_comparison.png"
    pdf = OUT / "cz_partner_idle_gate_frequency_comparison.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)

    center = {}
    for label, results in (("g5", g5), ("g10", g10)):
        center[label] = {
            "source": results[SELECTED_B]["source"],
            "idle_frequency_ghz": results[SELECTED_B]["idle_frequency_ghz"],
            "gate_frequency_ghz": results[SELECTED_B]["gate_frequency_ghz"],
            "tuning_distance_mhz": 1000.0 * (results[SELECTED_B]["idle_frequency_ghz"] - results[SELECTED_B]["gate_frequency_ghz"]),
        }
    summary = {
        "schema": "matched-g5-g10-partner-idle-gate-frequency-v1",
        "fixed_ec_a_mhz": [158, 240],
        "selected_ec_b_mhz": list(SELECTED_B),
        "common_gate_and_reconciliation_pass_count": len(common),
        "center": center,
        "figure_png": str(png.resolve()),
        "figure_pdf": str(pdf.resolve()),
    }
    (OUT / "cz_partner_idle_gate_frequency_comparison_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
