#!/usr/bin/env python3
"""Compare best- and worst-anchor fidelity cross-sections at the selected tuple."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / "output/ec_tuple_selection_slides/selected_tuple_best_worst_fidelity"
SELECTED = (158, 240, 158, 226)


def load_cross_section_module():
    path = HERE / "plot_slide_selected_tuple_cross_sections.py"
    spec = importlib.util.spec_from_file_location("cross_sections", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def calibrated_record(ec1, ec2, status, raw, post, result_json):
    if status != "calibrated" or raw is None or post is None or result_json is None:
        return None
    result = json.loads(result_json)
    final = result.get("final") or {}
    return {
        "coordinate": (round(ec1), round(ec2)),
        "raw_percent": 100.0 * float(final.get("raw_fidelity", raw)),
        "post_percent": 100.0 * float(final.get("postselected_fidelity", post)),
    }


def fixed_a(directory):
    database = directory / "gate_output/compact_anchor_results.sqlite"
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        rows = connection.execute(
            "SELECT ec_b1_mhz,ec_b2_mhz,status,raw_fidelity,postselected_fidelity,result_json "
            "FROM gate_results"
        ).fetchall()
    return [record for row in rows if (record := calibrated_record(*row)) is not None]


def fixed_b(directories, coordinate):
    records = []
    for ec_a, directory in directories.items():
        database = directory / "gate_output/compact_anchor_results.sqlite"
        if not database.exists():
            continue
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
            row = connection.execute(
                "SELECT ?,?,status,raw_fidelity,postselected_fidelity,result_json "
                "FROM gate_results WHERE round(ec_b1_mhz)=? AND round(ec_b2_mhz)=?",
                (*ec_a, *coordinate),
            ).fetchone()
        if row is not None and (record := calibrated_record(*row)) is not None:
            records.append(record)
    return records


def mark_selected(axis, coordinate):
    axis.add_patch(Circle(coordinate, 5.0, fill=False, edgecolor="#D62728", lw=1.4, ls="--"))
    axis.scatter(*coordinate, marker="*", s=175, facecolor="#FFF176", edgecolor="#D62728", lw=1.4, zorder=7)


def main():
    helper = load_cross_section_module()
    best_directories = helper.campaign_directories()

    worst_status = HERE / "worst_case_fractional_anchor_corrected_cavities_2026-11-13/campaign_status.json"
    payload = json.loads(worst_status.read_text())
    worst_directories = {
        tuple(map(round, row["ec_a_mhz"])): Path(row["directory"])
        for row in payload["jobs"]
        if row["state"] == "complete"
    }

    a, b = SELECTED[:2], SELECTED[2:]
    cases = {
        "Best-anchor": {
            "fixed_a": fixed_a(best_directories[a]),
            "fixed_b": fixed_b(best_directories, b),
        },
        "Worst-anchor": {
            "fixed_a": fixed_a(worst_directories[a]),
            "fixed_b": fixed_b(worst_directories, b),
        },
    }
    grids = {
        "fixed_a": helper.readout_grid(helper.READOUT_B),
        "fixed_b": helper.readout_grid(helper.READOUT_A),
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    figures = {}
    specifications = (
        ("raw_percent", "Raw CZ fidelity", "viridis", 95.0, 100.0, "raw"),
        ("post_percent", "Post-selected CZ fidelity", "magma", 99.9, 100.0, "postselected"),
    )
    for field, label, cmap, low, high, suffix in specifications:
        fig, axes = plt.subplots(2, 2, figsize=(11.8, 10.4), layout="constrained")
        image = None
        for column, (case_label, data) in enumerate(cases.items()):
            for row, section in enumerate(("fixed_a", "fixed_b")):
                axis = axes[row, column]
                records = data[section]
                coordinates = [record["coordinate"] for record in records]
                image = axis.scatter(
                    [coordinate[0] for coordinate in coordinates],
                    [coordinate[1] for coordinate in coordinates],
                    c=[record[field] for record in records],
                    cmap=cmap,
                    vmin=low,
                    vmax=high,
                    marker="s",
                    s=24,
                    linewidths=0,
                    edgecolors="none",
                    antialiased=False,
                    rasterized=True,
                )
                helper.draw_boundary(axis, grids[section])
                selected = b if section == "fixed_a" else a
                mark_selected(axis, selected)
                rail = "B" if section == "fixed_a" else "A"
                fixed = a if section == "fixed_a" else b
                axis.set_title(f"{case_label}: fixed rail {'A' if rail == 'B' else 'B'} = {fixed} MHz")
                axis.set_xlabel(rf"$E_{{C,{rail}1}}/h$ (MHz)")
                axis.set_ylabel(rf"$E_{{C,{rail}2}}/h$ (MHz)")
                axis.set_aspect("equal")
                axis.grid(False)

        bar = fig.colorbar(image, ax=axes, shrink=0.86, extend="min")
        bar.set_label(label + " (%)")
        fig.suptitle(
            label + " cross-sections through "
            + r"$E_C/h=(158,240,158,226)$ MHz",
            fontsize=16,
        )
        fig.legend(
            handles=[
                Line2D([], [], color="black", lw=1.1, label="independent readout boundary"),
                Line2D([], [], marker="*", markerfacecolor="#FFF176", markeredgecolor="#D62728",
                       linestyle="none", markersize=11, label="selected coordinate"),
                Line2D([], [], color="#D62728", ls="--", label="5 MHz rail-plane circle"),
            ],
            loc="outside lower center",
            ncol=3,
            frameon=False,
        )
        stem = f"selected_tuple_best_vs_worst_{suffix}_fidelity_cross_sections"
        png, pdf = OUTPUT / f"{stem}.png", OUTPUT / f"{stem}.pdf"
        fig.savefig(png, dpi=240, facecolor="white")
        fig.savefig(pdf, facecolor="white")
        plt.close(fig)
        figures[suffix] = {"png": str(png.resolve()), "pdf": str(pdf.resolve())}

    def center(records, coordinate):
        return next((record for record in records if record["coordinate"] == coordinate), None)

    summary = {
        "schema": "selected-tuple-best-worst-fidelity-cross-sections-v1",
        "selected_ec_tuple_mhz": list(SELECTED),
        "color_scales_percent": {"raw": [95.0, 100.0], "postselected": [99.9, 100.0]},
        "centers": {
            case: {
                "fixed_a": center(data["fixed_a"], b),
                "fixed_b": center(data["fixed_b"], a),
            }
            for case, data in cases.items()
        },
        "calibrated_point_counts": {
            case: {section: len(records) for section, records in data.items()}
            for case, data in cases.items()
        },
        "figures": figures,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
