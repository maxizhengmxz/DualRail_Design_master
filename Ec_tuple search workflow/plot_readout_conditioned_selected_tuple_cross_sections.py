#!/usr/bin/env python3
"""Plot paired best/worst hard-valid cross-sections through the selected 4D tuple."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch


SELECTED = (240, 158, 172, 242)
RAW_MIN = 0.95
POST_MIN = 0.999
CLEARANCE_MIN_MHZ = 200.0
SOURCES = ("00", "01", "10", "11")
SOURCE_COLORS = ("#E69F00", "#377EB8", "#2CA25F", "#984EA3")
BRANCHES = (("best_case", "Minimum-$S_1$ + fallback"), ("worst_case", "Maximum-$S_1$ diagnostic"))


def readout(path: Path):
    rows = json.loads(path.read_text())
    xs = sorted({round(row["ec1_target_mhz"]) for row in rows})
    ys = sorted({round(row["ec2_target_mhz"]) for row in rows})
    valid = np.zeros((len(ys), len(xs)), dtype=bool)
    points = {}
    for row in rows:
        coordinate = (round(row["ec1_target_mhz"]), round(row["ec2_target_mhz"]))
        if row.get("status") == "validated_pass":
            valid[ys.index(coordinate[1]), xs.index(coordinate[0])] = True
            points[coordinate] = row["point"]
    return xs, ys, valid, points


def interactions(result):
    values = []
    for screen in result.get("screening") or []:
        for candidate in screen.get("logical_source_candidates", []):
            if candidate.get("status") == "valid" and candidate.get("fB_GHz") is not None:
                values.append(float(candidate["fB_GHz"]))
    return values


def decode(coordinate, paired, branch, idle_b):
    result = paired.get(branch) or {}
    final = result.get("final") or {}
    if result.get("status") != "calibrated":
        return None
    raw, post = final.get("raw_fidelity"), final.get("postselected_fidelity")
    if raw is None or post is None or not float(raw) > RAW_MIN or not float(post) > POST_MIN:
        return None
    if any(bool(result.get(key)) for key in (
        "frequency_boundary", "calibration_time_boundary", "calibration_detuning_boundary"
    )):
        return None
    idle = idle_b.get(coordinate)
    retained = interactions(result)
    gate_frequency = final.get("fB_GHz")
    source = result.get("logical_source") or final.get("logical_source")
    coupling = (final.get("couplings_GHz") or {}).get("A2_B1")
    if idle is None or not retained or gate_frequency is None or source not in SOURCES or coupling is None:
        return None
    clearance = 1000.0 * (
        min(float(idle["bare_f1_ghz"]), float(idle["bare_f2_ghz"])) - max(retained)
    )
    tuning = 1000.0 * (float(idle["operating_frequency_ghz"]) - float(gate_frequency))
    if not clearance > CLEARANCE_MIN_MHZ or tuning <= 0:
        return None
    return {
        "coordinate": coordinate,
        "source": source,
        "j_req_mhz": 1000.0 * float(coupling),
        "raw_percent": 100.0 * float(raw),
        "post_percent": 100.0 * float(post),
        "clearance_mhz": clearance,
        "tuning_mhz": tuning,
        "anchor_id": (result.get("selected_anchor") or {}).get("anchor_id"),
    }


def fixed_a(directory, branches, idle_b):
    records = {branch: [] for branch in branches}
    database = directory / "gate_output/compact_anchor_results.sqlite"
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        rows = connection.execute("SELECT ec_b1_mhz,ec_b2_mhz,result_json FROM gate_results")
        for ec1, ec2, text in rows:
            if text is None:
                continue
            paired = json.loads(text)
            coordinate = (round(ec1), round(ec2))
            for branch in branches:
                record = decode(coordinate, paired, branch, idle_b)
                if record is not None:
                    records[branch].append(record)
    return records


def fixed_b(directories, fixed_coordinate, branches, idle_b):
    records = {branch: [] for branch in branches}
    for ec_a, directory in directories.items():
        database = directory / "gate_output/compact_anchor_results.sqlite"
        if not database.exists():
            continue
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
            row = connection.execute(
                "SELECT result_json FROM gate_results WHERE round(ec_b1_mhz)=? AND round(ec_b2_mhz)=?",
                fixed_coordinate,
            ).fetchone()
        if row is None or row[0] is None:
            continue
        paired = json.loads(row[0])
        for branch in branches:
            record = decode(fixed_coordinate, paired, branch, idle_b)
            if record is not None:
                record["coordinate"] = ec_a
                records[branch].append(record)
    return records


def draw_background(axis, grid):
    xs, ys, valid, _ = grid
    axis.imshow(
        valid.astype(float), origin="lower", interpolation="nearest",
        extent=[min(xs)-1, max(xs)+1, min(ys)-1, max(ys)+1], aspect="equal",
        cmap=ListedColormap(["#F1F3F4", "#E3F1EC"]),
        norm=BoundaryNorm([-.5, .5, 1.5], 2), alpha=.8, zorder=0,
    )
    axis.contour(xs, ys, valid.astype(float), levels=[.5], colors="black", linewidths=1.0, zorder=2)


def mark_selected(axis, coordinate):
    axis.add_patch(Circle(coordinate, 5.0, fill=False, edgecolor="#D62728", lw=1.5, ls="--", zorder=7))
    axis.scatter(*coordinate, marker="*", s=190, facecolor="#FFF176", edgecolor="#D62728", lw=1.4, zorder=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--rail-a-results", type=Path, required=True)
    parser.add_argument("--rail-b-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    status = json.loads((campaign / "campaign_status.json").read_text())
    directories = {
        tuple(map(round, row["ec_a_mhz"])): Path(row["directory"])
        for row in status["jobs"] if row["state"] == "complete"
    }
    a, b = SELECTED[:2], SELECTED[2:]
    if a not in directories:
        raise RuntimeError(f"Selected rail-A coordinate {a} is not a complete repetition")
    grid_a = readout(args.rail_a_results.resolve())
    grid_b = readout(args.rail_b_results.resolve())
    branch_names = [branch for branch, _ in BRANCHES]
    data_fixed_a = fixed_a(directories[a], branch_names, grid_b[3])
    data_fixed_b = fixed_b(directories, b, branch_names, grid_b[3])
    all_rows = [
        row for branch in branch_names
        for row in data_fixed_a[branch] + data_fixed_b[branch]
    ]
    j_norm = Normalize(
        min(row["j_req_mhz"] for row in all_rows),
        max(row["j_req_mhz"] for row in all_rows),
    )
    source_cmap = ListedColormap(SOURCE_COLORS)
    source_norm = BoundaryNorm(np.arange(-.5, 4.5, 1), source_cmap.N)
    summary = {
        "schema": "selected-paired-extremes-hard-valid-cross-sections-v1",
        "selected_ec_tuple_mhz": list(SELECTED),
        "hard_valid_definition": {
            "raw_fidelity": ">0.95", "postselected_fidelity": ">0.999",
            "idle_clearance_mhz": ">200", "tuning": "downward",
            "calibration_boundaries": "excluded",
        },
        "branches": {},
    }
    for branch, label in BRANCHES:
        fig, axes = plt.subplots(2, 4, figsize=(19.0, 10.2), layout="constrained")
        for row_index, (records, grid, selected, rail, fixed) in enumerate((
            (data_fixed_a[branch], grid_b, b, "B", a),
            (data_fixed_b[branch], grid_a, a, "A", b),
        )):
            coordinates = [record["coordinate"] for record in records]
            panel_specs = (
                ("source", "Selected CZ partner"),
                ("j_req_mhz", r"$J_{\rm req}/h$"),
                ("raw_percent", "Raw CZ fidelity"),
                ("post_percent", "Post-selected CZ fidelity"),
            )
            for column, (field, title) in enumerate(panel_specs):
                axis = axes[row_index, column]
                draw_background(axis, grid)
                values = [record[field] for record in records]
                if field == "source":
                    colors = [SOURCES.index(value) for value in values]
                    axis.scatter([p[0] for p in coordinates], [p[1] for p in coordinates],
                                 c=colors, cmap=source_cmap, norm=source_norm,
                                 marker="s", s=20, linewidths=0, rasterized=True)
                else:
                    cmap, norm = (
                        ("cividis", j_norm) if field == "j_req_mhz" else
                        ("viridis", Normalize(95, 100)) if field == "raw_percent" else
                        ("magma", Normalize(99.9, 100))
                    )
                    image = axis.scatter([p[0] for p in coordinates], [p[1] for p in coordinates],
                                         c=values, cmap=cmap, norm=norm,
                                         marker="s", s=20, linewidths=0, rasterized=True)
                    unit = "MHz" if field == "j_req_mhz" else "%"
                    fig.colorbar(image, ax=axis, label=unit, fraction=.047, pad=.025, extend="min" if field != "j_req_mhz" else "neither")
                mark_selected(axis, selected)
                fixed_rail = "A" if rail == "B" else "B"
                axis.set_title(f"Fixed rail {fixed_rail}={fixed} MHz: {title}", fontsize=11)
                axis.set_xlabel(rf"$E_{{C,{rail}1}}/h$ (MHz)")
                axis.set_ylabel(rf"$E_{{C,{rail}2}}/h$ (MHz)")
                axis.set_aspect("equal")
                axis.grid(False)
        legend = [
            Patch(facecolor=SOURCE_COLORS[index], label=rf"$|{source}\rangle\leftrightarrow|\widetilde{{0020}}\rangle$")
            for index, source in enumerate(SOURCES)
        ] + [
            Line2D([], [], color="black", lw=1.0, label="independent readout boundary"),
            Line2D([], [], marker="*", markerfacecolor="#FFF176", markeredgecolor="#D62728",
                   linestyle="none", markersize=11, label="selected coordinate"),
            Line2D([], [], color="#D62728", ls="--", label="5 MHz rail-plane circle"),
        ]
        fig.legend(handles=legend, loc="outside lower center", ncol=4, frameon=False)
        fig.suptitle(
            f"{label} hard-valid cross-sections through "
            + r"$E_C/h=(240,158,172,242)$ MHz",
            fontsize=15,
        )
        stem = f"{branch}_selected_tuple_cz_jreq_fidelity_cross_sections"
        png, pdf = output / f"{stem}.png", output / f"{stem}.pdf"
        fig.savefig(png, dpi=220, facecolor="white")
        fig.savefig(pdf, facecolor="white")
        plt.close(fig)
        center_a = next((row for row in data_fixed_a[branch] if row["coordinate"] == b), None)
        center_b = next((row for row in data_fixed_b[branch] if row["coordinate"] == a), None)
        summary["branches"][branch] = {
            "label": label,
            "fixed_a_hard_valid_points": len(data_fixed_a[branch]),
            "fixed_b_hard_valid_points": len(data_fixed_b[branch]),
            "center_from_fixed_a": center_a,
            "center_from_fixed_b": center_b,
            "figure_png": str(png),
            "figure_pdf": str(pdf),
        }
    summary["shared_j_req_scale_mhz"] = [j_norm.vmin, j_norm.vmax]
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
