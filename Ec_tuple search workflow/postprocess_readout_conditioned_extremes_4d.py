#!/usr/bin/env python3
"""Calibration-adaptive 4D neighborhoods for paired best/worst S1 branches."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sqlite3
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
ANALYZER = HERE / "select_relaxed_adaptive_4d_best_case.py"
RAW_MIN = 0.95
POST_MIN = 0.999
CLEARANCE_MIN_MHZ = 200.0
MAX_RELATIVE_J_SPREAD = 0.15
BRANCHES = (("best_case", "Minimum-$S_1$ + fallback"), ("worst_case", "Maximum-$S_1$ diagnostic"))


def load_analyzer():
    spec = importlib.util.spec_from_file_location("adaptive_four_d", ANALYZER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def idle_lookup(path: Path):
    return {
        (round(row["ec1_target_mhz"]), round(row["ec2_target_mhz"])): row["point"]
        for row in json.loads(path.read_text())
        if row.get("status") == "validated_pass"
    }


def retained_interactions(result: dict):
    values = []
    for screen in result.get("screening") or []:
        for candidate in screen.get("logical_source_candidates", []):
            if candidate.get("status") == "valid" and candidate.get("fB_GHz") is not None:
                values.append(float(candidate["fB_GHz"]))
    return values


def load_branch(campaign: Path, rail_b_results: Path, branch: str):
    idle = idle_lookup(rail_b_results)
    status = json.loads((campaign / "campaign_status.json").read_text())
    complete = [job for job in status["jobs"] if job["state"] == "complete"]
    points = {}
    audit = Counter()
    for index, job in enumerate(complete, 1):
        database = Path(job["directory"]) / "gate_output/compact_anchor_results.sqlite"
        if not database.exists():
            audit["missing_gate_database"] += 1
            continue
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
            rows = connection.execute(
                "SELECT ec_b1_mhz,ec_b2_mhz,result_json FROM gate_results"
            )
            for b1_value, b2_value, text in rows:
                b = (round(b1_value), round(b2_value))
                idle_point = idle.get(b)
                if idle_point is None:
                    audit["rail_B_readout_invalid"] += 1
                    continue
                if text is None:
                    audit["missing_result"] += 1
                    continue
                result = (json.loads(text).get(branch) or {})
                final = result.get("final") or {}
                if result.get("status") != "calibrated":
                    audit["gate_not_calibrated"] += 1
                    continue
                raw = final.get("raw_fidelity")
                post = final.get("postselected_fidelity")
                if raw is None or post is None or not float(raw) > RAW_MIN or not float(post) > POST_MIN:
                    audit["fidelity_failure"] += 1
                    continue
                if any(bool(result.get(key)) for key in (
                    "frequency_boundary", "calibration_time_boundary", "calibration_detuning_boundary"
                )):
                    audit["calibration_boundary"] += 1
                    continue
                interactions = retained_interactions(result)
                if not interactions:
                    audit["missing_interaction_diagnostics"] += 1
                    continue
                idle_bare = [float(idle_point["bare_f1_ghz"]), float(idle_point["bare_f2_ghz"])]
                clearance = 1000.0 * (min(idle_bare) - max(interactions))
                if not clearance > CLEARANCE_MIN_MHZ:
                    audit["signed_clearance_failure"] += 1
                    continue
                gate_frequency = final.get("fB_GHz")
                if gate_frequency is None:
                    audit["missing_gate_frequency"] += 1
                    continue
                gate_frequency = float(gate_frequency)
                tuning = 1000.0 * (float(idle_point["operating_frequency_ghz"]) - gate_frequency)
                if tuning <= 0:
                    audit["non_downward_tuning"] += 1
                    continue
                selected_anchor = result.get("selected_anchor") or {}
                anchor_id = selected_anchor.get("anchor_id")
                anchor_frequency = selected_anchor.get("readout_operating_frequency_GHz")
                source = result.get("logical_source") or final.get("logical_source")
                coupling = (final.get("couplings_GHz") or {}).get("A2_B1")
                if anchor_id is None or anchor_frequency is None or source is None or coupling is None:
                    audit["missing_policy_identity"] += 1
                    continue
                a1, a2 = map(round, job["ec_a_mhz"])
                key = (a1, a2, b[0], b[1])
                points[key] = {
                    "provenance": branch,
                    "ec_tuple_mhz": list(key),
                    "selection_id": job["selection_id"],
                    "rail_a_anchor_id": anchor_id,
                    "rail_a_anchor_frequency_ghz": float(anchor_frequency),
                    "logical_source": source,
                    "raw_fidelity": float(raw),
                    "postselected_fidelity": float(post),
                    "gate_frequency_ghz": gate_frequency,
                    "idle_operating_frequency_ghz": float(idle_point["operating_frequency_ghz"]),
                    "idle_to_gate_tuning_mhz": tuning,
                    "idle_above_all_interactions_clearance_mhz": clearance,
                    "maximum_interaction_frequency_ghz": max(interactions),
                    "required_interrail_coupling_mhz": 1000.0 * float(coupling),
                    "source_repetition": str(Path(job["directory"])),
                }
                audit["hard_valid_points"] += 1
        if index % 10 == 0 or index == len(complete):
            print(f"[{branch}] loaded {index}/{len(complete)} rail-A repetitions", flush=True)
    audit["failed_rail_a_repetitions"] = status["counts"]["failed"]
    return points, dict(audit)


def write_centers(path: Path, centers: list[dict]):
    if not centers:
        return
    fields = list(centers[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in centers:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})


def project(axis, rows, pair, title, best):
    grouped = {}
    for row in rows:
        coordinate = tuple(row["ec_tuple_mhz"][index] for index in pair)
        current = grouped.get(coordinate)
        if current is None or row["neighborhood_maximum_tuning_mhz"] < current["neighborhood_maximum_tuning_mhz"]:
            grouped[coordinate] = row
    image = axis.scatter(
        [key[0] for key in grouped], [key[1] for key in grouped],
        c=[row["neighborhood_maximum_tuning_mhz"] for row in grouped.values()],
        cmap="magma_r", s=23, edgecolors="black", linewidths=.2,
    )
    selected = tuple(best["ec_tuple_mhz"][index] for index in pair)
    axis.scatter(*selected, marker="*", s=220, facecolor="#fff176", edgecolor="#d62728", linewidth=1.7)
    axis.annotate(str(selected), selected, xytext=(6, 6), textcoords="offset points", fontsize=8,
                  bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": .8})
    axis.set(title=title, xlabel=r"$E_{C,1}/h$ (MHz)", ylabel=r"$E_{C,2}/h$ (MHz)")
    axis.set_aspect("equal")
    axis.grid(False)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--rail-b-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    analyzer = load_analyzer()
    summaries = {}
    figure_rows = {}
    for branch, label in BRANCHES:
        points, audit = load_branch(campaign, args.rail_b_results.resolve(), branch)
        centers = analyzer.analyze(branch, points)
        bounded = [row for row in centers if row["neighborhood_relative_j_req_spread"] <= MAX_RELATIVE_J_SPREAD]
        ranked = sorted(bounded, key=analyzer.rank_key)
        best = ranked[0] if ranked else None
        write_centers(output / f"{branch}_4d_centers.csv", centers)
        summaries[branch] = {
            "label": label,
            "audit": audit,
            "hard_valid_tuple_count": len(points),
            "complete_5mhz_center_count": len(centers),
            "centers_with_relative_j_req_spread_at_most_15_percent": len(bounded),
            "best": best,
            "top_20": ranked[:20],
        }
        figure_rows[branch] = (bounded, best)
        del points

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 12.0), layout="constrained")
    for row_index, (branch, label) in enumerate(BRANCHES):
        bounded, best = figure_rows[branch]
        if not bounded or best is None:
            continue
        image_a = project(axes[row_index, 0], bounded, (0, 1), f"{label}: rail-A projection", best)
        image_b = project(axes[row_index, 1], bounded, (2, 3), f"{label}: rail-B projection", best)
        fig.colorbar(image_a, ax=axes[row_index, 0], label="Neighborhood maximum rail-B tuning (MHz)", shrink=.82)
        fig.colorbar(image_b, ax=axes[row_index, 1], label="Neighborhood maximum rail-B tuning (MHz)", shrink=.82)
    fig.suptitle("Calibration-adaptive 5 MHz 4D neighborhoods\nrail-A cavity 5.9 GHz; rail-B cavity 6.1 GHz", fontsize=14)
    figure_png = output / "paired_best_worst_4d_neighborhood_projections.png"
    figure_pdf = output / "paired_best_worst_4d_neighborhood_projections.pdf"
    fig.savefig(figure_png, dpi=220, facecolor="white")
    fig.savefig(figure_pdf, facecolor="white")
    plt.close(fig)

    summary = {
        "schema": "readout-conditioned-paired-extremes-adaptive-4d-v1",
        "cavity_frequencies_ghz": {"rail_A": 5.9, "rail_B": 6.1},
        "hard_requirements": [
            "stored idle readout feasibility for both rails",
            "raw fidelity > 0.95",
            "postselected fidelity > 0.999",
            "successful non-boundary calibration",
            "downward rail-B tuning",
            "idle above every retained interaction by >200 MHz",
            "complete 233-point 5 MHz 4D neighborhood",
        ],
        "requirements_not_imposed": [
            "same logical source throughout neighborhood",
            "same rail-A anchor throughout neighborhood",
            "nonempty joint rail-A connected interval",
            "hardware reconciliation",
        ],
        "relative_j_req_spread_limit": MAX_RELATIVE_J_SPREAD,
        "ranking": [
            "largest 4D hard-valid radius",
            "smallest neighborhood maximum rail-B tuning",
            "smallest relative J_req spread",
            "largest neighborhood minimum clearance",
            "largest neighborhood minimum raw then postselected fidelity",
        ],
        "branches": summaries,
        "figure_png": str(figure_png),
        "figure_pdf": str(figure_pdf),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({
        "output": str(output),
        "branches": {
            branch: {
                "hard_valid_tuple_count": value["hard_valid_tuple_count"],
                "complete_5mhz_center_count": value["complete_5mhz_center_count"],
                "bounded_center_count": value["centers_with_relative_j_req_spread_at_most_15_percent"],
                "best": value["best"],
            }
            for branch, value in summaries.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
