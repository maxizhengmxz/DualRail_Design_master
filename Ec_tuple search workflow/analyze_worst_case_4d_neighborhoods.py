#!/usr/bin/env python3
"""Build relaxed 5 MHz 4D neighborhoods from retained worst-case records."""

from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAMPAIGN = HERE / "worst_case_fractional_anchor_corrected_cavities_2026-11-13"
READOUT_B_ORIGINAL = HERE / "readout/direct_ec/rail_b_step2/results.json"
READOUT_B_SPLIT = HERE / "cavity_split_campaign_2026-11-09/readout/direct_ec/rail_b_step2_fr5p95/results.json"
OUTPUT = ROOT / "output/ec_tuple_selection_slides/worst_case_4d_neighborhoods"
RADIUS_MHZ = 5.0
STEP_MHZ = 2
MAX_RELATIVE_J_SPREAD = 0.15
SELECTED = (158, 240, 158, 226)


def idle_lookup(path: Path):
    return {
        (round(row["ec1_target_mhz"]), round(row["ec2_target_mhz"])): row["point"]
        for row in json.loads(path.read_text())
        if row["status"] == "validated_pass"
    }


def interactions(result):
    values = []
    for screen in result.get("screening") or []:
        for candidate in screen.get("logical_source_candidates") or []:
            if candidate.get("status") == "valid" and candidate.get("fB_GHz") is not None:
                values.append(float(candidate["fB_GHz"]))
    return values


def load_points():
    idle_original = idle_lookup(READOUT_B_ORIGINAL)
    idle_split = idle_lookup(READOUT_B_SPLIT)
    status = json.loads((CAMPAIGN / "campaign_status.json").read_text())
    points, audit = {}, Counter()
    jobs = [row for row in status["jobs"] if row["state"] == "complete"]
    for number, job in enumerate(jobs, 1):
        directory = Path(job["directory"])
        idle = idle_split if "split_6p05_5p95" in str(directory) else idle_original
        selection_path = directory / "anchor_selection.json"
        database = directory / "gate_output/compact_anchor_results.sqlite"
        if not selection_path.exists() or not database.exists():
            audit["missing_job_artifact"] += 1
            continue
        selection = json.loads(selection_path.read_text())
        connected = selection.get("eligible_anchor_frequency_ghz") or selection.get("largest_sampled_component_ghz")
        if not connected or len(connected) != 2:
            audit["missing_connected_range"] += 1
            continue
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
            rows = connection.execute(
                "SELECT ec_b1_mhz,ec_b2_mhz,status,raw_fidelity,postselected_fidelity,selected_anchor_id,result_json "
                "FROM gate_results"
            ).fetchall()
        a1, a2 = map(round, job["ec_a_mhz"])
        for b1, b2, state, raw_col, post_col, anchor_col, text in rows:
            b = (round(b1), round(b2))
            idle_point = idle.get(b)
            if idle_point is None:
                audit["rail_b_readout_invalid"] += 1
                continue
            if state != "calibrated" or text is None:
                audit["gate_not_calibrated"] += 1
                continue
            result = json.loads(text)
            final = result.get("final") or {}
            raw = float(final.get("raw_fidelity", raw_col or float("nan")))
            post = float(final.get("postselected_fidelity", post_col or float("nan")))
            if not raw > 0.95 or not post > 0.999:
                audit["fidelity_failure"] += 1
                continue
            if any(result.get(key) for key in ("frequency_boundary", "calibration_time_boundary", "calibration_detuning_boundary")):
                audit["calibration_boundary"] += 1
                continue
            collision_frequencies = interactions(result)
            if not collision_frequencies:
                audit["missing_interactions"] += 1
                continue
            idle_bare = [float(idle_point["bare_f1_ghz"]), float(idle_point["bare_f2_ghz"])]
            clearance = 1000.0 * (min(idle_bare) - max(collision_frequencies))
            if not clearance > 200.0:
                audit["signed_clearance_failure"] += 1
                continue
            gate_frequency = float(final["fB_GHz"])
            tuning = 1000.0 * (float(idle_point["operating_frequency_ghz"]) - gate_frequency)
            if tuning <= 0:
                audit["non_downward_tuning"] += 1
                continue
            selected_anchor = result.get("selected_anchor") or {}
            anchor_id = selected_anchor.get("anchor_id", anchor_col)
            anchor_frequency = selected_anchor.get("readout_operating_frequency_GHz")
            source = result.get("logical_source") or final.get("logical_source")
            coupling = (final.get("couplings_GHz") or {}).get("A2_B1")
            if None in (anchor_id, anchor_frequency, source, coupling):
                audit["missing_policy_metadata"] += 1
                continue
            key = (a1, a2, b[0], b[1])
            points[key] = {
                "ec_tuple_mhz": list(key),
                "rail_a_anchor_id": anchor_id,
                "rail_a_anchor_frequency_ghz": float(anchor_frequency),
                "rail_a_connected_operating_range_ghz": list(map(float, connected)),
                "logical_source": source,
                "raw_fidelity": raw,
                "postselected_fidelity": post,
                "gate_frequency_ghz": gate_frequency,
                "idle_to_gate_tuning_mhz": tuning,
                "idle_above_all_interactions_clearance_mhz": clearance,
                "required_interrail_coupling_mhz": 1000.0 * float(coupling),
                "source_repetition": str(directory),
            }
            audit["hard_valid_points"] += 1
        if number % 25 == 0:
            print(f"loaded {number}/{len(jobs)} repetitions", flush=True)
    return points, dict(audit)


def offsets():
    return [
        (a1, a2, b1, b2)
        for a1 in range(-4, 5, STEP_MHZ)
        for a2 in range(-4, 5, STEP_MHZ)
        for b1 in range(-4, 5, STEP_MHZ)
        for b2 in range(-4, 5, STEP_MHZ)
        if a1*a1 + a2*a2 + b1*b1 + b2*b2 <= RADIUS_MHZ**2 + 1e-9
    ]


def analyze(points):
    keys = np.asarray(list(points), dtype=int)
    lows, highs = keys.min(axis=0) - STEP_MHZ, keys.max(axis=0) + STEP_MHZ
    shape = tuple(((highs - lows) // STEP_MHZ + 1).tolist())
    mask = np.zeros(shape, dtype=bool)
    mask[tuple((((keys - lows) // STEP_MHZ).astype(int)).T)] = True
    distance = distance_transform_edt(mask) * STEP_MHZ
    required = offsets()
    centers = []
    for number, key_array in enumerate(keys, 1):
        key = tuple(map(int, key_array))
        index = tuple(((key_array - lows) // STEP_MHZ).astype(int))
        radius = float(distance[index])
        if radius <= RADIUS_MHZ:
            continue
        neighborhood = [points[tuple(key[i] + delta[i] for i in range(4))] for delta in required]
        j = np.asarray([row["required_interrail_coupling_mhz"] for row in neighborhood])
        tuning = np.asarray([row["idle_to_gate_tuning_mhz"] for row in neighborhood])
        clearance = np.asarray([row["idle_above_all_interactions_clearance_mhz"] for row in neighborhood])
        raw = np.asarray([row["raw_fidelity"] for row in neighborhood])
        post = np.asarray([row["postselected_fidelity"] for row in neighborhood])
        anchors = np.asarray([row["rail_a_anchor_frequency_ghz"] for row in neighborhood])
        midpoint = 0.5 * (j.min() + j.max())
        center = points[key]
        centers.append({
            "ec_tuple_mhz": list(key),
            "logical_source_at_center": center["logical_source"],
            "logical_sources_in_neighborhood": sorted({row["logical_source"] for row in neighborhood}),
            "anchor_ids_in_neighborhood": sorted({row["rail_a_anchor_id"] for row in neighborhood}),
            "four_dimensional_robustness_radius_mhz": min(radius, 20.0),
            "neighborhood_point_count": len(neighborhood),
            "neighborhood_maximum_tuning_mhz": float(tuning.max()),
            "neighborhood_median_tuning_mhz": float(np.median(tuning)),
            "neighborhood_minimum_clearance_mhz": float(clearance.min()),
            "neighborhood_minimum_raw_fidelity": float(raw.min()),
            "neighborhood_minimum_postselected_fidelity": float(post.min()),
            "neighborhood_minimum_j_req_mhz": float(j.min()),
            "neighborhood_median_j_req_mhz": float(np.median(j)),
            "neighborhood_maximum_j_req_mhz": float(j.max()),
            "neighborhood_relative_j_req_spread": float((j.max() - j.min()) / midpoint),
            "neighborhood_anchor_frequency_min_ghz": float(anchors.min()),
            "neighborhood_anchor_frequency_max_ghz": float(anchors.max()),
        })
        if number % 100000 == 0:
            print(f"analyzed {number}/{len(keys)} hard-valid points", flush=True)
    return centers


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    points, audit = load_points()
    centers = analyze(points)
    bounded = [row for row in centers if row["neighborhood_relative_j_req_spread"] <= MAX_RELATIVE_J_SPREAD]
    selected_center = next((row for row in centers if tuple(row["ec_tuple_mhz"]) == SELECTED), None)
    selected_bounded = selected_center is not None and selected_center["neighborhood_relative_j_req_spread"] <= MAX_RELATIVE_J_SPREAD

    if centers:
        with (OUTPUT / "worst_case_relaxed_centers.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(centers[0]))
            writer.writeheader()
            for row in centers:
                writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})

    fig, axes = plt.subplots(2, 1, figsize=(7.6, 12.0), sharex=True, sharey=True)
    projection_counts = {}
    for axis, indices, selected, rail in (
        (axes[0], (0, 1), SELECTED[:2], "A"),
        (axes[1], (2, 3), SELECTED[2:], "B"),
    ):
        coordinates = sorted({tuple(row["ec_tuple_mhz"][i] for i in indices) for row in bounded})
        projection_counts[rail] = len(coordinates)
        axis.scatter([p[0] for p in coordinates], [p[1] for p in coordinates], marker="s", s=22,
                     color="#7B2CBF", linewidths=0, edgecolors="none", antialiased=False)
        axis.scatter(*selected, marker="*", s=230, facecolor="#FFF176", edgecolor="#D62728", lw=1.6, zorder=5)
        axis.set(title=f"Worst-case projection onto rail-{rail} EC plane",
                 xlabel=rf"$E_{{C,{rail}1}}/h$ (MHz)", ylabel=rf"$E_{{C,{rail}2}}/h$ (MHz)")
        axis.set_aspect("equal")
        axis.grid(False)
    fig.suptitle("Worst-anchor feasible 5 MHz-radius 4D neighborhood centers\n"
                 r"All 233 sampled neighbors pass; relative $J_{\rm req}$ spread $\leq15\%$", fontsize=14)
    fig.subplots_adjust(left=.14, right=.97, bottom=.07, top=.90, hspace=.22)
    stem = "worst_case_feasible_4d_neighborhood_center_projections"
    fig.savefig(OUTPUT / f"{stem}.png", dpi=240, facecolor="white")
    fig.savefig(OUTPUT / f"{stem}.pdf", facecolor="white")
    plt.close(fig)

    summary = {
        "schema": "worst-case-relaxed-4d-neighborhoods-v1",
        "campaign": str(CAMPAIGN.resolve()),
        "hard_valid_audit": audit,
        "hard_valid_points": len(points),
        "complete_233_point_center_count": len(centers),
        "centers_with_relative_j_req_spread_at_most_15_percent": len(bounded),
        "projection_counts": projection_counts,
        "selected_tuple_mhz": list(SELECTED),
        "selected_tuple_has_complete_hard_valid_5mhz_ball": selected_center is not None,
        "selected_tuple_passes_15_percent_j_req_spread": selected_bounded,
        "selected_tuple_neighborhood": selected_center,
        "figure_png": str((OUTPUT / f"{stem}.png").resolve()),
        "figure_pdf": str((OUTPUT / f"{stem}.pdf").resolve()),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
