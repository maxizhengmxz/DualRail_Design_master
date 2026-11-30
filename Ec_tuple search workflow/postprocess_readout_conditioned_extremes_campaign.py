#!/usr/bin/env python3
"""Campaign-level selection for paired minimum-/maximum-S1 gate results."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.lines import Line2D
from scipy.ndimage import distance_transform_edt


RAW_MIN = 0.95
POST_MIN = 0.999
CLEARANCE_MIN_MHZ = 200.0
RADIUS_MHZ = 5.0
MIN_MARGIN_MHZ = 5.0
STEP_MHZ = 2
BRANCHES = ("best_case", "worst_case")


def readout(path: Path):
    rows = json.loads(path.read_text())
    valid = {
        (round(row["ec1_target_mhz"]), round(row["ec2_target_mhz"])): row["point"]
        for row in rows
        if row.get("status") == "validated_pass"
    }
    domain = [(round(row["ec1_target_mhz"]), round(row["ec2_target_mhz"])) for row in rows]
    return valid, domain


def interactions(result: dict) -> list[float]:
    values = []
    for screen in result.get("screening") or []:
        for candidate in screen.get("logical_source_candidates", []):
            if candidate.get("status") == "valid" and candidate.get("fB_GHz") is not None:
                values.append(float(candidate["fB_GHz"]))
    return values


def candidate(result: dict, ec: tuple[int, int], idle: dict) -> tuple[dict | None, str | None]:
    final = result.get("final") or {}
    if result.get("status") != "calibrated":
        return None, "gate_not_calibrated"
    raw = final.get("raw_fidelity")
    post = final.get("postselected_fidelity")
    if raw is None or post is None or not float(raw) > RAW_MIN or not float(post) > POST_MIN:
        return None, "fidelity_failure"
    point = idle.get(ec)
    selected_anchor = result.get("selected_anchor") or {}
    anchor = selected_anchor.get("anchor_id")
    gate_frequency = final.get("fB_GHz")
    if point is None or anchor is None or gate_frequency is None:
        return None, "missing_readout_or_gate_metadata"
    retained = interactions(result)
    if not retained:
        return None, "missing_interaction_diagnostics"
    idle_bare = [float(point["bare_f1_ghz"]), float(point["bare_f2_ghz"])]
    clearance = 1000.0 * (min(idle_bare) - max(retained))
    if not clearance > CLEARANCE_MIN_MHZ:
        return None, "signed_clearance_failure"
    idle_frequency = float(point["operating_frequency_ghz"])
    gate_frequency = float(gate_frequency)
    tuning = 1000.0 * (idle_frequency - gate_frequency)
    if tuning <= 0:
        return None, "non_downward_tuning"
    shifts = [1000.0 * (gate_frequency - value) for value in idle_bare]
    return {
        "ec_b_mhz": list(ec),
        "raw_fidelity": float(raw),
        "postselected_fidelity": float(post),
        "selected_anchor_id": anchor,
        "selected_anchor_readout_frequency_ghz": selected_anchor.get(
            "readout_operating_frequency_GHz"
        ),
        "anchor_ranking": result.get("anchor_ranking"),
        "logical_source": result.get("logical_source") or final.get("logical_source"),
        "gate_frequency_ghz": gate_frequency,
        "idle_operating_frequency_ghz": idle_frequency,
        "idle_to_gate_operating_frequency_tuning_mhz": tuning,
        "bare_frequency_shift_b1_mhz": shifts[0],
        "bare_frequency_shift_b2_mhz": shifts[1],
        "maximum_absolute_bare_frequency_shift_mhz": max(map(abs, shifts)),
        "idle_above_all_interactions_clearance_mhz": clearance,
        "maximum_interaction_frequency_ghz": max(retained),
        "required_interrail_coupling_mhz": 1000.0
        * float((final.get("couplings_GHz") or {}).get("A2_B1", float("nan"))),
        "idle_logical_splitting_ghz": float(point["splitting_ghz"]),
    }, None


def select(candidates: list[dict], domain: list[tuple[int, int]]):
    if not candidates:
        return None, {"hard_valid_points": 0, "points_meeting_same_anchor_margin": 0}
    xs = np.arange(min(x for x, _ in domain), max(x for x, _ in domain) + STEP_MHZ, STEP_MHZ)
    ys = np.arange(min(y for _, y in domain), max(y for _, y in domain) + STEP_MHZ, STEP_MHZ)
    xi = {round(value): index for index, value in enumerate(xs)}
    yi = {round(value): index for index, value in enumerate(ys)}
    by_ec = {tuple(row["ec_b_mhz"]): row for row in candidates}
    margins = {}
    for anchor in {row["selected_anchor_id"] for row in candidates}:
        mask = np.zeros((len(ys), len(xs)), dtype=bool)
        for row in candidates:
            if row["selected_anchor_id"] == anchor:
                x, y = row["ec_b_mhz"]
                mask[yi[y], xi[x]] = True
        margins[anchor] = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] * STEP_MHZ
    offsets = [
        (dx, dy)
        for dx in range(-4, 5, STEP_MHZ)
        for dy in range(-4, 5, STEP_MHZ)
        if dx * dx + dy * dy <= RADIUS_MHZ**2 + 1e-9
    ]
    for row in candidates:
        x, y = row["ec_b_mhz"]
        anchor = row["selected_anchor_id"]
        row["anchor_consistent_robustness_margin_mhz"] = float(margins[anchor][yi[y], xi[x]])
        neighborhood = [
            other
            for dx, dy in offsets
            if (other := by_ec.get((x + dx, y + dy))) is not None
            and other["selected_anchor_id"] == anchor
        ]
        row["neighborhood_point_count"] = len(neighborhood)
        row["neighborhood_raw_fidelity_median"] = float(
            np.median([other["raw_fidelity"] for other in neighborhood])
        )
        row["neighborhood_postselected_fidelity_median"] = float(
            np.median([other["postselected_fidelity"] for other in neighborhood])
        )
        row["neighborhood_maximum_absolute_bare_frequency_shift_mhz"] = float(
            max(other["maximum_absolute_bare_frequency_shift_mhz"] for other in neighborhood)
        )
    robust = [
        row
        for row in candidates
        if row["anchor_consistent_robustness_margin_mhz"] >= MIN_MARGIN_MHZ
    ]
    chosen = min(
        robust or candidates,
        key=lambda row: (
            row["neighborhood_maximum_absolute_bare_frequency_shift_mhz"],
            -row["neighborhood_raw_fidelity_median"],
            -row["neighborhood_postselected_fidelity_median"],
            -row["anchor_consistent_robustness_margin_mhz"],
        ),
    )
    return chosen, {
        "hard_valid_points": len(candidates),
        "points_meeting_same_anchor_margin": len(robust),
        "margin_fallback_used": not bool(robust),
    }


def process_job(job: dict, idle: dict, domain: list[tuple[int, int]]):
    directory = Path(job["directory"])
    database = directory / "gate_output/compact_anchor_results.sqlite"
    outcome = {
        "selection_id": job["selection_id"],
        "ec_a_mhz": job["ec_a_mhz"],
        "source_repetition": str(directory),
        "branches": {},
    }
    if job["state"] != "complete" or not database.exists():
        outcome["state"] = "failed"
        return outcome
    candidates = {branch: [] for branch in BRANCHES}
    rejections = {branch: Counter() for branch in BRANCHES}
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        rows = connection.execute("SELECT ec_b1_mhz,ec_b2_mhz,result_json FROM gate_results")
        for ec1, ec2, result_text in rows:
            if result_text is None:
                for branch in BRANCHES:
                    rejections[branch]["missing_result"] += 1
                continue
            paired = json.loads(result_text)
            ec = (round(ec1), round(ec2))
            for branch in BRANCHES:
                record, reason = candidate(paired.get(branch) or {}, ec, idle)
                if record is None:
                    rejections[branch][reason or "unknown"] += 1
                else:
                    candidates[branch].append(record)
    for branch in BRANCHES:
        chosen, audit = select(candidates[branch], domain)
        if chosen is not None:
            chosen.update(
                selection_id=job["selection_id"],
                ec_a_mhz=job["ec_a_mhz"],
                source_repetition=str(directory),
                branch=branch,
            )
        outcome["branches"][branch] = {
            "selection": chosen,
            "audit": {**audit, "rejection_counts": dict(rejections[branch])},
        }
    outcome["state"] = "complete"
    return outcome


def readout_background(path: Path):
    rows = json.loads(path.read_text())
    xs = sorted({round(row["ec1_target_mhz"]) for row in rows})
    ys = sorted({round(row["ec2_target_mhz"]) for row in rows})
    grid = np.full((len(ys), len(xs)), np.nan)
    for row in rows:
        x, y = round(row["ec1_target_mhz"]), round(row["ec2_target_mhz"])
        grid[ys.index(y), xs.index(x)] = float(row.get("status") == "validated_pass")
    return xs, ys, grid


def plot(selections: dict[str, list[dict]], rail_a_results: Path, output: Path):
    xs, ys, background = readout_background(rail_a_results)
    panels = (
        ("neighborhood_raw_fidelity_median", "Median raw CZ fidelity", 100.0, "viridis", (95, 100), "%"),
        ("neighborhood_postselected_fidelity_median", "Median post-selected CZ fidelity", 100.0, "magma", (99.9, 100), "%"),
        ("neighborhood_maximum_absolute_bare_frequency_shift_mhz", "Neighborhood maximum |rail-B bare-frequency shift|", 1.0, "magma_r", None, "MHz"),
        ("anchor_consistent_robustness_margin_mhz", "Anchor-consistent robustness margin", 1.0, "viridis", None, "MHz"),
    )
    all_figures = {}
    extent = [min(xs) - 1, max(xs) + 1, min(ys) - 1, max(ys) + 1]
    for branch, title in (("best_case", "Minimum-$S_1$ + fidelity fallback"), ("worst_case", "Maximum-$S_1$ diagnostic")):
        rows = selections[branch]
        if not rows:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(15.5, 12.7), layout="constrained")
        for axis, (key, panel_title, scale, cmap, limits, unit) in zip(axes.flat, panels):
            axis.imshow(
                background, origin="lower", interpolation="nearest", extent=extent,
                aspect="equal", cmap=ListedColormap(["#e2e6e9", "#d8efe8"]),
                norm=BoundaryNorm([-.5, .5, 1.5], 2),
            )
            values = [row[key] * scale for row in rows]
            norm = Normalize(*(limits or (min(values), max(values))))
            image = axis.scatter(
                [row["ec_a_mhz"][0] for row in rows],
                [row["ec_a_mhz"][1] for row in rows],
                c=values, cmap=cmap, norm=norm, s=34,
                edgecolors="black", linewidths=.35,
            )
            fig.colorbar(image, ax=axis, label=unit, shrink=.82)
            axis.plot([min(xs), max(xs)], [min(xs), max(xs)], "k--", lw=.7, alpha=.5)
            axis.set(
                title=panel_title,
                xlabel=r"$E_{C,A1}/h$ (MHz)",
                ylabel=r"$E_{C,A2}/h$ (MHz)",
            )
            axis.set_aspect("equal")
            axis.grid(False)
        fig.suptitle(
            f"Readout-conditioned paired-anchor campaign: {title}\n"
            "rail-A cavity 5.9 GHz; rail-B cavity 6.1 GHz",
            fontsize=14,
        )
        stem = f"{branch}_best_configurations_on_rail_a_readout_map"
        fig.savefig(output / f"{stem}.png", dpi=220, facecolor="white")
        fig.savefig(output / f"{stem}.pdf", facecolor="white")
        plt.close(fig)
        all_figures[branch] = {
            "png": str((output / f"{stem}.png").resolve()),
            "pdf": str((output / f"{stem}.pdf").resolve()),
        }

    fig, axis = plt.subplots(figsize=(10, 8.5), layout="constrained")
    axis.imshow(
        background, origin="lower", interpolation="nearest", extent=extent,
        aspect="equal", cmap=ListedColormap(["#e2e6e9", "#d8efe8"]),
        norm=BoundaryNorm([-.5, .5, 1.5], 2),
    )
    styles = {
        "both branches selected": ("#16865c", "o"),
        "one branch selected": ("#e69f00", "s"),
        "complete without selection": ("#7b6fd0", "^"),
        "failed repetition": ("#cc3311", "x"),
    }
    return all_figures, fig, axis, styles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--rail-a-results", type=Path, required=True)
    parser.add_argument("--rail-b-results", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    output = campaign / "campaign_summary"
    output.mkdir(parents=True, exist_ok=True)
    idle, domain = readout(args.rail_b_results.resolve())
    status = json.loads((campaign / "campaign_status.json").read_text())

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_job, job, idle, domain): job["selection_id"]
            for job in status["jobs"]
        }
        for index, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if index % 10 == 0 or index == len(futures):
                print(f"processed {index}/{len(futures)} rail-A repetitions", flush=True)
    results.sort(key=lambda row: row["selection_id"])
    selections = {
        branch: [
            row["branches"][branch]["selection"]
            for row in results
            if row.get("state") == "complete"
            and row["branches"][branch]["selection"] is not None
        ]
        for branch in BRANCHES
    }

    figures, status_fig, status_axis, styles = plot(
        selections, args.rail_a_results.resolve(), output
    )
    categories = []
    for row in results:
        if row.get("state") != "complete":
            category = "failed repetition"
        else:
            count = sum(row["branches"][branch]["selection"] is not None for branch in BRANCHES)
            category = "both branches selected" if count == 2 else "one branch selected" if count == 1 else "complete without selection"
        categories.append({"ec_a_mhz": row["ec_a_mhz"], "category": category})
    handles = []
    for category, (color, marker) in styles.items():
        subset = [row for row in categories if row["category"] == category]
        if not subset:
            continue
        status_axis.scatter(
            [row["ec_a_mhz"][0] for row in subset],
            [row["ec_a_mhz"][1] for row in subset],
            color=color, marker=marker, s=25, linewidths=.8,
        )
        handles.append(Line2D([], [], marker=marker, ls="", color=color, label=f"{category} ({len(subset)})"))
    status_axis.legend(handles=handles, loc="upper right", fontsize=8)
    status_axis.set(
        title="Readout-conditioned paired-anchor campaign status",
        xlabel=r"$E_{C,A1}/h$ (MHz)",
        ylabel=r"$E_{C,A2}/h$ (MHz)",
    )
    status_axis.set_aspect("equal")
    status_axis.grid(False)
    status_fig.savefig(output / "campaign_status_on_rail_a_readout_map.png", dpi=220, facecolor="white")
    status_fig.savefig(output / "campaign_status_on_rail_a_readout_map.pdf", facecolor="white")
    plt.close(status_fig)

    payload = {
        "schema": "readout-conditioned-paired-anchor-campaign-summary-v1",
        "cavity_frequencies_ghz": {"rail_A": 5.9, "rail_B": 6.1},
        "gate_domain": "rail-B points independently validated for idle readout only",
        "overlay_stage": "omitted_by_design",
        "hardware_reconciliation": "excluded",
        "selection_policy": {
            "raw_fidelity_strictly_greater_than": RAW_MIN,
            "postselected_fidelity_strictly_greater_than": POST_MIN,
            "idle_above_all_interactions_clearance_strictly_greater_than_mhz": CLEARANCE_MIN_MHZ,
            "rail_b_tuning_direction": "idle_to_lower_gate_frequency",
            "neighborhood_radius_mhz": RADIUS_MHZ,
            "minimum_same_anchor_margin_mhz": MIN_MARGIN_MHZ,
            "primary_ranking": "minimum neighborhood maximum absolute rail-B bare-frequency shift",
            "fidelity_summary": "neighborhood median",
        },
        "campaign_counts": status["counts"],
        "category_counts": dict(Counter(row["category"] for row in categories)),
        "branch_selection_counts": {branch: len(rows) for branch, rows in selections.items()},
        "selections": selections,
        "jobs": results,
        "figures": figures,
    }
    (output / "campaign_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key not in {"selections", "jobs"}}, indent=2))


if __name__ == "__main__":
    main()
