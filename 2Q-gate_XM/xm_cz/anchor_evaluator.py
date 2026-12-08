"""Rank fixed-A designs by aggregate S1, then calibrate with fidelity fallback.

The target may make its intentional CZ excursion while every logical input
should avoid unwanted population transfer. A source-only score cannot screen
the other three components of a superposition. It remains a diagnostic and an
optional explicit ceiling, never a resonance/anchor-ranking tie-breaker.
"""

from __future__ import annotations

from .evaluator import evaluate_ec


def _screen_anchors(payload: dict) -> tuple[dict, list[dict], list[tuple[dict, dict]]]:
    """Screen every anchor once and return the common accepted pool."""
    anchors = payload.get("rail_A_anchors", [])
    if not anchors:
        raise ValueError("rail_A_anchors must not be empty")
    maximum_s1 = float(payload.get("maximum_S1", float("inf")))
    maximum_source = float(payload.get("maximum_source_score", float("inf")))
    base = {
        k: v
        for k, v in payload.items()
        if k
        not in {
            "rail_A_anchors",
            "maximum_S1",
            "maximum_source_score",
            "fidelity_fallback_count",
            "anchor_ranking",
            "paired_best_fidelity_fallback_count",
        }
    }
    screening = []
    passing = []
    for anchor in anchors:
        trial = base | {
            "fixed_A": anchor["fixed_A"],
            "logical_splittings_GHz": [
                anchor["gate_logical_frequency_GHz"],
                base["logical_splittings_GHz"][1],
            ],
            "screening_only": True,
        }
        result = evaluate_ec(trial)
        position = result.get("S1_position") or {}
        record = {
            "anchor_id": anchor["anchor_id"],
            "anchor_hash": anchor["anchor_hash"],
            "readout_operating_frequency_GHz": anchor[
                "readout_operating_frequency_GHz"
            ],
            "status": result.get("status"),
            "S1": position.get("S1"),
            "intended_source_score": position.get("intended_source_score"),
            "maximum_logical_ratio": position.get("maximum_logical_ratio"),
            "logical_source": result.get("logical_source"),
            "fB_GHz": position.get("fB_GHz"),
        }
        accepted = (
            result.get("status") == "screened"
            and record["S1"] <= maximum_s1
            and record["intended_source_score"] <= maximum_source
        )
        record["passed_score_requirements"] = accepted
        screening.append(record)
        if accepted:
            passing.append((record, anchor))
    return base, screening, passing


def _calibrate_ranked(
    base: dict,
    screening: list[dict],
    passing: list[tuple[dict, dict]],
    *,
    ranking: str,
    fallback: int,
) -> dict:
    """Calibrate one ranking branch from a shared screening result."""
    if not passing:
        return {
            "status": "no_anchor_passed_screening",
            "anchor_ranking": ranking,
            "anchor_screening": screening,
            "anchors_considered": len(screening),
        }
    ranked = sorted(
        passing,
        key=lambda item: item[0]["S1"],
        reverse=ranking == "maximum_S1_worst_case",
    )
    attempts = []
    best_failure = None
    idle_frequency = base.get("rail_B_idle_operating_frequency_GHz")
    for rank, (screen, anchor) in enumerate(ranked[:fallback], 1):
        if idle_frequency is not None and screen["fB_GHz"] - 0.012 >= idle_frequency:
            attempts.append({
                "rank": rank, "anchor_id": anchor["anchor_id"],
                "status": "no_downward_calibration_window", "passed_fidelity": False,
            })
            continue
        trial = base | {
            "fixed_A": anchor["fixed_A"],
            "logical_splittings_GHz": [
                anchor["gate_logical_frequency_GHz"],
                base["logical_splittings_GHz"][1],
            ],
        }
        result = evaluate_ec(trial)
        final = result.get("final") or {}
        if (idle_frequency is not None and result.get("status") == "calibrated"
                and final["fB_GHz"] >= idle_frequency):
            result = result | {"status": "non_downward_tuning"}
        passes = (
            result.get("status") == "calibrated"
            and final.get("raw_fidelity", 0) > 0.95
            and final.get("postselected_fidelity", 0) > 0.999
        )
        attempts.append(
            {
                "rank": rank,
                "anchor_id": anchor["anchor_id"],
                "status": result.get("status"),
                "raw_fidelity": final.get("raw_fidelity"),
                "postselected_fidelity": final.get("postselected_fidelity"),
                "passed_fidelity": passes,
            }
        )
        if best_failure is None or final.get("raw_fidelity", -1) > (
            best_failure.get("final") or {}
        ).get("raw_fidelity", -1):
            best_failure = result | {"selected_anchor": anchor}
        if passes:
            return result | {
                "selected_anchor": anchor,
                "selected_anchor_rank": rank,
                "anchor_ranking": ranking,
                "anchor_screening": screening,
                "fidelity_attempts": attempts,
            }
    return (best_failure or {"status": (
        "no_downward_calibration_window" if idle_frequency is not None else "no_anchor_calibrated"
    )}) | {
        "workflow_status": "no_ranked_anchor_passed_fidelity",
        "anchor_ranking": ranking,
        "anchor_screening": screening,
        "fidelity_attempts": attempts,
    }


def evaluate_anchor_set(payload: dict) -> dict:
    anchors = payload.get("rail_A_anchors", [])
    if not anchors:
        raise ValueError("rail_A_anchors must not be empty")
    fallback = int(payload.get("fidelity_fallback_count", len(anchors)))
    ranking = payload.get("anchor_ranking", "minimum_S1")
    if ranking not in {"minimum_S1", "maximum_S1_worst_case"}:
        raise ValueError(
            "anchor_ranking must be minimum_S1 or maximum_S1_worst_case"
        )
    if fallback < 1:
        raise ValueError("fidelity_fallback_count must be positive")
    if ranking == "maximum_S1_worst_case" and fallback != 1:
        raise ValueError("Worst-case anchor ranking requires fidelity_fallback_count=1")
    base, screening, passing = _screen_anchors(payload)
    return _calibrate_ranked(
        base,
        screening,
        passing,
        ranking=ranking,
        fallback=fallback,
    )


def evaluate_anchor_extremes(payload: dict) -> dict:
    """Record production minimum-S1 and diagnostic maximum-S1 branches.

    Collision screening is shared.  The best branch retains ranked fidelity
    fallback; the worst branch calibrates only the largest-S1 eligible anchor.
    The top-level result mirrors the best branch for runner compatibility while
    both complete branch records are retained explicitly.
    """
    anchors = payload.get("rail_A_anchors", [])
    if not anchors:
        raise ValueError("rail_A_anchors must not be empty")
    fallback = int(payload.get("paired_best_fidelity_fallback_count", len(anchors)))
    if fallback < 1:
        raise ValueError("paired_best_fidelity_fallback_count must be positive")
    base, screening, passing = _screen_anchors(payload)
    best = _calibrate_ranked(
        base, screening, passing, ranking="minimum_S1", fallback=fallback
    )
    worst = _calibrate_ranked(
        base,
        screening,
        passing,
        ranking="maximum_S1_worst_case",
        fallback=1,
    )
    return best | {
        "paired_anchor_extremes": True,
        "shared_anchor_screening": screening,
        "best_case": best,
        "worst_case": worst,
        "best_case_passed_fidelity": any(
            row.get("passed_fidelity") for row in best.get("fidelity_attempts", [])
        ),
        "worst_case_passed_fidelity": any(
            row.get("passed_fidelity") for row in worst.get("fidelity_attempts", [])
        ),
    }
