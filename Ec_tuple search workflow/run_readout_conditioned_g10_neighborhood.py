#!/usr/bin/env python3
"""Rerun the current selected 5 MHz 4D ball at matched g/h=10 MHz settings."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = HERE / "readout_conditioned_extremes_5p90_6p10_2026-11-20"
SOURCE_CAMPAIGN = SOURCE / "paired_gate_campaign"
A_RESULTS = SOURCE / "readout/direct_ec/rail_a_step2_fr5p90/results.json"
B_RESULTS = SOURCE / "readout/direct_ec/rail_b_step2_fr6p10/results.json"
REPETITION = HERE / "run_sampled_anchor_repetition.py"
CENTER = (240, 158, 172, 242)


def utc():
    return datetime.now(UTC).isoformat()


def atomic_json(path: Path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def offsets(radius=5.0, step=2):
    values = range(-4, 5, step)
    return [x for x in __import__("itertools").product(values, repeat=4)
            if math.sqrt(sum(v*v for v in x)) <= radius + 1e-12]


def validated(path: Path):
    return {(round(r["ec1_target_mhz"]), round(r["ec2_target_mhz"])): r
            for r in json.loads(path.read_text()) if r.get("status") == "validated_pass"}


def source_repetitions():
    manifest = json.loads((SOURCE_CAMPAIGN / "campaign_manifest.json").read_text())
    return {tuple(job["ec_a_mhz"]): Path(job["directory"]) for job in manifest["jobs"]}


def branch_row(key, result, branch, idle_point):
    saved = result[branch]
    final = saved.get("final") or {}
    screen = saved.get("S1_position") or {}
    coupling = (final.get("couplings_GHz") or {}).get("A2_B1")
    calibrated = saved.get("status") == "calibrated"
    raw = final.get("raw_fidelity")
    post = final.get("postselected_fidelity")
    interactions = [
        float(candidate["fB_GHz"])
        for anchor_screen in saved.get("screening") or []
        for candidate in anchor_screen.get("logical_source_candidates", [])
        if candidate.get("status") == "valid" and candidate.get("fB_GHz") is not None
    ]
    idle = float(idle_point["operating_frequency_ghz"])
    idle_bare = [float(idle_point["bare_f1_ghz"]), float(idle_point["bare_f2_ghz"])]
    clearance = None if not interactions else 1000*(min(idle_bare)-max(interactions))
    tuning = None if final.get("fB_GHz") is None else 1000*(idle-final["fB_GHz"])
    hard = (
        calibrated and raw is not None and raw > 0.95 and post is not None and post > 0.999
        and not saved.get("frequency_boundary") and not saved.get("calibration_time_boundary")
        and not saved.get("calibration_detuning_boundary") and tuning is not None and tuning > 0
        and clearance is not None and clearance > 200
    )
    return {
        "ec_tuple_mhz": list(key), "hard_valid": hard, "status": saved.get("status"),
        "anchor_id": (saved.get("selected_anchor") or {}).get("anchor_id"),
        "logical_source": saved.get("logical_source"), "raw_fidelity": raw,
        "postselected_fidelity": post, "acceptance": final.get("acceptance"),
        "gate_time_ns": final.get("time_ns"), "gate_frequency_ghz": final.get("fB_GHz"),
        "collision_frequency_ghz": screen.get("fB_GHz"), "idle_frequency_ghz": idle,
        "tuning_mhz": tuning, "clearance_mhz": clearance,
        "j_req_mhz": None if coupling is None else 1000*coupling,
        "aggregate_s1": screen.get("S1"), "maximum_logical_ratio": screen.get("maximum_logical_ratio"),
        "frequency_boundary": bool(saved.get("frequency_boundary")),
        "calibration_time_boundary": bool(saved.get("calibration_time_boundary")),
        "calibration_detuning_boundary": bool(saved.get("calibration_detuning_boundary")),
    }


def summarize(output: Path, neighborhood, grouped, b_index):
    branches = {"best_case": [], "worst_case": []}
    for (a1, a2), _ in sorted(grouped.items()):
        repetition = output / "repetitions" / f"ecA_{a1}_{a2}"
        db = repetition / "gate_output/compact_anchor_results.sqlite"
        connection = sqlite3.connect(db)
        rows = connection.execute("SELECT ec_b1_mhz,ec_b2_mhz,result_json FROM gate_results").fetchall()
        connection.close()
        for b1, b2, text in rows:
            key = (a1, a2, round(b1), round(b2))
            point = b_index[(round(b1), round(b2))].get("point") or b_index[(round(b1), round(b2))]
            result = json.loads(text)
            for branch in branches:
                branches[branch].append(branch_row(key, result, branch, point))

    summary = {
        "schema": "readout-conditioned-g10-selected-4d-neighborhood-v1",
        "created_utc": utc(), "center_ec_tuple_mhz": list(CENTER), "target_g_mhz": 10.0,
        "cavity_frequencies_ghz": {"rail_A": 5.9, "rail_B": 6.1},
        "radius_mhz": 5.0, "lattice_step_mhz": 2, "expected_point_count": len(neighborhood),
        "hardware_reconciliation": "excluded_to_match_current_campaign",
        "branches": {},
    }
    for name, rows in branches.items():
        j = np.asarray([r["j_req_mhz"] for r in rows if r["j_req_mhz"] is not None])
        hard = [r for r in rows if r["hard_valid"]]
        center = next(r for r in rows if tuple(r["ec_tuple_mhz"]) == CENTER)
        spread = float((j.max()-j.min()) / ((j.max()+j.min())/2))
        summary["branches"][name] = {
            "recorded_point_count": len(rows), "hard_valid_point_count": len(hard),
            "complete_hard_valid_5mhz_ball": len(rows) == len(neighborhood) == len(hard),
            "relative_j_req_spread_at_most_15_percent": spread <= 0.15,
            "logical_source_counts": dict(Counter(r["logical_source"] for r in rows)),
            "anchor_counts": dict(Counter(r["anchor_id"] for r in rows)),
            "minimum_raw_fidelity": min(r["raw_fidelity"] for r in rows if r["raw_fidelity"] is not None),
            "minimum_postselected_fidelity": min(r["postselected_fidelity"] for r in rows if r["postselected_fidelity"] is not None),
            "minimum_clearance_mhz": min(r["clearance_mhz"] for r in rows if r["clearance_mhz"] is not None),
            "median_tuning_mhz": float(np.median([r["tuning_mhz"] for r in rows if r["tuning_mhz"] is not None])),
            "maximum_tuning_mhz": max(r["tuning_mhz"] for r in rows if r["tuning_mhz"] is not None),
            "j_req_mhz": {"minimum": float(j.min()), "median": float(np.median(j)), "maximum": float(j.max()), "relative_spread": spread},
            "maximum_logical_ratio": max(r["maximum_logical_ratio"] for r in rows if r["maximum_logical_ratio"] is not None),
            "center": center, "rows": sorted(rows, key=lambda r: r["ec_tuple_mhz"]),
        }
    summary["selected_tuple_valid_at_g10"] = all(
        b["complete_hard_valid_5mhz_ball"] and b["relative_j_req_spread_at_most_15_percent"]
        for b in summary["branches"].values()
    )
    atomic_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    neighborhood = {tuple(CENTER[i]+d[i] for i in range(4)) for d in offsets()}
    grouped = defaultdict(list)
    for a1, a2, b1, b2 in sorted(neighborhood): grouped[(a1, a2)].append((b1, b2))
    a_index, b_index, sources = validated(A_RESULTS), validated(B_RESULTS), source_repetitions()
    missing_a = sorted(set(grouped)-set(a_index)); missing_b = sorted({b for v in grouped.values() for b in v}-set(b_index))
    if missing_a or missing_b: raise RuntimeError(f"Readout-feasible neighborhood incomplete: A={missing_a}, B={missing_b}")
    atomic_json(output/"manifest.json", {"center_ec_tuple_mhz":list(CENTER), "tuple_count":len(neighborhood),
        "rail_a_pair_count":len(grouped), "target_g_mhz":10, "cavity_frequencies_ghz":{"rail_A":5.9,"rail_B":6.1},
        "paired_anchor_extremes":True, "hardware_reconciliation":"excluded", "created_utc":utc()})
    repetitions=output/"repetitions"; repetitions.mkdir(exist_ok=True)
    jobs=[]
    for (a1,a2), b_values in sorted(grouped.items()):
        directory=repetitions/f"ecA_{a1}_{a2}"; directory.mkdir(exist_ok=True)
        scan=directory/"readout_frequency_scan"
        if not scan.exists(): shutil.copytree(sources[(a1,a2)]/"readout_frequency_scan", scan)
        subset=[b_index[b] for b in b_values]; atomic_json(directory/"rail_b_targets_fr6p10.json", subset)
        jobs.append(((a1,a2),directory))

    def run(job):
        (a1,a2),directory=job
        if (directory/"gate_output/compaction_summary.json").exists(): return
        command=[sys.executable,str(REPETITION),"--selection-id",f"g10_A_{a1}_{a2}","--ec-a-mhz",str(a1),str(a2),
            "--rail-a-results",str(A_RESULTS),"--rail-b-results",str(directory/"rail_b_targets_fr6p10.json"),
            "--output",str(directory),"--workers",str(args.workers),"--target-g-mhz","10",
            "--rail-a-bare-resonator-ghz","5.9","--expected-rail-b-resonator-ghz","6.1",
            "--readout-feasible-only","--paired-anchor-extremes","--fixed-a-bounds-from-anchors","--skip-hardware-reconciliation"]
        with (directory/"repetition.log").open("a") as stream:
            subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures={pool.submit(run,j):j for j in jobs}
        for future in as_completed(futures):
            future.result()
            atomic_json(output/"status.json", {"updated_utc":utc(),"complete":sum((d/"gate_output/compaction_summary.json").exists() for _,d in jobs),"total":len(jobs)})
    result=summarize(output,neighborhood,grouped,b_index)
    print(json.dumps({k:v for k,v in result.items() if k!="branches"},indent=2))


if __name__ == "__main__": main()
