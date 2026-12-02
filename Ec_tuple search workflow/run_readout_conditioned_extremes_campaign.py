#!/usr/bin/env python3
"""Run the 5.9/6.1 GHz readout-conditioned paired-anchor EC campaign."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dualrail_readout_conditioned_matplotlib")


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
REPETITION = HERE / "run_sampled_anchor_repetition.py"
RAIL_A_RESONATOR_GHZ = 5.9
RAIL_B_RESONATOR_GHZ = 6.1


def utc():
    return datetime.now(UTC).isoformat()


def atomic_json(path: Path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_process(command, log_path, cwd=ROOT, *, detached=False):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        command,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=log_path.open("a"),
        stderr=subprocess.STDOUT,
        start_new_session=detached,
    )


def fine_maps(base: Path, workers: int):
    fine = base / "readout/fine_c1_c2"
    specifications = (
        ("rail_a_140_160_fr5p90", (140, 160), RAIL_A_RESONATOR_GHZ),
        ("rail_b_80_100_fr6p10", (80, 100), RAIL_B_RESONATOR_GHZ),
    )
    running = []
    for name, logical, resonator in specifications:
        output = fine / name
        if (output / "results.json").exists():
            continue
        output.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, "-m", "readout_workflow.fine_readout_feasibility",
            "--run", "--output", str(output), "--workers", str(workers),
            "--logical-frequency-mhz", *map(str, logical),
            "--abs-mean-chi-min-mhz", "1", "--bare-resonator-ghz", str(resonator),
            "--capacitance-step-ff", "1",
        ]
        running.append((name, run_process(command, output / "run.log")))
    failures = [(name, process.wait()) for name, process in running]
    failures = [(name, code) for name, code in failures if code]
    if failures:
        raise RuntimeError(f"Fine readout maps failed: {failures}")
    return fine


def direct_maps(base: Path, fine: Path, workers: int):
    direct = base / "readout/direct_ec"
    specifications = (
        (fine / "rail_a_140_160_fr5p90/results.json", direct / "rail_a_step2_fr5p90", (140,160), RAIL_A_RESONATOR_GHZ),
        (fine / "rail_b_80_100_fr6p10/results.json", direct / "rail_b_step2_fr6p10", (80,100), RAIL_B_RESONATOR_GHZ),
    )
    running = []
    for source, output, logical, resonator in specifications:
        if (output / "results.json").exists():
            continue
        output.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, "-m", "readout_workflow.direct_ec_feasibility",
            "--run", "--source", str(source), "--output", str(output),
            "--workers", str(workers), "--logical-frequency-mhz", *map(str,logical),
            "--bare-resonator-ghz", str(resonator), "--ec-step-mhz", "2",
            "--domain", "hull", "--orientation-domain", "full", "--hull-scale", "1.5",
        ]
        running.append((output.name, run_process(command, output / "run.log")))
    failures = [(name, process.wait()) for name, process in running]
    failures = [(name, code) for name, code in failures if code]
    if failures:
        raise RuntimeError(f"Direct EC readout maps failed: {failures}")
    return direct


def build_jobs(base: Path, direct: Path):
    a_results = direct / "rail_a_step2_fr5p90/results.json"
    b_results = direct / "rail_b_step2_fr6p10/results.json"
    rows = json.loads(a_results.read_text())
    feasible = sorted(
        (row for row in rows if row.get("status") == "validated_pass"),
        key=lambda row: (row["ec1_target_mhz"], row["ec2_target_mhz"]),
    )
    campaign = base / "paired_gate_campaign"
    jobs = []
    for index, row in enumerate(feasible, 1):
        ec = [round(row["ec1_target_mhz"]), round(row["ec2_target_mhz"])]
        selection_id = f"A_{index:04d}"
        jobs.append({
            "selection_id": selection_id,
            "ec_a_mhz": ec,
            "rail_a_results": str(a_results.resolve()),
            "rail_b_results": str(b_results.resolve()),
            "directory": str((campaign / f"{selection_id}_ecA_{ec[0]}_{ec[1]}").resolve()),
        })
    return campaign, jobs


def run_campaign(base: Path, direct: Path, parallel: int, workers: int):
    campaign, jobs = build_jobs(base, direct)
    campaign.mkdir(parents=True, exist_ok=True)
    manifest_path = campaign / "campaign_manifest.json"
    manifest = {
        "schema_version": 1,
        "created_utc": utc(),
        "workflow": "readout-conditioned-paired-anchor-extremes-v1",
        "cavity_frequencies_ghz": {"rail_A": RAIL_A_RESONATOR_GHZ, "rail_B": RAIL_B_RESONATOR_GHZ},
        "rail_b_gate_domain": "independent idle-readout validated points only",
        "overlay_stage": "omitted_by_design",
        "anchor_outputs": ["minimum_S1_with_fidelity_fallback", "maximum_S1_without_fallback"],
        "shared_anchor_screening": True,
        "hardware_reconciliation": "excluded",
        "parallel_repetitions": parallel,
        "workers_per_repetition": workers,
        "job_count": len(jobs),
        "jobs": jobs,
    }
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        for key in ("workflow", "cavity_frequencies_ghz", "rail_b_gate_domain", "jobs"):
            if old.get(key) != manifest.get(key):
                raise RuntimeError("Existing manifest differs; use a fresh campaign root")
    else:
        atomic_json(manifest_path, manifest)
    for job in jobs:
        compact = Path(job["directory"]) / "gate_output/compaction_summary.json"
        job["state"] = "complete" if compact.exists() else "pending"
    active = {}
    status_path = campaign / "campaign_status.json"

    def snapshot():
        atomic_json(status_path, {
            "updated_utc": utc(),
            "counts": {state: sum(row["state"] == state for row in jobs) for state in ("pending","running","complete","failed")},
            "jobs": [{key: row[key] for key in ("selection_id","ec_a_mhz","directory","state")} for row in jobs],
        })

    snapshot()
    while any(job["state"] in {"pending", "running"} for job in jobs):
        for job in jobs:
            if len(active) >= parallel:
                break
            if job["state"] != "pending":
                continue
            directory = Path(job["directory"])
            directory.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, str(REPETITION), "--selection-id", job["selection_id"],
                "--ec-a-mhz", *map(str,job["ec_a_mhz"]), "--rail-a-results", job["rail_a_results"],
                "--rail-b-results", job["rail_b_results"], "--output", job["directory"],
                "--workers", str(workers), "--rail-a-bare-resonator-ghz", str(RAIL_A_RESONATOR_GHZ),
                "--expected-rail-b-resonator-ghz", str(RAIL_B_RESONATOR_GHZ),
                "--readout-feasible-only", "--paired-anchor-extremes", "--fixed-a-bounds-from-anchors",
                "--skip-hardware-reconciliation",
            ]
            process = run_process(command, directory / "repetition.log")
            job.update(state="running", process=process)
            active[process.pid] = job
        snapshot()
        time.sleep(5)
        for pid, job in list(active.items()):
            code = job["process"].poll()
            if code is None:
                continue
            job["state"] = "complete" if code == 0 else "failed"
            del active[pid]
            snapshot()
    snapshot()
    return campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fine-workers-per-map", type=int, default=2)
    parser.add_argument("--direct-workers-per-map", type=int, default=2)
    parser.add_argument("--parallel-repetitions", type=int, default=4)
    parser.add_argument("--gate-workers", type=int, default=4)
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    base = args.root.resolve()
    base.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        print(json.dumps({
            "root": str(base), "cavity_frequencies_ghz": {"rail_A":5.9,"rail_B":6.1},
            "readout": {"fine_capacitance_step_ff":1,"direct_ec_step_mhz":2,"hull_scale":1.5,"orientation_domain":"full"},
            "gate": {"rail_b_targets":"validated_pass only","paired_anchor_extremes":True,"hardware_reconciliation":False},
        }, indent=2))
        return
    if args.background:
        command = [sys.executable, str(Path(__file__).resolve()), "--root", str(base),
                   "--fine-workers-per-map", str(args.fine_workers_per_map),
                   "--direct-workers-per-map", str(args.direct_workers_per_map),
                   "--parallel-repetitions", str(args.parallel_repetitions), "--gate-workers", str(args.gate_workers)]
        process = run_process(command, base / "pipeline.log", detached=True)
        atomic_json(base / "pipeline_launch.json", {"pid":process.pid,"started_utc":utc(),"command":command})
        print(json.dumps({"pid":process.pid,"root":str(base)},indent=2))
        return
    atomic_json(base / "pipeline_status.json", {"phase":"fine_readout_maps","updated_utc":utc()})
    fine = fine_maps(base, args.fine_workers_per_map)
    atomic_json(base / "pipeline_status.json", {"phase":"direct_ec_readout_maps","updated_utc":utc()})
    direct = direct_maps(base, fine, args.direct_workers_per_map)
    campaign, jobs = build_jobs(base, direct)
    b_rows = json.loads((direct / "rail_b_step2_fr6p10/results.json").read_text())
    atomic_json(base / "pipeline_status.json", {
        "phase":"paired_gate_campaign","updated_utc":utc(),"rail_a_jobs":len(jobs),
        "rail_b_readout_feasible_targets":sum(row.get("status")=="validated_pass" for row in b_rows),
    })
    run_campaign(base, direct, args.parallel_repetitions, args.gate_workers)
    atomic_json(base / "pipeline_status.json", {"phase":"complete","updated_utc":utc(),"campaign":str(campaign)})


if __name__ == "__main__":
    main()
