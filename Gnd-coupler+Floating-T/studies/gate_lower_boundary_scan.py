"""Diagnostic seven-mode gate scan below the normal 7 GHz ON boundary."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Gnd-coupler+Floating-T")]

from final_seven_validation import AUDIT, SEARCH, Gate
from floating_coupler.calibrate_on import cached_duration_search
from floating_coupler.precision import correct_gate_phase
from floating_coupler.precision import compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True)
    parser.add_argument("--seed-gate", required=True)
    parser.add_argument("--frequencies-ghz", nargs="+", type=float, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    record = json.loads(Path(args.cell).read_text())
    cell = record.get("calibrated_cell", record)
    previous = json.loads(Path(args.seed_gate).read_text())
    seed = previous.get("best", previous.get("phase_recalibrated_endpoint", previous))
    search = Gate(cell, SEARCH)
    audit = Gate(cell, AUDIT)
    rows = []
    began = time.perf_counter()
    for fc in args.frequencies_ghz:
        started = time.perf_counter()
        duration = cached_duration_search(
            search.duration_evaluator(float(fc), float(seed["fb_ghz"])),
            (70.0, 130.0), float(seed["time_ns"]), points=201,
        )
        candidate = duration["best_return"]
        if candidate is None:
            rows.append({"fc_ghz": fc, "status": "no return candidate"})
            continue
        try:
            corrected = correct_gate_phase(
                lambda fb: search.at(float(fc), fb, candidate["time_ns"]), candidate,
                max_evaluations=20,
            )
            audited = correct_gate_phase(
                lambda fb: audit.at(float(fc), fb, corrected["time_ns"]), corrected,
                max_evaluations=20,
            )
            fixed_search = search.at(
                float(fc), audited["fb_ghz"], audited["time_ns"]
            )
            rows.append({
                "fc_ghz": fc,
                "status": "evaluated",
                "search": corrected,
                "audit": audited,
                "fixed_search_at_audit_control": fixed_search,
                "fixed_control_comparison": compare(fixed_search, audited, "gate"),
                "seconds": time.perf_counter() - started,
            })
            print("LOWER_GATE", fc, audited["postselected_cz_fidelity"],
                  audited["logical_survival"], max(audited["leakage_by_input"]), flush=True)
        except ValueError as exc:
            rows.append({"fc_ghz": fc, "status": "phase correction failed", "error": str(exc)})
            print("LOWER_GATE_FAILED", fc, str(exc), flush=True)
    result = {
        "scope": "Diagnostic only: coupler ON frequencies below the approved >7 GHz boundary. Hardware fixed; duration rescanned and moved-rail frequency phase-corrected at each point.",
        "seed": seed,
        "rows": rows,
        "seconds": time.perf_counter() - began,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
