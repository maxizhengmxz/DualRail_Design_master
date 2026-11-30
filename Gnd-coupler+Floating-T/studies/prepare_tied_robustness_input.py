"""Package a calibrated tied-p seven-mode cell for the robustness workflow.

The robustness kernel intentionally uses separate five-transmon and isolated
readout representations.  This adapter derives both from the same frozen
integrated physical circuit, while retaining the established readout cases.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path


def load(path: str):
    return json.loads(Path(path).read_text())


def rail_readout(physical, template, pair: str):
    record = deepcopy(template)
    modes = ("A1", "A2") if pair == "A" else ("B1", "B2")
    resonator = "rA" if pair == "A" else "rB"
    pads = {pad for mode in modes for pad in physical["pad_pairs"][mode]}
    nodes = pads | {resonator}
    record["physical"] = {
        "pad_pairs": {mode: physical["pad_pairs"][mode] for mode in modes},
        "ground_capacitances_ff": {
            pad: value
            for pad, value in physical["ground_capacitances_ff"].items()
            if pad in pads
        },
        "pad_mutual_capacitances_ff": {
            mode: physical["pad_mutual_capacitances_ff"][mode] for mode in modes
        },
        "physical_links": [
            deepcopy(link)
            for link in physical["physical_links"]
            if link["from"] in nodes and link["to"] in nodes
        ],
        "resonator_self_capacitance_ff": physical["resonator_self_capacitances_ff"][resonator],
        "resonator_inductance_nh": physical["resonator_inductances_nh"][resonator],
        "nominal_unloaded_impedance_ohm": 50.0,
        "note": "Exact tied-p physical subcircuit extracted from the calibrated integrated cell.",
    }
    return record


def package(template_path: str, idle_path: str, gate_path: str):
    template = load(template_path)
    idle = load(idle_path)
    cell = idle["calibrated_cell"]
    physical = cell["physical"]
    gate = load(gate_path)["best"]
    non_resonator_links = [
        deepcopy(link)
        for link in physical["physical_links"]
        if not ({link["from"], link["to"]} & {"rA", "rB"})
    ]
    five = {
        "pad_pairs": deepcopy(physical["pad_pairs"]),
        "grounds_ff": deepcopy(physical["ground_capacitances_ff"]),
        "shunts_ff": deepcopy(physical["pad_mutual_capacitances_ff"]),
        "links": non_resonator_links,
        "targets_ec_ghz": deepcopy(physical["loaded_ec_ghz"]),
        "idle_frequencies_ghz": deepcopy(physical["bare_frequencies_ghz"]),
        "full_branch_budget": deepcopy(physical["budget"]),
        "provenance": "Calibrated tied-p integrated circuit with resonator links removed for the five-transmon robustness model.",
    }
    readouts = {
        pair: rail_readout(physical, template["readouts"][pair], pair)
        for pair in ("A", "B")
    }
    return {
        "schema": "coupler-fabrication-input-v1",
        "five_physical": five,
        "readouts": readouts,
        "nominal_readout_positions": {
            pair: list(map(float, readouts[pair]["coordinates"][:2]))
            for pair in ("A", "B")
        },
        "selection": deepcopy(gate["channel_selection"]),
        "off_ghz": float(cell["off_ghz"]),
        "gate_seed": {key: float(gate[key]) for key in ("fb_ghz", "fc_ghz", "time_ns")},
        "resonator_frequency_study": {
            "ranges_ghz": {"A": [5.8, 6.0], "B": [6.0, 6.2]},
            "impedance_ohm": 50.0,
        },
        "provenance": {
            "template": str(Path(template_path).resolve()),
            "idle_calibration": str(Path(idle_path).resolve()),
            "gate": str(Path(gate_path).resolve()),
            "scope": "Frozen tied-p hardware; no fabrication-time capacitance compensation.",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", required=True)
    parser.add_argument("--idle", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = package(args.template, args.idle, args.gate)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
