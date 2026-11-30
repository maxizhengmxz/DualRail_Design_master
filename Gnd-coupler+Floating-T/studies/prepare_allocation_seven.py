"""Prepare a fresh seven-mode validation cell from a capacitance allocation."""
import argparse
import json
from copy import deepcopy
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocation", required=True)
    parser.add_argument("--self-fraction", type=float, required=True)
    parser.add_argument("--template-cell", required=True)
    parser.add_argument("--five-off", required=True)
    parser.add_argument("--off-upper-exclusive-ghz", type=float, required=True)
    parser.add_argument("--coupler-own-minimum", type=float, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    allocation = json.loads(Path(args.allocation).read_text())
    key = str(float(args.self_fraction))
    physical = deepcopy(allocation["solutions"][key]["physical"])
    template_record = json.loads(Path(args.template_cell).read_text())
    template = template_record.get("calibrated_cell", template_record)
    five_off = json.loads(Path(args.five_off).read_text())

    cell = deepcopy(template)
    cell["physical"] = physical
    tied_record = next(row for row in five_off["records"] if row["label"] == key)
    cell["off_ghz"] = float(tied_record["audit"]["recalibrated"]["fc_ghz"])
    # This field is only provenance for the seed.  The seven-mode OFF stage
    # recomputes its own coupler EJ from the newly located root.
    cell["off_ej_ghz"] = None
    request = cell["request"]
    request["case_id"] = "tied-p010-own50-off10p1-validation-20261123"
    request["loaded_ec_ghz"] = deepcopy(physical["loaded_ec_ghz"])
    request["idle_bare_frequencies_ghz"] = deepcopy(physical["bare_frequencies_ghz"])
    request["off_upper_exclusive_ghz"] = args.off_upper_exclusive_ghz
    request["off_bracket_ghz"] = [
        max(float(request["on_lower_exclusive_ghz"]) + 0.001, 7.001),
        args.off_upper_exclusive_ghz - 0.0001,
    ]
    request["coupler_loading_max"] = 1.0 - args.coupler_own_minimum
    request["tied_p_allocation"] = {
        "source": str(Path(args.allocation).resolve()),
        "self_fraction": args.self_fraction,
        "coupler_own_minimum": args.coupler_own_minimum,
        "authorized_off_upper_exclusive_ghz": args.off_upper_exclusive_ghz,
    }
    cell["off_bracket_ghz"] = deepcopy(request["off_bracket_ghz"])
    cell["scope"] = (
        "Fresh validation cell for the tied-p allocation. Physical geometry is frozen; "
        "the only authorized acceptance changes are the recorded coupler-own and OFF ceilings."
    )
    cell.pop("A_at_reference_EJs", None)
    cell.pop("B_at_reference_EJs", None)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(cell, indent=2) + "\n")


if __name__ == "__main__":
    main()
