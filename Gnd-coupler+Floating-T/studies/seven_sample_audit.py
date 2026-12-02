"""Paired seven-mode audit of saved fabrication samples."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from final_seven_validation import AUDIT, Gate, off, gate, write
from floating_coupler.fabrication import varied_parts
from floating_coupler.mixed_electrostatics import mixed_circuit
from scipy.constants import elementary_charge, h, hbar
import numpy as np


def load(path):
    return json.loads(Path(path).read_text())


def build_sample_cell(cell, sample, off_ceiling, nominal_resonators=False):
    physical = varied_parts(cell["physical"], sample["errors"])
    if nominal_resonators:
        caps = physical["resonator_self_capacitances_ff"]
        inductances = physical["resonator_inductances_nh"]
    else:
        frequencies = sample["resonator_frequencies_ghz"]
        caps = {f"r{rail}": 1e6 / (2*np.pi*f*50) for rail, f in frequencies.items()}
        inductances = {f"r{rail}": 50 / (2*np.pi*f) for rail, f in frequencies.items()}
    circuit = mixed_circuit(
        physical["pad_pairs"], physical["ground_capacitances_ff"],
        physical["pad_mutual_capacitances_ff"], physical["physical_links"],
        resonator_caps_ff=caps,
    )
    inverse = circuit["K"]
    resonators = {}
    for index, name in enumerate(caps, 5):
        effective_cap = 1e-15 / inverse[index, index]
        omega = 1 / np.sqrt(inductances[name]*1e-9*effective_cap)
        charge = np.sqrt(hbar*effective_cap*omega/2)
        resonators[name] = dict(
            fr_ghz=omega/(2*np.pi*1e9), q_zpf_coulomb=charge,
            gamma_ghz_per_n=(2*elementary_charge*charge/h*1e6*inverse[:5,index]).tolist(),
        )
    idle = sample["five_physical_summary"]["bare_idle_frequencies_ghz"]
    physical.update(
        K_per_ff=inverse.tolist(),
        loaded_ec_ghz=dict(zip(physical["pad_pairs"], circuit["loaded_ec_ghz"].tolist())),
        bare_frequencies_ghz=idle, resonator_parameters=resonators,
        resonator_self_capacitances_ff=caps, resonator_inductances_nh=inductances,
    )
    cell.update(physical=physical, off_ghz=sample.get("off", {}).get("fc_ghz") or cell["off_ghz"],
                off_bracket_ghz=[7.0001, off_ceiling - 0.0001])
    cell["request"]["idle_bare_frequencies_ghz"] = idle
    cell["request"]["off_upper_exclusive_ghz"] = off_ceiling
    return cell


def audit(cell, sample, folder):
    point = sample["gate"]["best"]
    cell = build_sample_cell(cell, sample, 11.0)
    folder.mkdir(parents=True, exist_ok=True)
    write(folder/"cell.json", cell)
    write(folder/"original.json", sample)
    result = off(cell, folder)
    cell["off_ghz"] = result["off_ghz"]
    frozen = Gate(cell, AUDIT).at(point["fc_ghz"], point["fb_ghz"], point["time_ns"])
    write(folder/"gate-fixed-controls.json", frozen)
    gate(cell, folder, sample["gate"])


if __name__ == "__main__":
    template, output, *samples = sys.argv[1:]
    for path in samples:
        sample = load(path)
        folder = Path(output) / str(sample["id"])
        print("AUDIT_START", sample["id"], flush=True)
        try:
            audit(load(template)["calibrated_cell"], sample, folder)
        except (ValueError, RuntimeError, KeyError) as error:
            folder.mkdir(parents=True, exist_ok=True)
            write(folder/"error.json", {"error": repr(error)})
            print("AUDIT_ERROR", sample["id"], repr(error), flush=True)
