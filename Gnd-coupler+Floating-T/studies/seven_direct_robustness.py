"""Verify saved capacitor perturbations directly in the seven-mode model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from copy import deepcopy
import os
from math import pi

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from seven_sample_audit import build_sample_cell, load, write
from calibrate_idle import calibrate
from final_seven_validation import AUDIT, Gate, gate_precision_audit
from floating_coupler.precision import GATE_PHASE_TOL
from floating_coupler.fabrication import passes_gate_fidelity
from scipy.optimize import brentq
from numpy import linspace


def gate_accepted(point):
    return (
        abs(point["phase_error_rad"]) <= GATE_PHASE_TOL
        and passes_gate_fidelity(point)
        and point["minimum_dressed_reference_overlap"] >= .8
        and min(point["return_by_input"]) > .5
        and point["actual_bias_score_diagnostics"]["maximum_logical_ratio"] < .2
    )


def verify(task):
    path, output, template, cases, nominal, *saved_idle = task
    folder = output / path.stem
    sample = load(path)
    cell = build_sample_cell(
        deepcopy(template),
        dict(errors=sample["errors"], five_physical_summary={
            "bare_idle_frequencies_ghz": deepcopy(template["physical"]["bare_frequencies_ghz"]),
        }),
        template["request"]["off_upper_exclusive_ghz"],
        nominal_resonators=True,
    )
    write(folder / "cell.json", cell)
    write(folder / "original.json", sample)
    stage = "idle"
    try:
        idle = load(saved_idle[0]) if saved_idle else calibrate(cell, cases, folder / "idle")
        if saved_idle:
            write(folder / "idle/result.json", idle)
        stage = "gate"
        cell = idle["calibrated_cell"]
        fc, fb, duration = (nominal[k] for k in ("fc_ghz", "fb_ghz", "time_ns"))
        if not cell["request"]["on_lower_exclusive_ghz"] < fc < cell["off_ghz"] - .001:
            raise ValueError("Nominal ON bias is outside the allowed interval")
        cal = Gate(cell, AUDIT)

        def phase(frequency):
            return cal.at(fc, frequency, duration)["phase_error_rad"]

        try:
            root = fb if abs(phase(fb)) <= GATE_PHASE_TOL else None
        except ValueError:
            root = None
        for delta in (.001, .002, .005, .01):
            if root is not None:
                break
            left, right = fb - delta, fb + delta
            try:
                a, b = phase(left), phase(right)
                if a*b <= 0 and abs(a-b) < pi:
                    root = brentq(phase, left, right, xtol=1e-11)
            except ValueError:
                continue
        best = cal.at(fc, root, duration) if root is not None else None
        for width, filename in ((.05, "wider-phase-search.json"),
                                (.10, "extended-phase-search.json")):
            if best is not None and gate_accepted(best):
                break
            probes = []
            roots = []
            for frequency in linspace(fb - width, fb + width, round(2 * width / .0025) + 1):
                frequency = float(frequency)
                try:
                    probes.append((frequency, phase(frequency)))
                except ValueError:
                    probes.append((frequency, None))
            for (left, a), (right, b) in zip(probes, probes[1:]):
                if a is None or b is None or a*b > 0 or abs(a-b) >= pi:
                    continue
                try:
                    candidate = brentq(phase, left, right, xtol=1e-11)
                    roots.append(cal.at(fc, candidate, duration))
                except ValueError:
                    continue
            write(folder / filename, dict(half_width_mhz=width * 1000, probes=probes, roots=roots))
            accepted = [point for point in roots if gate_accepted(point)]
            if accepted:
                best = max(accepted, key=lambda point: point["raw_cz_fidelity"])
            elif roots:
                best = max(roots + ([best] if best is not None else []),
                           key=lambda point: point["raw_cz_fidelity"])
        if best is None:
            raise ValueError("No phase root found within 100 MHz of nominal Rail B")
        gate_passed = gate_accepted(best)
        write(folder / "gate.json", dict(best=best, gate_passed=gate_passed))
        audit = gate_precision_audit(cell, best, [cal])
        write(folder / "result.json", dict(
            readout_passed=idle["nominal_readout_passed"], gate_passed=gate_passed,
            joint_passed=idle["nominal_readout_passed"] and gate_passed,
            numerical_precision_validation=audit,
        ))
    except (ValueError, RuntimeError, KeyError) as error:
        write(folder / "error.json", dict(stage=stage, error=repr(error)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "cell", "readout-A", "readout-B", "nominal-gate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--reuse-idle", action="store_true",
                        help="Reuse the idle_results paths explicitly provided in the selection")
    args = parser.parse_args()
    selection = load(args.selection)
    samples = [Path(path).resolve() for path in selection["samples"]]
    if not samples or len({path.stem for path in samples}) != len(samples):
        parser.error("Selection must contain nonempty, unique sample IDs")
    template = load(args.cell)
    cases = {rail: load(getattr(args, "readout_" + rail))["case"] for rail in "AB"}
    nominal = load(args.nominal_gate)["best"]
    args.output.mkdir(exist_ok=False, parents=True)
    write(args.output / "inputs.json", {key: str(value) for key, value in vars(args).items()})
    tasks = [(path, args.output, template, cases, nominal) for path in samples]
    if args.reuse_idle:
        idle_results = selection["idle_results"]
        tasks = [(*task, Path(idle_results[task[0].stem]).resolve()) for task in tasks]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(verify, tasks))


if __name__ == "__main__":
    main()
