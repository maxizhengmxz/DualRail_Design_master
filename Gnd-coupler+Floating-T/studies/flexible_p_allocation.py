"""Trial independent rail-p allocation with exact electrostatic matching.

All four rail self fractions are free and are softly attracted to one requested
target.  Seven charging diagonals and nine intended charge coefficients remain
hard equality constraints.  Loading limits and positive physical capacitors
also remain hard constraints.  This optional study does not certify OFF, gate,
readout or robustness performance.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "Gnd-coupler+Floating-T")]

from floating_coupler.mixed_electrostatics import mixed_budget
from studies.capacitance_allocation import normalize_nominal
from studies.capacitance_model import circuit, intended_pairs, self_fraction, synchronize_physical


RAILS = ("A1", "A2", "B1", "B2")


def allocate(source_record, target_p=0.1, starts=8, maxiter=2000,
             max_movement_fraction=None):
    if not 0 < target_p < 1:
        raise ValueError("target p must lie strictly between zero and one")
    if max_movement_fraction is not None and not 0 < max_movement_fraction < 1:
        raise ValueError("maximum movement fraction must lie between zero and one")
    began = time.perf_counter()
    nominal = normalize_nominal(source_record)
    original = nominal["physical"]
    reference = circuit(original)
    names = reference["modal_order"]
    index = {name: i for i, name in enumerate(names)}
    k0 = reference["K"]
    fixed_pairs = intended_pairs(original)
    pairs = [(i, i) for i in range(7)] + [
        (index[a], index[b]) for a, b in fixed_pairs
    ]
    ii, jj = np.asarray(pairs).T
    scales = np.abs(k0[ii, jj])

    parameters = []
    for name in RAILS:
        pads = original["pad_pairs"][name]
        values = [original["ground_capacitances_ff"][pad] for pad in pads]
        if not np.isclose(values[0], values[1], rtol=0, atol=1e-10):
            raise ValueError(f"{name} requires equal pad grounds")
        parameters.append(("ground", name, float(np.mean(values))))
    parameters.extend(
        ("self", name, float(value))
        for name, value in original["pad_mutual_capacitances_ff"].items()
    )
    parameters.extend(
        ("link", i, float(edge["capacitance_ff"]))
        for i, edge in enumerate(original["physical_links"])
    )
    parameters.extend(
        ("resonator", name, float(value))
        for name, value in original["resonator_self_capacitances_ff"].items()
    )
    base = np.asarray([row[2] for row in parameters])

    def physical_at(x):
        physical = deepcopy(original)
        values = base * np.exp(x)
        for (kind, key, _), value in zip(parameters, values, strict=True):
            if kind == "ground":
                for pad in physical["pad_pairs"][key]:
                    physical["ground_capacitances_ff"][pad] = float(value)
            elif kind == "self":
                physical["pad_mutual_capacitances_ff"][key] = float(value)
            elif kind == "link":
                physical["physical_links"][key]["capacitance_ff"] = float(value)
            else:
                physical["resonator_self_capacitances_ff"][key] = float(value)
        return physical

    @lru_cache(maxsize=256)
    def core_evaluate(key):
        x = np.asarray(key)
        physical = physical_at(x)
        value = circuit(physical)
        fractions = np.asarray([self_fraction(physical, name) for name in RAILS])
        return physical, value["K"], fractions

    @lru_cache(maxsize=64)
    def budget_at(key):
        physical = core_evaluate(key)[0]
        budget = mixed_budget(
            physical["pad_pairs"], physical["ground_capacitances_ff"],
            physical["pad_mutual_capacitances_ff"], physical["physical_links"],
            physical["physical_links"][:3],
            resonator_caps_ff=physical["resonator_self_capacitances_ff"],
        )
        return budget

    def equality(x):
        k = core_evaluate(tuple(x))[1]
        return (k[ii, jj] - k0[ii, jj]) / scales

    own_min = 1 - nominal["request"]["coupler_loading_max"]
    rail_max = nominal["request"]["rail_loading_per_coupler_max"]

    def guards(x):
        budget = budget_at(tuple(x))
        return np.asarray([
            budget["C"]["own_fraction"] - own_min,
            rail_max - budget["A2"]["specified_links_loading_fraction"],
            rail_max - budget["B1"]["specified_links_loading_fraction"],
        ])

    def objective(x):
        fractions = core_evaluate(tuple(x))[2]
        return float(np.sum((fractions - target_p) ** 2) + 1e-10 * (x @ x))

    if max_movement_fraction is None:
        bounds = [(np.log(1e-4 / value), np.log(1e5 / value)) for value in base]
    else:
        bounds = [
            (np.log(1-max_movement_fraction), np.log(1+max_movement_fraction))
            for _ in base
        ]
    rng = np.random.default_rng(1811 + int(round(1000 * target_p)))
    initial = [np.zeros(len(parameters))]
    initial.extend(rng.normal(0, 0.08, len(parameters)) for _ in range(starts - 1))
    attempts = []
    accepted = []
    for number, start in enumerate(initial):
        fit = minimize(
            objective, np.clip(start, *np.asarray(bounds).T), method="SLSQP",
            bounds=bounds,
            constraints=[
                {"type": "eq", "fun": equality},
                {"type": "ineq", "fun": guards},
            ],
            options={"maxiter": maxiter, "ftol": 1e-13, "disp": False},
        )
        physical, k, fractions = core_evaluate(tuple(fit.x))
        mismatch = float(np.max(np.abs((k[ii, jj] - k0[ii, jj]) / scales)))
        loaded_error_hz = float(np.max(np.abs(np.diag(k)[:5] / np.diag(k0)[:5] - 1)
                                             * np.asarray(list(original["loaded_ec_ghz"].values()))
                                             * 1e9))
        guard = guards(fit.x)
        valid = bool(mismatch <= 1e-8 and loaded_error_hz <= 1 and min(guard) >= -1e-8)
        row = {
            "start": number, "optimizer_success": bool(fit.success),
            "optimizer_message": str(fit.message), "evaluations": int(fit.nfev),
            "objective": objective(fit.x), "maximum_relative_constraint_error": mismatch,
            "maximum_loaded_ec_error_hz": loaded_error_hz,
            "minimum_loading_slack": float(min(guard)),
            "achieved_p": dict(zip(RAILS, map(float, fractions))), "valid": valid,
        }
        attempts.append(row)
        if valid:
            accepted.append((objective(fit.x), float(np.max(np.abs(fit.x))), fit.x.copy(), row))

    result = {
        "schema": "independent-soft-p-allocation-v1", "target_p": float(target_p),
        "p_policy": "four independent rail p values; squared distance to target minimized",
        "maximum_capacitor_movement_fraction": max_movement_fraction,
        "fixed_pairs": [list(pair) for pair in fixed_pairs], "attempts": attempts,
        "accepted": bool(accepted), "seconds": float(time.perf_counter() - began),
        "scope": "Electrostatic allocation only; OFF, gate and readout require fresh validation.",
    }
    if accepted:
        _, _, x, row = min(accepted, key=lambda item: item[:2])
        physical = synchronize_physical(physical_at(x))
        result.update(
            selected=row, physical=physical,
            capacitor_log_movement=dict(
                (f"{kind}:{key}", float(value))
                for (kind, key, _), value in zip(parameters, x, strict=True)
            ),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-p", type=float, default=0.1)
    parser.add_argument("--starts", type=int, default=8)
    parser.add_argument("--maxiter", type=int, default=2000)
    parser.add_argument("--max-movement-fraction", type=float)
    args = parser.parse_args()
    if args.starts < 1:raise ValueError("starts must be positive")
    result = allocate(json.loads(args.input.read_text()), args.target_p, args.starts, args.maxiter,
                      args.max_movement_fraction)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result.get(key) for key in ("accepted", "target_p", "selected", "seconds")}, indent=2))


if __name__ == "__main__":
    main()
