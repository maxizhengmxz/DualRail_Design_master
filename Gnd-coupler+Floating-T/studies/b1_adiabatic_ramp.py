"""Design and audit a smooth single-transmon ramp on either isolated rail."""

# Inputs are a ranked geometry, candidate index, rail, and bare endpoint frequency.
# All Hamiltonians represent H/h in GHz, so evolution in ns includes a factor 2*pi.
# summary.json contains the shape parameters reused by a2_only_pulse.py.
# trajectory.csv records one audited edge of the isolated pair.
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.optimize import brentq

WORKFLOW = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORKFLOW), str(WORKFLOW.parent)]

from floating_coupler.design import ej_for_frequency


def load_pair(path, candidate_index, rail):
    rows = json.loads(path.read_text(encoding="utf-8"))
    candidate = next(row for row in rows if row["index"] == candidate_index)
    physical = candidate["item"]["candidate"]["physical"]
    names = ("A2", "A1") if rail == "A" else ("B1", "B2")
    # The stage saved the effective charging parameters after compensation.
    # Its reported capacitor groups are diagnostics, not the Hamiltonian input.
    ec = [physical["rail_link_budget"][name]["loaded_ec_ghz"] for name in names]
    j = physical["pair_charge_coefficients_ghz"][0 if rail == "A" else 1]
    idle = [physical["idle_frequencies_ghz"][name] for name in names]
    return names, ec, float(j), idle


def transmon(ej, ec, ncut, levels):
    """Fixed local cosine and charge matrices about a reference EJ."""
    n = np.arange(-ncut, ncut + 1, dtype=float)
    energies, vectors = eigh_tridiagonal(
        4 * ec * n**2,
        np.full(2 * ncut, -ej / 2),
        select="i",
        select_range=(0, levels - 1),
    )
    cos = (vectors[:-1].T @ vectors[1:] + vectors[1:].T @ vectors[:-1]) / 2
    charge = vectors.T @ (n[:, None] * vectors)
    return energies - energies[0], charge, cos


def odd_hamiltonian(ec, j, ej_idle, ej_on, levels, ncut):
    # The first transmon moves and the second stays at idle. In this zero-offset
    # charge model the interaction n1*n2 preserves joint parity. Both logical
    # branches lie in the odd sector, including their higher-level admixtures.
    e1, q1, c1 = transmon((ej_idle[0] + ej_on) / 2, ec[0], ncut, levels)
    e2, q2, _ = transmon(ej_idle[1], ec[1], ncut, levels)
    h = np.diag(np.add.outer(e1, e2).ravel()) + j * np.kron(q1, q2)
    # The path coordinate increases in either chirp direction.
    dx = np.sign(ej_idle[0] - ej_on) * np.kron(c1, np.eye(levels))
    odd = np.flatnonzero(np.indices((levels, levels)).sum(axis=0).ravel() % 2)
    h, dx = h[np.ix_(odd, odd)], dx[np.ix_(odd, odd)]
    return h - abs(ej_idle[0] - ej_on) * dx / 2, dx


def spectral_path(h, dx, extent):
    x = np.linspace(0, extent, 1501)
    energies, vectors = np.linalg.eigh(h[None] + x[:, None, None] * dx)
    gap = energies[:, 1] - energies[:, 0]
    # Twice the derivative coupling is the local Bloch-axis rotation per GHz EJ.
    matrix_element = np.einsum("ni,ij,nj->n", vectors[:, :, 0], dx, vectors[:, :, 1])
    theta = cumulative_simpson(2 * abs(matrix_element) / gap, x=x, initial=0)
    return (
        theta[-1],
        PchipInterpolator(theta, x),
        PchipInterpolator(theta, 2 * np.pi * gap),
        float(np.min(energies[:, 2] - energies[:, 1])),
    )


def boundary(shape_coordinate, phase_length):
    """Quintic turn-on of the transverse Bloch component in accumulated phase."""
    s = shape_coordinate
    value = s**3 * (10 + s * (-15 + 6 * s))
    first = 30 * s**2 * (1 - s)**2 / phase_length
    second = 60 * s * (1 - s) * (1 - 2 * s) / phase_length**2
    return value, first, second


def schedule(path, transverse, phase_length):
    """Inverse-engineer smooth boundaries around a constant local adiabatic rate.

    In the instantaneous two-state frame, write the unit Bloch vector as
    (-w', -w, z), z=sqrt(1-w**2-w'**2), with primes in u=integral(2*pi*gap dt).
    Then dtheta/du=(w+w'')/z. Shaping w to zero at both endpoints yields a
    monotone frequency edge with zero endpoint slew and zero two-state endpoint
    error. The full odd-parity pair propagation validates the approximation.
    """
    angle, x_for_theta, omega, _ = path
    scale = np.linspace(0, 1, 1201)
    value, first, second = boundary(scale, phase_length)
    z = np.sqrt(1 - transverse**2 * (value**2 + first**2))
    velocity = transverse * (value + second) / z
    if np.min(velocity) < -1e-12:
        raise ValueError("Boundary shape reverses the tuning")
    theta_start = cumulative_simpson(velocity, x=scale * phase_length, initial=0)
    cruise_rate = transverse / np.sqrt(1 - transverse**2)
    cruise_length = (angle - 2 * theta_start[-1]) / cruise_rate
    if cruise_length <= 0:
        raise ValueError("The requested sweep is too short for this boundary shape")
    u = np.r_[scale * phase_length,
              phase_length + np.linspace(0, cruise_length, 2001)[1:],
              phase_length + cruise_length + scale[1:] * phase_length]
    theta = np.r_[theta_start,
                  theta_start[-1] + cruise_rate * np.linspace(0, cruise_length, 2001)[1:],
                  angle - theta_start[-2::-1]]
    time = cumulative_simpson(1 / omega(theta), x=u, initial=0)
    x = x_for_theta(theta)
    slope = x_for_theta.derivative()(theta) * omega(theta)
    slope *= np.r_[velocity, np.full(2000, cruise_rate), velocity[-2::-1]]
    return time, x, slope


def simulate(h, dx, time, x, slope, rtol, sample_step):
    control = CubicHermiteSpline(time, x, slope)
    e0, v0 = eigh(h, subset_by_index=(0, 1))
    # Remove a scalar global phase for a better-conditioned integration.
    identity = np.eye(len(h))
    h = h - np.mean(e0) * identity
    dx = dx - np.trace(v0.T @ dx @ v0) * identity / 2
    initial = v0.astype(complex)

    def rhs(t, y):
        return (-2j * np.pi * ((h + control(t) * dx) @ y.reshape(initial.shape))).ravel()

    times = np.linspace(0, time[-1], int(np.ceil(time[-1] / sample_step)) + 1)
    result = solve_ivp(
        rhs, (0, time[-1]), initial.ravel(), method="DOP853",
        t_eval=times, rtol=rtol, atol=rtol / 30, max_step=0.15,
    )
    if not result.success:
        raise RuntimeError(result.message)
    positions = control(times)
    evals, evecs = np.linalg.eigh(h[None] + positions[:, None, None] * dx)
    evolved = result.y.T.reshape(-1, len(h), 2)
    amplitude = np.einsum("nji,njk->nik", evecs, evolved)
    p = abs(amplitude)**2
    # Sum undesired populations directly, including all higher odd states.
    errors = np.column_stack((p[:, 1:, 0].sum(axis=1), p[:, [0, *range(2, len(h))], 1].sum(axis=1)))
    return times, positions, evals[:, 1] - evals[:, 0], errors, abs(p.sum(axis=1) - 1).max()


def bare_frequency(ej, ec, ncut):
    n = np.arange(-ncut, ncut + 1)
    levels = eigh_tridiagonal(
        4 * ec * n**2, np.full(2 * ncut, -ej / 2),
        eigvals_only=True, select="i", select_range=(0, 1),
    )
    return levels[1] - levels[0]


def run(args):
    names, ec, j, idle = load_pair(args.design, args.candidate_index, args.rail)
    moved, fixed = (name.lower() for name in names)
    endpoint = args.endpoint_ghz
    if not np.isfinite(endpoint) or endpoint <= 0 or endpoint == idle[0] or not 0 < args.error < 1e-2:
        raise ValueError("Supply a positive endpoint distinct from idle and 0 < error < 0.01")
    ej_idle = [ej_for_frequency(f, charge, 35) for f, charge in zip(idle, ec, strict=True)]
    ej_on = ej_for_frequency(endpoint, ec[0], 35)
    direction = np.sign(ej_on - ej_idle[0])
    extent = abs(ej_on - ej_idle[0])
    # Use four local levels to design the shape, seven to calibrate its speed,
    # then eight to check it independently on a finer time grid. The error
    # budget applies to each initial eigenstate throughout the sampled ramp.
    coarse = odd_hamiltonian(ec, j, ej_idle, ej_on, 4, 35)
    path = spectral_path(*coarse, extent)
    full = odd_hamiltonian(ec, j, ej_idle, ej_on, 7, 40)
    limit = 2 * np.sqrt(args.error * (1 - args.error))

    # Pick the fastest boundary length in the reduced two-state model. Account
    # for both transverse components when enforcing the probability constraint.
    s = np.linspace(0, 1, 4001)
    options = []
    for length in np.linspace(2, 6, 81):
        value, first, second = boundary(s, length)
        if np.min(value + second) < -1e-12:
            continue
        scale = limit / np.sqrt(np.max(value**2 + first**2))
        time, _, _ = schedule(path, scale, length)
        options.append((time[-1], scale, float(length)))
    _, scale, phase_length = min(options)

    # Locate the threshold in the full pair and hold a small margin in the export.
    def measure(multiplier):
        return simulate(*full, *schedule(path, scale * multiplier, phase_length), 2e-9, 0.025)[3].max()

    multiplier = brentq(lambda value: measure(value) / args.error - 0.995, 0.94, 1.04, xtol=6e-5)
    time, x, slope = schedule(path, scale * multiplier, phase_length)
    audit = odd_hamiltonian(ec, j, ej_idle, ej_on, 8, 45)
    t, x_at_t, gap, errors, drift = simulate(*audit, time, x, slope, 3e-11, 0.01)
    if errors.max() >= args.error or drift > 1e-7:
        raise RuntimeError("Independent higher-basis audit did not pass")

    # The projected Bloch azimuth can lag the control axis by at most alpha.
    # Its speed is <= omega*tan(alpha). Use the larger gap allowed at that lag.
    angle, _, omega, spectator_gap = spectral_path(*audit, extent)
    alpha = 2 * np.arcsin(np.sqrt(args.error))
    phi = np.linspace(0, angle - alpha, 4001)
    floor = np.trapezoid(1 / omega(phi + alpha), x=phi) / np.tan(alpha)

    ej_grid = ej_idle[0] + direction * x_at_t
    frequencies = np.array([bare_frequency(ej, ec[0], 45) for ej in ej_grid])
    # Report speed along the tuning direction in MHz/ns. A downward sweep
    # therefore also has positive tabulated slew.
    slew = direction * np.gradient(frequencies, t, edge_order=2) * 1000
    slew[[0, -1]] = 0.0  # Exact zero slopes of the Hermite control.
    if np.any(direction * np.diff(frequencies) <= 0):
        raise RuntimeError("Exported ramp does not tune monotonically")
    summary = dict(
        duration_ns=float(time[-1]), rail=args.rail, moved_transmon=names[0],
        fixed_transmon=names[1],
        candidate_index=args.candidate_index, design_source=str(args.design),
        phase_boundary_length=phase_length, transverse_amplitude=scale * multiplier,
        splitting_mhz=(gap[[0, -1]] * 1000).tolist(),
        worst_error_by_input=errors.max(axis=0).tolist(), final_error_by_input=errors[-1].tolist(),
        maximum_slew_mhz_per_ns=float(slew.max()), two_state_lower_bound_ns=float(floor),
        min_higher_odd_gap_ghz=spectator_gap, norm_drift=float(drift),
    )
    summary.update({
        f"{moved}_idle_ghz": idle[0], f"{fixed}_fixed_ghz": idle[1],
        f"{moved}_on_ghz": endpoint, f"{args.rail.lower()}_ec_ghz": ec,
        f"{args.rail.lower()}1_{args.rail.lower()}2_charge_coefficient_ghz": j,
    })
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output / "trajectory.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        slew_direction = "upward" if direction > 0 else "downward"
        writer.writerow(["time_ns", f"{moved}_bare_ghz", f"{moved}_ej_ghz", "splitting_mhz",
                         f"{moved}_{slew_direction}_slew_mhz_per_ns", "error_input_0", "error_input_1"])
        writer.writerows(zip(t, frequencies, ej_grid, gap * 1000, slew, *errors.T, strict=True))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True, help="Saved ranked geometry JSON")
    parser.add_argument("--candidate-index", type=int, required=True, help="Zero-based design index")
    parser.add_argument("--rail", choices=("A", "B"), default="B",
                        help="Tune A2 with A1 fixed or B1 with B2 fixed")
    parser.add_argument("--endpoint-ghz", "--b1-on-ghz", type=float, required=True,
                        help="Bare frequency of the tuned transmon at the end of the edge")
    parser.add_argument("--error", type=float, default=1e-4, help="Maximum nonadiabatic population along the edge")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
