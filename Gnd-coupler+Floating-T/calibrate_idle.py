"""Compensate integrated idle dressing with individual rail EJs, then re-null C.

All geometry, loaded ECs and charge coefficients are frozen. The rail controls
are bare f01 in GHz, converted to EJ for each evaluation. Optional case bounds
act on the individual bare frequencies and their mean. Existing
readout H/chi/overlap/dispersivity thresholds certify near-resonant operation.
This does not redefine OFF or impose equality of effective diagonal terms.
"""
import argparse
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares, brentq, minimize

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from integrated_readout_range import frozen_model, constraint_values
from seven_readout import SevenReadout
from floating_coupler.design import ej_for_frequency
from floating_coupler.model import FULL, local_spectrum
from floating_coupler.channel_policy import off_target_definition

SEARCH = dict(local_levels=6, pair_states=10, coupler_levels=4, ncut=25)
AUDIT = dict(local_levels=6, pair_states=12, coupler_levels=5, ncut=35)


def retune_off(exchange,seed,allowed):
    """Try the local branch, then the full authorized interval before failure."""
    low,high=map(float,allowed)
    if not np.isfinite([low,high,seed]).all() or not 0<low<high:
        raise ValueError('OFF interval must be finite, positive and increasing')
    center=float(np.clip(seed,low,high))
    local=(max(low,center-.15),min(high,center+.15))
    if exchange(local[0])*exchange(local[1])<0:
        return brentq(exchange,*local,xtol=1e-9),dict(scope='local',bracket=list(local))
    grid=np.linspace(low,high,17);values=[exchange(float(f)) for f in grid]
    roots=[]
    for a,b,ga,gb in zip(grid[:-1],grid[1:],values[:-1],values[1:]):
        if ga*gb<0:roots.append(brentq(exchange,float(a),float(b),xtol=1e-9))
    if not roots:
        from floating_coupler.off_search import exchange_roots
        roots=exchange_roots(exchange,grid,tolerance=1e-6)
    if not roots:raise ValueError('No physical OFF root in the full authorized interval after idle calibration')
    return min(roots,key=lambda f:abs(f-seed)),dict(scope='full_authorized_interval',
               grid=[[float(f),float(g)] for f,g in zip(grid,values)],roots=roots)


def bare_frequency_window(case):
    """Return the optional interval for the mean of the two bare frequencies."""
    half_width = case.get('bare_common_half_window_ghz')
    if half_width is None:
        return None
    center = case['bare_frequency_guide_ghz']
    if not np.isfinite([half_width, center]).all() or half_width <= 0:
        raise ValueError('The bare common-frequency half-window must be positive and finite')
    return center - half_width, center + half_width


def requested_rail_bounds(case):
    supplied = case.get('readout_recalibration_bare_bounds_ghz')
    if supplied is None:
        return None
    limits = np.asarray(supplied, dtype=float)
    if (limits.shape != (2, 2) or not np.isfinite(limits).all()
            or np.any(limits[:, 0] <= 0) or np.any(limits[:, 0] >= limits[:, 1])):
        raise ValueError('Supply two positive finite increasing bare f01 intervals in rail order')
    return limits


def rail_bare_bounds(lower, upper, case):
    """Intersect optional bare bounds with EJ-derived limits."""
    low, high = np.asarray(lower), np.asarray(upper)
    limits = requested_rail_bounds(case)
    if limits is not None:
        low = np.maximum(low, limits[:, 0])
        high = np.minimum(high, limits[:, 1])
    if np.any(low >= high):
        raise ValueError('No readout recalibration interval overlaps the allowed EJ bounds')
    window = bare_frequency_window(case)
    if window is not None and (np.mean(low) > window[1] or np.mean(high) < window[0]):
        raise ValueError('The requested bare common-frequency window does not intersect the individual tuning bounds')
    return low, high


def bare_frequency_slacks(case, bare_frequencies):
    """Return MHz room to the supplied bare-frequency bounds."""
    frequencies = np.asarray(bare_frequencies)
    limits = requested_rail_bounds(case)
    slacks = (np.minimum(frequencies - limits[:, 0], limits[:, 1] - frequencies)
              if limits is not None else [])
    window = bare_frequency_window(case)
    if window is not None:
        mean = np.mean(frequencies)
        slacks = np.r_[slacks, min(mean - window[0], window[1] - mean)]
    return 1000 * np.asarray(slacks)


def readout_slacks(rows, model, pair, case, bare_frequencies):
    """Check readout physics and the optional control windows at shared OFF."""
    return np.r_[constraint_values(rows, model, pair, case),
                 bare_frequency_slacks(case, bare_frequencies)]


def calibrate(cell, cases, output, cycles=3):
    began = time.perf_counter()
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    original = deepcopy(cell)
    cell = deepcopy(cell)
    base = frozen_model(cell['physical'])
    fc = cell['off_ghz']
    frequencies = np.array([cell['physical']['bare_frequencies_ghz'][n] for n in FULL])
    history = []

    def model_at(fs):
        return replace(base, ej=np.array([ej_for_frequency(float(f), float(e), 35)
                                         for f, e in zip(fs, base.ec)]))

    rail_indices = {'A': [0, 1], 'B': [3, 4]}
    limits = {}
    for pair, idx in rail_indices.items():
        ej_lower = [local_spectrum(45.00001*base.ec[i], base.ec[i], base.basis)[0][1] for i in idx]
        ej_upper = [local_spectrum(24.99999, base.ec[i], base.basis)[0][1] for i in idx]
        limits[pair] = rail_bare_bounds(ej_lower, ej_upper, cases[pair])
    for cycle in range(cycles):
        basis = SEARCH if cycle == 0 else AUDIT
        pair_results = {}
        for pair, idx in rail_indices.items():
            target = cases[pair]['bare_frequency_guide_ghz']
            count = 0
            evaluated = {}

            @lru_cache(maxsize=64)
            def at(key):
                nonlocal count
                fs = frequencies.copy()
                fs[idx] = key
                model = model_at(fs)
                system = SevenReadout(model, cell['physical'], fc, basis=basis).solve()
                rows = system.readout(pair)
                count += 1
                physics = constraint_values(rows, model, pair, cases[pair])
                windows = bare_frequency_slacks(cases[pair], key)
                evaluated[key] = float(min(np.r_[physics, windows]))
                return rows, physics, windows

            def at_slacks(fs, margin=0.):
                _, physics, windows = at(tuple(map(float, fs)))
                # The feasibility buffer belongs to the readout metrics.
                # Applying it to a narrow tuning window can erase the window.
                return np.r_[physics - margin, windows]

            def residual(fs):
                rows, _, _ = at(tuple(map(float, fs)))
                mean = np.mean([r['operating_frequency_ghz'] for r in rows])
                chi = np.mean([(r['chi_p_ghz']-r['chi_m_ghz']) /
                               max(abs((r['chi_p_ghz']+r['chi_m_ghz'])/2), 1e-9)
                               for r in rows])
                return [(mean-target)*100, chi]

            lower, upper = limits[pair]
            inset = np.minimum(1e-6, (upper-lower)/4)
            start = np.clip(frequencies[idx], lower+inset, upper-inset)
            initial_rows, _, _ = at(tuple(map(float, start)))
            if (max(r['ratio'] for r in initial_rows) < .01 and
                    abs(np.mean([r['operating_frequency_ghz'] for r in initial_rows])-target) < .001):
                fit = SimpleNamespace(x=start, success=True)
            else:
                fit = least_squares(residual, start, bounds=(lower, upper),
                                    diff_step=2e-6, max_nfev=12, xtol=1e-8,
                                    ftol=1e-6, gtol=1e-6, x_scale=.02)
            constraints = at_slacks(fit.x)
            if min(constraints) < 0:
                # Exact mean/chi equality is only a calibration seed. Existing
                # readout feasibility takes precedence; choose the closest
                # feasible dressed operating mean and report its displacement.
                class FeasibleIdle(Exception):
                    def __init__(self, fs): self.fs = np.array(fs)
                def stop_when_feasible(fs):
                    if min(at_slacks(fs, margin=.001)) >= 0.:
                        raise FeasibleIdle(fs)
                try:
                    fit = minimize(lambda fs: residual(fs)[0]**2+.01*residual(fs)[1]**2,
                                   fit.x, method='SLSQP', bounds=list(zip(lower, upper)),
                                   constraints=[dict(type='ineq', fun=lambda fs: at_slacks(fs, margin=.002))],
                                   callback=stop_when_feasible,
                                   options=dict(maxiter=15, ftol=1e-6, eps=2e-6))
                except FeasibleIdle as stop:
                    fit = SimpleNamespace(x=stop.fs, success=True)
                constraints = at_slacks(fit.x)
            # A failed final iterate must not discard a better evaluated bias.
            best_key = max(evaluated, key=evaluated.get)
            if evaluated[best_key] > float(min(constraints)):
                fit = SimpleNamespace(x=np.array(best_key), success=evaluated[best_key]>=0)
                constraints = at_slacks(best_key)
            rows, _, _ = at(tuple(map(float, fit.x)))
            frequencies[idx] = fit.x
            pair_results[pair] = dict(bare_frequencies_ghz=fit.x.tolist(),
                                     target_dressed_mean_ghz=target, rows=rows,
                                     minimum_constraint_slack=float(min(constraints)),
                                     optimizer_success=bool(fit.success), evaluations=count)
            print('IDLE', cycle, pair, json.dumps(pair_results[pair]), flush=True)

        model = model_at(frequencies)
        @lru_cache(maxsize=128)
        def exchange(f):
            return SevenReadout(model, cell['physical'], float(f), basis=basis,
                                off_only=True).solve().physical_off_detail()['physical_exchange']['g_mhz']
        request = cell.get('request', {})
        off_lower = request.get('on_lower_exclusive_ghz', 7.)+1e-5
        off_upper = request.get('off_upper_exclusive_ghz', 10.)-1e-5
        (folder/f'cycle-{cycle}-rail-calibration.json').write_text(json.dumps(pair_results,indent=2))
        fc,off_search = retune_off(exchange,fc,(off_lower,off_upper))
        system = SevenReadout(model, cell['physical'], fc, basis=basis).solve()
        checked = {}
        for pair, idx in rail_indices.items():
            rows = system.readout(pair)
            slacks = readout_slacks(rows, model, pair, cases[pair], frequencies[idx])
            checked[pair] = dict(rows=rows, minimum_constraint_slack=float(min(slacks)))
            if len(windows := bare_frequency_slacks(cases[pair], frequencies[idx])):
                checked[pair]['bare_frequency_window_slacks_mhz'] = windows.tolist()
        history.append(dict(cycle=cycle, basis=basis, before_off_retune=pair_results,
                            off_search=off_search,
                            off_ghz=fc, joint_readout=checked,
                            physical_exchange=system.physical_off_detail()['physical_exchange']))
        (folder/'progress.json').write_text(json.dumps(history, indent=2))
        print('JOINT', cycle, fc, {p: checked[p]['minimum_constraint_slack'] for p in checked}, flush=True)
        if cycle > 0 and all(v['minimum_constraint_slack'] >= 0 for v in checked.values()):
            break

    for n, f in zip(FULL, frequencies):
        cell['physical']['bare_frequencies_ghz'][n] = float(f)
    cell['physical']['bare_frequencies_ghz']['C'] = fc
    cell['off_ghz'] = fc
    cell['off_ej_ghz'] = ej_for_frequency(fc, base.ec[2], 35)
    cell['off_definition'] = off_target_definition('seven')
    # Downstream static gates must keep the newly calibrated stationary rail,
    # rather than silently restoring the original pre-dressing bare settings.
    cell.setdefault('request', {})['idle_bare_frequencies_ghz'] = deepcopy(
        cell['physical']['bare_frequencies_ghz'])
    cell['idle_calibration'] = dict(policy='individual_EJ_dressed_readout_idle_v1',
                                    geometry_and_loaded_EC_frozen=True,
                                    target_guides_ghz={p:cases[p]['bare_frequency_guide_ghz'] for p in ('A','B')},
                                    original_bare_frequencies_ghz=original['physical']['bare_frequencies_ghz'])
    result = dict(original_idle_frequencies_ghz=original['physical']['bare_frequencies_ghz'],
                  calibrated_cell=cell, history=history,
                  nominal_readout_passed=all(v['minimum_constraint_slack'] >= 0 for v in checked.values()),
                  basis=basis, seconds=time.perf_counter()-began,
                  scope='Fixed capacitors, loaded ECs and resonator L; individual rail EJs and C OFF EJ only. Sign-neighborhood certification and residual convergence are separate checks.')
    if any(requested_rail_bounds(case) is not None or bare_frequency_window(case) is not None
           for case in cases.values()):
        result['readout_recalibration_bounds'] = {
            pair: dict(per_transmon_bare_f01_ghz=np.column_stack(limits[pair]).tolist(),
                       bare_common_f01_ghz=bare_frequency_window(cases[pair]))
            for pair in rail_indices
        }
    (folder/'result.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell', required=True)
    parser.add_argument('--readout-A', required=True)
    parser.add_argument('--readout-B', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cases = {p: json.loads(Path(getattr(args, 'readout_'+p)).read_text())['case'] for p in ['A', 'B']}
    calibrate(json.loads(Path(args.cell).read_text()), cases, args.output)
