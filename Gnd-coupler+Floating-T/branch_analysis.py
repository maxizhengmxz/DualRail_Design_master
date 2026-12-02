"""Opt-in static CZ branch search on a frozen five-transmon circuit."""

import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == '__main__':
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import brentq

from core.cz_channel_policy import selection_from_request, require_same_channel
from core.transmon import Basis
from floating_coupler.batch import source_signature
from floating_coupler.bias_control import SplitControl
from floating_coupler.design import ej_for_frequency
from floating_coupler.model import FULL, Model
from floating_coupler.precision import GATE_ERROR_ABS, GATE_PHASE_TOL, correct_gate_phase, refine_gate_controls
from geometry_search import AUDIT, WORKING, DeadlineReached, FixedHoldCalibration, interval, read_json, write_record

RAW = 'raw_cz_fidelity'
PROBABILITIES = (RAW, 'postselected_cz_fidelity', 'logical_survival')
SCHEMA = 'static-cz-branch-analysis-v1'


def controls(gate):
    """B mean and B1−B2 in MHz, and hold in ns."""
    return np.array([1000 * gate['fb_ghz'], 1000 * gate['b_differential_ghz'], gate['time_ns']])


def close(gate, other, tolerance):
    """Compare both bare frequencies and the hold, in MHz/MHz/ns."""
    def coordinates(row):
        b1, b2 = row['b_bare_f01_ghz']
        return np.array([1000 * b1, 1000 * b2, row['time_ns']])
    return bool(np.all(np.abs(coordinates(gate) - coordinates(other)) <= tolerance))


def verify_link(left, right, project, step, tolerance, endpoint):
    """Replay the proposed join in both directions on one shared bias grid."""
    start, stop = left['fc_ghz'], right['fc_ghz']
    count = max(2, int(np.ceil((stop - start) / step)))
    grid = np.linspace(start, stop, count + 1)

    def march(seed, biases):
        path = [seed]
        for bias in biases:
            prior = path[-1]
            guess = controls(prior)
            if len(path) > 1:
                before = path[-2]
                fraction = (bias - prior['fc_ghz']) / (prior['fc_ghz'] - before['fc_ghz'])
                guess = guess + fraction * (guess - controls(before))
            gate = project(float(bias), guess)
            if gate is None or not close(gate, path[-1], tolerance):
                break
            path.append(gate)
        return path

    forward = march(left, grid[1:])
    backward = march(right, grid[-2::-1])
    passed = (len(forward) == len(backward) == len(grid)
              and all(close(a, b, endpoint) for a, b in zip(forward, reversed(backward), strict=True)))
    return dict(verified=passed, forward=forward, backward=backward)


def connect(previous, current, verify, next_id):
    """Accept one-to-one witnessed links. Ambiguous matches start new labels."""
    trials = []
    left_hits = [0] * len(previous)
    right_hits = [0] * len(current)
    for i, left in enumerate(previous):
        for j, right in enumerate(current):
            evidence = verify(left['gate'], right['gate'])
            if evidence is None:
                continue
            if evidence['verified']:
                left_hits[i] += 1
                right_hits[j] += 1
            trials.append(dict(left=i, right=j, evidence=evidence, accepted=False))
    for row in trials:
        i, j = row['left'], row['right']
        if row['evidence']['verified'] and left_hits[i] == right_hits[j] == 1:
            current[j]['branch'] = previous[i]['branch']
            row['accepted'] = True
    for entry in current:
        if 'branch' not in entry:
            entry['branch'] = next_id
            next_id += 1
    return trials, next_id


def winner_change(left, right):
    if not left or not right or left[0]['branch'] == right[0]['branch']:
        return None
    outgoing, incoming = left[0]['branch'], right[0]['branch']
    old, new = ({row['branch']: row['gate'][RAW] for row in pool} for pool in (left, right))
    difference = None
    status = 'unresolved continuation'
    if incoming in old and outgoing in new:
        difference = [old[incoming] - old[outgoing], new[incoming] - new[outgoing]]
        status = ('verified switch' if difference[0] < -GATE_ERROR_ABS and difference[1] > GATE_ERROR_ABS
                  else 'close ordering')
    return dict(outgoing=outgoing, incoming=incoming, status=status, raw_fidelity_differences=difference)


class BranchAnalysis:
    def __init__(self, circuit, settings):
        if circuit.get('stage') != 'complete' or not circuit.get('selected'):
            raise ValueError('Supply a completed five-body geometry selection')
        self.settings = settings
        request, selected = circuit['request'], circuit['selected']
        self.selection = selection_from_request(request)
        self.nominal = selected['gate']
        require_same_channel(self.selection, self.nominal['channel_selection'])
        self.frequencies = sorted(set(map(float, settings['coupler_on_ghz'])))
        if (not self.frequencies or not np.isfinite(self.frequencies).all()
                or not 0 < self.frequencies[0] <= self.frequencies[-1] < selected['off_ghz']):
            raise ValueError('Supply finite positive ON biases below the audited OFF bias')
        if self.selection.moved_pair != 'B':
            raise ValueError('Branch analysis supports the B-moving calibration path')
        self.mean = interval(settings['b_mean_ghz'], 'B mean', positive=True)
        self.delta = interval(settings['b_differential_mhz'], 'B differential')
        self.hold = interval(settings['hold_ns'], 'hold', positive=True)
        self.split = interval(settings['b_on_split_mhz'], 'B ON splitting', positive=True)
        self.b1_floor = float(settings.get('min_b1_ghz', 0.))
        if self.b1_floor < 0:
            raise ValueError('Minimum bare B1 frequency must be nonnegative')
        self.box = np.array([np.array(self.mean) * 1000, self.delta, self.hold])
        if self.mean[0] <= max(map(abs, self.delta)) / 2000:
            raise ValueError('B tuning bounds must keep both bare frequencies positive')
        self.tolerance = np.array(settings['continuation_step_mhz_mhz_ns'], dtype=float)
        self.endpoint = np.array(settings['agreement_mhz_mhz_ns'], dtype=float)
        self.step = float(settings.get('max_link_step_ghz', .005))
        budget = float(settings.get('wall_seconds', 600))
        if (self.tolerance.shape != (3,) or self.endpoint.shape != (3,)
                or not np.isfinite(np.r_[self.tolerance, self.endpoint, self.step, budget, self.b1_floor]).all()
                or min(self.endpoint) <= 0 or np.any(self.endpoint > self.tolerance)
                or min(self.step, budget) <= 0):
            raise ValueError('Supply finite positive continuation tolerances, step, and time budget')
        counts = dict(mean_samples=3, differential_samples=3, hold_samples=141, refinements=6, max_candidates=6)
        self.counts = {key: settings.get(key, default) for key, default in counts.items()}
        if any(type(n) is not int or n < (2 if k == 'hold_samples' else 1) for k, n in self.counts.items()):
            raise ValueError('Invalid search sample counts')
        self.deadline = time.monotonic() + budget
        ec, charge = np.array(selected['loaded_ec_ghz']), np.array(selected['charge_ghz'])
        bare = [selected['idle_bare_f01_ghz'][name] for name in FULL]
        metadata = dict(channel_selection=self.selection.to_dict(),
                        provisional_auxiliary_eigenbasis=request.get('provisional_auxiliary_eigenbasis', False))
        self.pairs = {}
        for name, basis in (('working', WORKING), ('audit', AUDIT)):
            ej = np.array([ej_for_frequency(f, e, basis['ncut']) for f, e in zip(bare, ec, strict=True)])
            model = Model(FULL, ec, ej, charge, Basis(ncut=basis['ncut'], transmon_levels=basis['local_levels']), metadata)
            self.pairs[name] = (model, basis, SplitControl(model, basis, tuple(d / 1000 for d in self.delta)))

    def guard(self):
        if time.monotonic() >= self.deadline:
            raise DeadlineReached('Branch search wall budget exhausted')

    def calibration(self, fc, delta, name):
        model, basis, pair = self.pairs[name]
        return FixedHoldCalibration(model, fc, basis, self.selection, self.mean, self.guard,
                                    pair, (None, delta / 1000), 9)

    def valid(self, gate):
        return (abs(gate['phase_error_rad']) <= GATE_PHASE_TOL
                and gate['minimum_dressed_reference_overlap'] >= .8
                and gate['midpoint_selected_auxiliary_from_selected_source'] >= .5
                and gate['actual_bias_score_diagnostics']['maximum_logical_ratio'] < self.selection.logical_ratio_limit
                and min(gate['return_by_input']) > .5
                and gate['b_bare_f01_ghz'][0] >= self.b1_floor
                and self.split[0] <= gate['b_isolated_split_at_on_mhz'] <= self.split[1]
                and np.isfinite([gate[key] for key in PROBABILITIES]).all())

    def audit(self, gate):
        b, delta, hold = controls(gate)
        cal = self.calibration(gate['fc_ghz'], delta, 'audit')
        fixed = cal.at(b / 1000, hold)
        window = (max(self.mean[0], b / 1000 - self.endpoint[0] / 1000),
                  min(self.mean[1], b / 1000 + self.endpoint[0] / 1000))
        corrected = fixed if self.valid(fixed) else self.correct(cal, gate, hold, window)
        changes = max(abs(gate[k] - row[k]) for k in PROBABILITIES for row in (fixed, corrected))
        return dict(gate=corrected, converged=self.valid(corrected) and changes <= GATE_ERROR_ABS,
                    max_probability_drift=changes, fixed_controls=fixed)

    @staticmethod
    def correct(cal, seed, hold, bounds):
        def evaluate(frequency):
            if not bounds[0] <= frequency <= bounds[1]:
                raise ValueError('Local phase correction would leave the allowed B mean interval')
            return cal.at(frequency, hold)

        return correct_gate_phase(evaluate, seed, bounds)

    def project(self, fc, point, *, refine=False):
        """Bounded B-mean phase transfer at fixed differential and hold."""
        b, d, hold = np.clip(point, self.box[:, 0], self.box[:, 1])
        cal = self.calibration(fc, d, 'working')
        bounds = (max(self.mean[0], (b - self.tolerance[0]) / 1000),
                  min(self.mean[1], (b + self.tolerance[0]) / 1000))
        try:
            gate = self.correct(cal, {'fb_ghz': b / 1000}, hold, bounds)
            if self.valid(gate):
                if refine:
                    gate = self.fit(gate)
                result = self.audit(gate)
                if result['converged']:
                    return result['gate'] | {'audit_probability_drift': result['max_probability_drift']}
        except (ValueError, np.linalg.LinAlgError):
            pass
        return None

    def roots(self, fc, mean, delta):
        self.guard()
        cal = self.calibration(fc, delta, 'working')
        times = np.linspace(*self.hold, self.counts['hold_samples'])
        phases = [g['phase_error_rad'] for g in cal.at_times(mean, times)]
        holds = {float(t) for t, error in zip(times, phases, strict=True) if abs(error) <= GATE_PHASE_TOL}
        for lo, hi, a, b in zip(times[:-1], times[1:], phases[:-1], phases[1:], strict=True):
            if a * b < 0 and abs(a - b) <= np.pi:
                holds.add(brentq(lambda t: cal.at(mean, t)['phase_error_rad'], lo, hi, xtol=1e-10))
        return [gate for t in sorted(holds) if self.valid(gate := cal.at(mean, t))]

    def fit(self, gate):
        start = controls(gate)
        # Local search stays in one control neighborhood. The phase-constrained
        # optimizer is a proposal generator; acceptance is checked separately.
        span = np.array([min(self.tolerance[:2]) / 2, min(self.tolerance[:2]), self.tolerance[2]])
        box = np.column_stack((np.maximum(self.box[:, 0], start - span),
                               np.minimum(self.box[:, 1], start + span)))

        def evaluate(x):
            b, d, hold = x
            return self.calibration(gate['fc_ghz'], d, 'working').at(b / 1000, hold)

        try:
            point = refine_gate_controls(evaluate, start, box)['best']
            if self.valid(point) and point[RAW] > gate[RAW]:
                return point
        except (ValueError, np.linalg.LinAlgError):
            pass
        return gate

    def sample(self, fc, previous):
        nominal = controls(self.nominal)
        means = {*np.linspace(*self.mean, self.counts['mean_samples']),
                 float(np.clip(nominal[0] / 1000, *self.mean))}
        deltas = {*np.linspace(*self.delta, self.counts['differential_samples']),
                  float(np.clip(nominal[1], *self.delta))}
        starts, misses = [], []
        for mean in sorted(means):
            for delta in sorted(deltas):
                try:
                    starts.extend(self.roots(fc, mean, delta))
                except (ValueError, np.linalg.LinAlgError) as error:
                    misses.append(dict(b_mean_ghz=mean, b_differential_mhz=delta, reason=str(error)))
        candidates = []
        gate = self.project(fc, nominal)
        if gate is not None:
            candidates.append(dict(gate=gate, provenance='nominal phase transfer'))
        for entry in previous:
            gate = self.project(fc, controls(entry['gate']))
            if gate is not None:
                candidates.append(dict(gate=gate, provenance='previous bias phase transfer'))
        # Refine distinct roots, and keep a valid seed if its refinement fails.
        roots = []
        for gate in sorted(starts, key=lambda g: -g[RAW]):
            if any(close(gate, other, self.endpoint) for other in roots):
                continue
            roots.append(gate)
            refined = self.fit(gate) if len(roots) <= self.counts['refinements'] else gate
            for point in (refined, gate) if refined is not gate else (gate,):
                try:
                    audit = self.audit(point)
                except (ValueError, np.linalg.LinAlgError) as error:
                    misses.append(dict(controls=controls(point).tolist(), reason=str(error)))
                    continue
                if audit['converged']:
                    candidates.append(dict(gate=audit['gate'], audit=audit, provenance='independent phase root'))
                else:
                    misses.append(dict(controls=controls(point).tolist(),
                                       max_probability_drift=audit['max_probability_drift'], reason='basis unresolved'))
        distinct = []
        for row in sorted(candidates, key=lambda r: -r['gate'][RAW]):
            if not any(close(row['gate'], other['gate'], self.endpoint) for other in distinct):
                distinct.append(row)
        return distinct[:self.counts['max_candidates']], misses

    def link(self, left, right):
        count = max(2, int(np.ceil((right['fc_ghz'] - left['fc_ghz']) / self.step)))
        if not close(left, right, count * self.tolerance):
            return None
        def replay(fc, guess):
            return self.project(fc, guess, refine=True)

        return verify_link(left, right, replay, self.step, self.tolerance, self.endpoint)


def run(circuit, settings, destination):
    analysis = BranchAnalysis(circuit, settings)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / 'branches.json'
    if path.exists():
        raise ValueError('Use a fresh output folder for a branch analysis')
    record = dict(schema=SCHEMA, stage='searching', circuit=circuit, settings=settings,
                  source_signature=source_signature(), working_basis=WORKING, audit_basis=AUDIT,
                  rows=[], transitions=[])
    next_id, previous = 1, []
    try:
        for fc in analysis.frequencies:
            analysis.guard()
            current, misses = analysis.sample(fc, previous)
            links, next_id = connect(previous, current, analysis.link, next_id)
            switch = winner_change(previous, current)
            if switch is not None:
                record['transitions'].append(switch | {'left_ghz': record['rows'][-1]['fc_ghz'], 'right_ghz': fc})
            record['rows'].append(dict(fc_ghz=fc, candidates=current, links_from_previous=links, misses=misses))
            previous = current
            write_record(path, record)
        record['stage'] = 'complete'
    except DeadlineReached as error:
        record.update(stage='partial', reason=str(error))
    write_record(path, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--circuit', required=True, type=Path, help='Completed geometry-selection.json')
    parser.add_argument('--settings', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    record = run(read_json(args.circuit), read_json(args.settings), args.output)
    print(record['stage'], args.output / 'branches.json', flush=True)
    return int(record['stage'] != 'complete' or not any(row['candidates'] for row in record['rows']))


if __name__ == '__main__':
    raise SystemExit(main())
