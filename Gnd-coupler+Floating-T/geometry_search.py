"""Stage 4.1. Screen and rank five-body capacitor geometries before readout."""

import argparse
import json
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
from scipy.stats import qmc

from core.cz_channel_policy import SELECTION_RULE, off_target_definition, selection_from_request
from core.transmon import Basis
from floating_coupler.batch import source_signature
from floating_coupler.bias_control import SplitControl
from floating_coupler.calibrate_on import PhaseCalibration
from floating_coupler.design import ej_for_frequency
from floating_coupler.model import FULL, Model
from floating_coupler.off_search import recover_off_root
from floating_coupler.on_gate import dressed_on_spectrum, energy_axis_matter_hamiltonian
from floating_coupler.paired_design import off_channel
from floating_coupler.pairs import PairModel
from floating_coupler.precision import GATE_ERROR_ABS, correct_gate_phase
from floating_coupler.refine_capacitors import CompensatedCircuit
from grounded_five import construct

WORKING = dict(local_levels=6, pair_states=15, coupler_levels=6, ncut=35)
AUDIT = dict(local_levels=7, pair_states=18, coupler_levels=7, ncut=40)
OBJECTIVES = dict(raw='raw_cz_fidelity', postselected='postselected_cz_fidelity')
PROBABILITIES = (*OBJECTIVES.values(), 'logical_survival')


class DeadlineReached(RuntimeError):
    pass


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_record(path, record):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    pending.replace(path)


def interval(value, label, *, positive=False):
    a, b = map(float, value)
    if not np.isfinite([a, b]).all() or b < a or (positive and a <= 0):
        raise ValueError(f'Invalid interval for {label}')
    return a, b


def connected_components(graph):
    """Return deterministic components, including sampled singletons."""
    pending = set(graph)
    groups = []
    while pending:
        root = min(pending)
        pending.remove(root)
        group = [root]
        for node in group:
            neighbors = sorted(pending.intersection(graph[node]))
            group.extend(neighbors)
            pending.difference_update(neighbors)
        groups.append(group)
    return groups


class FixedHoldCalibration(PhaseCalibration):
    """Retune either a fixed signed B detuning or one side of a splitting."""

    def __init__(self, model, fc, basis, selection, b_bounds, guard, pair, tuning,
                 phase_samples):
        super().__init__(model, fc, basis, b_bounds, phase_samples,
                         minimum_midpoint_b20=.5, selection=selection)
        self.guard, self.pair, self.tuning = guard, pair, tuning

    def bias(self, mean):
        target, differential_or_sign = self.tuning
        if target is None:
            delta = differential_or_sign
            split, ejs = self.pair.pair(mean, delta)
        else:
            ejs, delta = self.pair.solve(mean, target, differential_or_sign)
            split = self.pair.pair(mean, delta)[0]
        return dict(b_isolated_split_at_on_mhz=float(split), b_differential_ghz=float(delta),
                    b_bare_f01_ghz=[mean + delta / 2, mean - delta / 2],
                    b_ej_ghz=list(ejs))

    def dressed_spectrum(self, fb):
        return dressed_on_spectrum(self.model, fb, self.fc, self.basis,
                                   b_ejs=self.bias(fb)['b_ej_ghz'])

    def at(self, fb, time_ns):
        self.guard()
        return super().at(fb, time_ns) | self.bias(fb)


class GeometrySearch:
    def __init__(self, request, settings):
        self.settings = settings
        self.bounds = settings['bounds']
        self.duration = float(settings['duration_ns'])
        self.floor = float(settings['fidelity_floor'])
        self.objective = OBJECTIVES[settings['objective']]
        self.selection = selection_from_request(request)
        if (self.selection.selection_rule != SELECTION_RULE or self.selection.moved_pair != 'B'
                or request.get('provisional_auxiliary_eigenbasis')):
            raise ValueError('Stage 4.1 uses the standard minimum-S1 selection and B tuning')
        budget = float(settings.get('wall_seconds', 600))
        if (not np.isfinite([self.duration, self.floor, budget]).all()
                or self.duration <= 0 or not 0 < self.floor <= 1 or budget <= 0):
            raise ValueError('Supply a positive hold, budget, and a fidelity floor in (0, 1]')
        links = [interval(x, 'links_ff') for x in self.bounds['links_ff']]
        if len(links) != 3 or any(low < 0 for low, _ in links) or any(low == 0 for low, _ in links[:2]):
            raise ValueError('Supply positive A–C and C–B bounds, and nonnegative direct-link bounds')
        self.geometry_bounds = np.array(links + [interval(self.bounds['coupler_ec_ghz'], 'coupler EC', positive=True)])
        self.on_bounds, self.off_bounds, self.b_bounds = (
            interval(self.bounds[field], field, positive=True) for field in ('on_ghz', 'off_ghz', 'b_mean_ghz'))
        if 'on_lower_exclusive_ghz' in request:
            self.on_bounds = (max(self.on_bounds[0], np.nextafter(request['on_lower_exclusive_ghz'], np.inf)),
                              self.on_bounds[1])
        if 'off_upper_exclusive_ghz' in request:
            self.off_bounds = (self.off_bounds[0],
                               min(self.off_bounds[1], np.nextafter(request['off_upper_exclusive_ghz'], -np.inf)))
        self.delta_bounds = tuple(x / 1000 for x in interval(self.bounds['b_differential_mhz'], 'B differential'))
        self.split_bounds = interval(self.bounds.get('b_split_mhz', [0, np.finfo(float).max]), 'B ON splitting')
        if (self.on_bounds[0] > self.on_bounds[1] or self.off_bounds[0] > self.off_bounds[1]
                or self.on_bounds[0] >= self.off_bounds[1] or self.b_bounds[0] <= max(map(abs, self.delta_bounds)) / 2):
            raise ValueError('ON must be below OFF and both bare B frequencies must be positive')
        for key, default in dict(samples=8, shortlist=3, neighbors=4, on_samples=5, phase_samples=13).items():
            value = settings.get(key, default)
            if type(value) is not int or value < (0 if key == 'samples' else 2 if key == 'phase_samples' else 1):
                raise ValueError(f'Invalid sample count for {key}')
            setattr(self, key, value)
        self.deadline = time.monotonic() + budget
        model, record = construct(request['seed_grounded_three_body'], request)
        self.circuit = CompensatedCircuit(request, record, model)
        self.selection_record = self.selection.to_dict()
        self.loading = (float(request['rail_loading_per_coupler_max']), float(request['coupler_loading_max']))

    def guard(self):
        if time.monotonic() >= self.deadline:
            raise DeadlineReached('Stage 4.1 wall budget exhausted')

    def model(self, ec, charge, basis, a_shift=0.):
        self.guard()
        bare = [self.circuit.frequencies[name] + (a_shift if name in ('A1', 'A2') else 0.) for name in FULL]
        ej = np.array([ej_for_frequency(f, e, basis['ncut']) for f, e in zip(bare, ec, strict=True)])
        return Model(FULL, ec, ej, charge, Basis(ncut=basis['ncut'], transmon_levels=basis['local_levels']),
                     {'channel_selection': self.selection_record})

    def off(self, model, basis, seed):
        system = PairModel(model, **basis)

        def exchange(frequency):
            self.guard()
            return off_channel(system.physical_off(frequency))['g_mhz']

        # Use the requested OFF interval at every stage, including shifted maps.
        lower = max(self.off_bounds[0], np.nextafter(self.on_bounds[0], np.inf))
        upper = self.off_bounds[1]
        if upper < lower:
            raise ValueError('No OFF interval above minimum ON bias')
        seed = float(np.clip(seed, lower, upper))
        try:
            residual = exchange(seed) * 1e6
            if abs(residual) <= 1:
                return seed, float(residual)
        except (ValueError, np.linalg.LinAlgError):
            pass
        root = recover_off_root(exchange, lower, upper, seed)
        residual = exchange(root) * 1e6
        if abs(residual) > 1:
            raise ValueError('Physical OFF residual exceeds 1 Hz')
        return float(root), float(residual)

    def gate_valid(self, gate):
        return (gate['minimum_dressed_reference_overlap'] >= .8
                and abs(gate['phase_error_rad']) < 1e-7
                and gate['midpoint_selected_auxiliary_from_selected_source'] >= .5
                and gate['actual_bias_score_diagnostics']['maximum_logical_ratio'] < self.selection.logical_ratio_limit
                and self.split_bounds[0] - 1e-7 <= gate['b_isolated_split_at_on_mhz'] <= self.split_bounds[1] + 1e-7)

    def best_gate(self, model, off, hint, target=None):
        pair = SplitControl(model, WORKING, self.delta_bounds)
        lo, hi = self.on_bounds[0], min(self.on_bounds[1], np.nextafter(off, -np.inf))
        if hi < lo:
            return None
        couplers = dict.fromkeys([float(np.clip(hint[0], lo, hi)), *map(float, np.linspace(lo, hi, self.on_samples))])
        delta = np.clip(0., *self.delta_bounds)
        tunings = [(target, sign) for sign in (-1, 1)] if target is not None else [
            (None, value) for value in dict.fromkeys((float(delta), *self.delta_bounds))]
        gates = []
        for fc in couplers:
            for tuning in tunings:
                cal = FixedHoldCalibration(model, fc, WORKING, self.selection, self.b_bounds,
                                           self.guard, pair, tuning, self.phase_samples)
                # Some B means have no solution on a given splitting side. Use
                # adjacent valid samples so a phase root never bridges a gap.
                previous = None
                means = sorted({*np.linspace(*self.b_bounds, self.phase_samples),
                                float(np.clip(hint[1], *self.b_bounds))})
                for mean in means:
                    try:
                        row = cal.at(float(mean), self.duration)
                    except (ValueError, np.linalg.LinAlgError):
                        previous = None
                        continue
                    if self.gate_valid(row):
                        gates.append(row)
                    if previous is not None:
                        a, b = previous['phase_error_rad'], row['phase_error_rad']
                        if a * b < 0 and abs(a - b) <= np.pi:
                            try:
                                root = brentq(lambda f: cal.at(f, self.duration)['phase_error_rad'],
                                              previous['fb_ghz'], row['fb_ghz'], xtol=2e-12)
                                gate = cal.at(root, self.duration)
                                if self.gate_valid(gate):
                                    gates.append(gate)
                            except (ValueError, np.linalg.LinAlgError):
                                pass
                    previous = row
        return max(gates, key=lambda row: row[self.objective], default=None)

    def audit(self, ec, charge, gate, off, a_shift=0., target=None):
        try:
            model = self.model(ec, charge, AUDIT, a_shift)
            audit_off, residual = self.off(model, AUDIT, off)
            if gate['fc_ghz'] >= audit_off:
                raise ValueError('Audited OFF bias no longer lies above the gate')
            pair = SplitControl(model, AUDIT, self.delta_bounds)
            delta = gate['b_differential_ghz']
            tune = (None, delta)
            if target is not None:
                minimum_delta, _ = pair.minimum(gate['fb_ghz'])
                tune = (target, -1 if delta < minimum_delta else 1)
            cal = FixedHoldCalibration(model, gate['fc_ghz'], AUDIT, self.selection, self.b_bounds,
                                       self.guard, pair, tune, self.phase_samples)
            fixed_cal = FixedHoldCalibration(model, gate['fc_ghz'], AUDIT, self.selection, self.b_bounds,
                                             self.guard, pair, (None, delta), self.phase_samples)
            fixed = fixed_cal.at(gate['fb_ghz'], self.duration)
            corrected = correct_gate_phase(lambda f: cal.at(f, self.duration), gate, self.b_bounds)
            drift = max(abs(row[key] - gate[key]) for row in (fixed, corrected) for key in PROBABILITIES)
            return dict(converged=self.gate_valid(corrected) and drift <= GATE_ERROR_ABS,
                        drift=drift, gate=corrected, fixed_controls=fixed,
                        off_ghz=audit_off, off_residual_hz=residual, basis=AUDIT)
        except (ValueError, np.linalg.LinAlgError) as error:
            return dict(converged=False, reason=str(error))

    def candidate(self, x):
        self.guard()
        x = np.asarray(x, dtype=float)
        record = dict(controls=x.tolist(), status='compensation failed')
        if np.any((x[:4] < self.geometry_bounds[:, 0]) | (x[:4] > self.geometry_bounds[:, 1])):
            return record | dict(status='outside capacitor bounds')
        try:
            ec, charge, physical = self.circuit.fit(x[:3], x[3])
        except (ValueError, np.linalg.LinAlgError) as error:
            return record | dict(reason=str(error))
        rails = physical['full_branch_budget']
        own = physical['rail_link_budget']['C']['own_fraction']
        if (max(rails[n]['specified_links_loading_fraction'] for n in ('A2', 'B1')) > self.loading[0]
                or 1 - own > self.loading[1]):
            return record | dict(status='loading limit')
        record.update(physical=physical, loaded_ec_ghz=ec.tolist(), charge_ghz=charge.tolist())
        model = self.model(ec, charge, WORKING)
        try:
            off, residual = self.off(model, WORKING, x[5])
        except (ValueError, np.linalg.LinAlgError) as error:
            return record | dict(status='no physical OFF root in finite search', reason=str(error))
        gate = self.best_gate(model, off, (x[4], x[6]))
        record.update(off_ghz=off, off_residual_hz=residual)
        if gate is None:
            return record | dict(status='no calibrated gate in finite search')
        record['gate'] = gate
        if gate[self.objective] < self.floor - GATE_ERROR_ABS:
            return record | dict(status='below fidelity floor')
        audit = self.audit(ec, charge, gate, off)
        status = ('basis unresolved' if not audit['converged'] else
                  'passing' if audit['gate'][self.objective] >= self.floor else 'below fidelity floor')
        return record | dict(status=status, audit=audit)

    def equal_b_trace(self, model, hint):
        """Estimate equal-bare-B resonance at the nominal ON bias for display."""
        fc, mean = hint
        pair = SplitControl(model, WORKING, self.delta_bounds)
        labels = (self.selection.source_logical, self.selection.auxiliary)

        def detuning(fb):
            self.guard()
            _, _, detail = dressed_on_spectrum(model, fb, fc, WORKING)
            i, j = (detail['reference_labels'].index(name) for name in labels)
            ham = energy_axis_matter_hamiltonian(detail)
            return float(ham[i, i] - ham[j, j])

        roots, previous = [], None
        for fb in sorted({*map(float, np.linspace(*self.b_bounds, self.phase_samples)),
                          float(np.clip(mean, *self.b_bounds))}):
            try:
                value = detuning(fb)
                if abs(value) <= 1e-8:
                    roots.append(fb)
                elif previous is not None and previous[1] * value < 0:
                    root = brentq(detuning, previous[0], fb, xtol=1e-10)
                    if abs(detuning(root)) <= 1e-7:
                        roots.append(root)
                previous = (fb, value)
            except (ValueError, np.linalg.LinAlgError):
                previous = None
        if not roots:
            return {'status': 'equal-bare-B resonance unresolved', 'nominal_on_ghz': fc}
        root = min(roots, key=lambda fb: abs(fb - mean))
        return dict(status='advisory equal-bare-B resonance', nominal_on_ghz=fc,
                    b_mean_ghz=root, b_split_mhz=pair.pair(root, 0.)[0])

    def operating_map(self, candidate, a_offsets, b_offsets, checkpoint):
        ec = np.array(candidate['loaded_ec_ghz'])
        charge = np.array(candidate['charge_ghz'])
        nominated = candidate['audit']
        gate = nominated['gate']
        hint = gate['fc_ghz'], gate['fb_ghz']
        reference = gate['b_isolated_split_at_on_mhz']
        cells, trace = [], []
        matrix = dict(a_common_nominal_ghz=float(np.mean([self.circuit.frequencies[n] for n in ('A1', 'A2')])),
                      b_on_split_nominal_mhz=reference, b_definition='isolated B pair evaluated at ON controls',
                      cells=cells, equal_b_trace=trace)
        checkpoint(matrix)
        for i, a_mhz in enumerate(a_offsets):
            a_shift = a_mhz / 1000
            model = self.model(ec, charge, WORKING, a_shift)
            try:
                trace.append(self.equal_b_trace(model, hint) | {'a_shift_mhz': a_mhz})
            except (ValueError, np.linalg.LinAlgError):
                trace.append({'a_shift_mhz': a_mhz, 'status': 'equal-bare-B resonance unresolved'})
            try:
                off, residual = self.off(model, WORKING, nominated['off_ghz'])
            except (ValueError, np.linalg.LinAlgError):
                off, residual = None, None
            for j, b_mhz in enumerate(b_offsets):
                target = reference + b_mhz
                cell = dict(grid=[i, j], a_shift_mhz=a_mhz, b_on_split_shift_mhz=b_mhz, b_on_split_mhz=target)
                if a_mhz == 0 and b_mhz == 0:
                    cell.update(status='passing', audit=nominated, gate=gate,
                                off_ghz=nominated['off_ghz'], off_residual_hz=nominated['off_residual_hz'],
                                provenance='audited nominal witness')
                elif not self.split_bounds[0] <= target <= self.split_bounds[1]:
                    cell.update(status='outside prescribed ON splitting window')
                elif off is None:
                    cell.update(status='no physical OFF root in finite search')
                else:
                    cell.update(off_ghz=off, off_residual_hz=residual)
                    result = self.best_gate(model, off, hint, target)
                    if result is None:
                        cell.update(status='no calibrated gate in finite search')
                    elif result[self.objective] < self.floor - GATE_ERROR_ABS:
                        cell.update(status='below fidelity floor', gate=result)
                    else:
                        audit = self.audit(ec, charge, result, off, a_shift, target)
                        status = ('basis unresolved' if not audit['converged'] else
                                  'passing' if audit['gate'][self.objective] >= self.floor else 'below fidelity floor')
                        cell.update(status=status, gate=result, audit=audit)
                cells.append(cell)
                checkpoint(matrix)
        passing = {tuple(cell['grid']) for cell in cells if cell['status'] == 'passing'}
        adj = {(i, j): passing.intersection(((i-1, j), (i+1, j), (i, j-1), (i, j+1))) for i, j in passing}
        origin = (a_offsets.index(0), b_offsets.index(0))
        matrix['passing_nominal_component'] = next((group for group in connected_components(adj) if origin in group), [])


def axis(values):
    offsets = sorted({float(x) for x in values})
    if not np.isfinite(offsets).all() or 0. not in offsets:
        raise ValueError('Map offset axes must be finite and include zero')
    return offsets


def run(request, settings, seeds, destination):
    """Leave a reproducible record of attempted candidates, bridges and map cells."""
    if not seeds or any(len(point) != 7 or not np.isfinite(point).all() for point in seeds):
        raise ValueError('Supply at least one finite stage-3 seven-coordinate seed')
    map_settings = settings.get('operating_map')
    if map_settings is not None:
        a_offsets, b_offsets = (axis(map_settings[key]) for key in ('a_common_shifts_mhz', 'b_on_split_shifts_mhz'))
        if min(request['idle_bare_frequencies_ghz'][n] for n in ('A1', 'A2')) + a_offsets[0] / 1000 <= 0:
            raise ValueError('The A common offsets must keep both bare frequencies positive')
    search = GeometrySearch(request, settings)
    radius = float(settings.get('neighbor_radius', .45))
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('Neighbor radius must be positive')
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / 'geometry-selection.json'
    if any((destination / name).exists() for name in (path.name, 'selected-five-request.json', 'selected-five-gate.json')):
        raise ValueError('Use a fresh output folder for a geometry selection')
    record = dict(stage='searching', settings=settings, request=request, seeds=seeds, source=source_signature(),
                  working_basis=WORKING, audit_basis=AUDIT, off_definition=off_target_definition('five'),
                  candidates=[], bridges=[], regions=[], maps={}, selected=None)

    def checkpoint():
        write_record(path, record)

    try:
        low, high = search.geometry_bounds.T
        width = high - low
        # Include the Stage 3 seeds and cover the requested capacitor box with
        # a reproducible bounded set of independent geometry proposals.
        draws = qmc.LatinHypercube(4, seed=settings.get('sample_seed', 0)).random(search.samples)
        controls = seeds + [[*row, *seeds[i % len(seeds)][4:]] for i, row in enumerate(low + draws * width)]
        seen = set()
        for point in controls:
            search.guard()
            key = tuple(round(float(x), 9) for x in point[:4])
            if key in seen:
                continue
            result = search.candidate(point)
            # Keep different OFF/ON starts for a geometry until it has a witness.
            if result['status'] == 'passing':
                seen.add(key)
            record['candidates'].append(result)
            checkpoint()
        candidates = record['candidates']
        passing = [i for i, row in enumerate(candidates) if row['status'] == 'passing']
        coords = {i: np.array(candidates[i]['controls'][:4]) / np.where(width > 0, width, 1.) for i in passing}
        graph = {i: set() for i in passing}
        edges = set()
        for i in passing:
            neighbors = sorted((float(np.linalg.norm(coords[i] - coords[j])), j) for j in passing if j != i)
            edges.update(tuple(sorted((i, j))) for distance, j in neighbors[:search.neighbors] if distance <= radius)
        record['stage'] = 'checking bridges'
        for i, j in sorted(edges):
            bridge = dict(endpoints=[i, j], points=[])
            record['bridges'].append(bridge)
            a, b = (np.array([*candidates[k]['controls'][:4], candidates[k]['audit']['gate']['fc_ghz'],
                              candidates[k]['audit']['off_ghz'], candidates[k]['audit']['gate']['fb_ghz']])
                    for k in (i, j))
            for fraction in (1/3, 2/3):
                point = (1 - fraction) * a + fraction * b
                point[:4] = np.clip(point[:4], low, high)
                result = search.candidate(point)
                bridge['points'].append(result | {'fraction': fraction})
                checkpoint()
                if result['status'] != 'passing':
                    break
            bridge['passed'] = len(bridge['points']) == 2 and all(r['status'] == 'passing' for r in bridge['points'])
            if bridge['passed']:
                graph[i].add(j)
                graph[j].add(i)
        score = {i: candidates[i]['audit']['gate'][search.objective] for i in passing}
        for members in connected_components(graph):
            center = min(members, key=lambda i: (-len(graph[i]), sum(np.linalg.norm(coords[i] - coords[j])
                                                                     for j in members), -score[i], i))
            record['regions'].append(dict(members=sorted(members), size=len(members), representative=center))
        record['regions'].sort(key=lambda g: (-g['size'], -score[g['representative']], g['representative']))
        shortlist = [region['representative'] for region in record['regions'][:search.shortlist]]
        record['shortlist'] = shortlist
        if map_settings is not None:
            record['stage'] = 'checking operating margins'
            for i in shortlist:
                def save_map(matrix):
                    record['maps'][str(i)] = matrix
                    checkpoint()
                search.operating_map(candidates[i], a_offsets, b_offsets, save_map)
            shortlist.sort(key=lambda i: -len(record['maps'][str(i)]['passing_nominal_component']))
        if shortlist:
            picked = shortlist[0]
            winner = candidates[picked]
            record['selected'] = dict(candidate=picked, physical=winner['physical'],
                                      loaded_ec_ghz=winner['loaded_ec_ghz'], charge_ghz=winner['charge_ghz'],
                                      idle_bare_f01_ghz=dict(search.circuit.frequencies) | {'C': winner['audit']['off_ghz']},
                                      gate=winner['audit']['gate'], off_ghz=winner['audit']['off_ghz'],
                                      off_residual_hz=winner['audit']['off_residual_hz'])
            selected = record['selected']
            handoff = request | dict(
                loaded_ec_ghz=dict(zip(FULL, selected['loaded_ec_ghz'], strict=True)),
                idle_bare_frequencies_ghz=selected['idle_bare_f01_ghz'],
                channel_selection=search.selection_record,
                seed_grounded_three_body={'physical': {'physical_links': selected['physical']['links'][:3]}},
            )
            write_record(destination / 'selected-five-request.json', handoff)
            write_record(destination / 'selected-five-gate.json', selected['gate'])
        record['stage'] = 'complete' if shortlist else 'no passing geometry in finite search'
    except DeadlineReached as error:
        record.update(stage='partial', reason=str(error))
    checkpoint()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True, type=Path, help='Five-body request with standard channel selection')
    parser.add_argument('--settings', required=True, type=Path, help='Case bounds, search budgets and fidelity floor')
    parser.add_argument('--seed', required=True, type=Path, action='append', help='Stage-3 fine result JSON, repeatable')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    record = run(read_json(args.request), read_json(args.settings),
                 [read_json(path)['result']['x'] for path in args.seed], args.output)
    print(record['stage'], args.output / 'geometry-selection.json', flush=True)
    return int(record['selected'] is None)


if __name__ == '__main__':
    raise SystemExit(main())
