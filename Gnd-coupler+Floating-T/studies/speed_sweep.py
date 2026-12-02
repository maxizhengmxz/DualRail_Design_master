"""Provisional, exact-duration five-transmon design campaign with two objectives.

Run explicitly through speed_campaign.py. Workers continue from long to short
durations, share each geometry between policies, and checkpoint all failures.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares, minimize

from core.cz_channel_policy import ChannelSelection
from core.transmon import Basis
from compare_static_targets import ROOT, compare
from grounded_five import construct
from floating_coupler.batch import source_signature
from floating_coupler.calibrate_on import PhaseCalibration
from floating_coupler.design import ej_for_frequency
from floating_coupler.model import FULL, Model
from floating_coupler.off_search import recover_off_root
from floating_coupler.paired_design import mixing_ratio
from floating_coupler.precision import GATE_ERROR_ABS, correct_gate_phase
from floating_coupler.refine_capacitors import CompensatedCircuit, DesignEvaluator

COARSE = dict(local_levels=5, pair_states=10, coupler_levels=4, ncut=25)
FINE = dict(local_levels=6, pair_states=15, coupler_levels=6, ncut=35)
AUDIT = dict(local_levels=7, pair_states=18, coupler_levels=7, ncut=40)
POLICIES = ('selected', 'balanced')


def speed_source_signature():
    """Include the external toy spectra and score adapter used for screening."""
    toy = ROOT / '2Q-gate_XM' / 'xm_cz'
    signature = hashlib.sha256(source_signature().encode())
    for name in ('__init__.py', 'model.py', 'channel_policy.py'):
        signature.update(hashlib.sha256((toy / name).read_bytes()).digest())
    return signature.hexdigest()


class BudgetExpired(RuntimeError):
    pass


def write_json(path, value):
    """Bounded retry for Windows readers and antivirus holding rename handles."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.1 * (attempt + 1))


def objective(row, policy):
    if policy == 'selected':
        return float(row['postselected_cz_fidelity'])
    if policy == 'balanced':
        return float((row['raw_cz_fidelity'] + row['postselected_cz_fidelity']) / 2)
    raise ValueError('Unknown optimization policy')


def gate_valid(row, limit=.2):
    return (abs(row['phase_error_rad']) < 1e-7
            and row['minimum_dressed_reference_overlap'] >= .8
            and row.get('midpoint_selected_auxiliary_from_selected_source', 0.) >= .5
            and mixing_ratio(row, 'gate') < limit)


class TimedEvaluator(DesignEvaluator):
    def __init__(self, circuit, selection, basis, deadline):
        super().__init__(circuit, selection, basis)
        self.deadline = deadline
        self.closest = None
        self.target = None

    def guard(self):
        if time.time() >= self.deadline:
            raise BudgetExpired('Point search budget exhausted')

    def __call__(self, controls):
        self.guard()
        row = super().__call__(controls)
        if self.target:
            def distance(item):
                metrics = item['metrics']
                return (abs(abs(metrics['g_on_mhz']) - self.target) / self.target
                        + abs(metrics['detuning_on_mhz']) / 30
                        + abs(metrics['g_off_mhz']) / .1)
            if self.closest is None or distance(row) < distance(self.closest):
                self.closest = row
        return row


def solve_geometry(evaluator, seed, target, ratio=None):
    """Solve common-g resonance, physical OFF and a prescribed link ratio."""
    point = np.asarray(seed, dtype=float).copy()
    if not (.15 <= point[3] <= .6 and 6.5001 <= point[4] < point[5] < 10):
        raise ValueError('Physical frequency or EC bound')
    ratio = point[0] / point[1] if ratio is None else float(ratio)
    indices = [0, 1, 2, 6]
    origin = point[indices].copy()
    scales = np.array([10., 30., 1., .1])

    def at(controls):
        trial = point.copy()
        trial[indices] = origin + scales * np.asarray(controls)
        return evaluator(trial)

    def residual(controls):
        row = at(controls)
        metrics = row['metrics']
        return [(abs(metrics['g_on_mhz']) - target) / target,
                metrics['detuning_on_mhz'] / 30, metrics['g_off_mhz'] / .1,
                np.log((row['x'][0] / row['x'][1]) / ratio)]

    low = np.r_[np.maximum(origin[:3] * .55, .0001), max(4.4, origin[3] - .12)]
    high = np.r_[origin[:3] * 1.6, min(5.8, origin[3] + .12)]
    fit = least_squares(residual, np.zeros(4), bounds=((low-origin)/scales, (high-origin)/scales),
                        diff_step=2e-5, max_nfev=30, xtol=1e-8, ftol=1e-8, gtol=1e-8)
    row = at(fit.x)
    if max(abs(np.asarray(residual(fit.x)))) > 2e-5:
        raise ValueError('Common-g resonance/OFF equations unresolved within local budget')
    if abs(row['metrics']['g_off_mhz']) * 1e6 > 1:
        corrected = np.array(row['x'])
        def exchange(frequency):
            trial = corrected.copy()
            trial[5] = frequency
            return evaluator(trial)['metrics']['g_off_mhz']
        corrected[5] = recover_off_root(exchange, corrected[4] + .0001, 9.9999999, corrected[5])
        row = evaluator(corrected)
    return row


def build_gate_model(circuit, selection, candidate, basis):
    controls = candidate['x']
    ec, charge, _ = circuit.fit(controls[:3], controls[3])
    ej = np.array([ej_for_frequency(controls[5] if name == 'C' else circuit.frequencies[name],
                                    ec[i], basis['ncut']) for i, name in enumerate(FULL)])
    return Model(FULL, ec, ej, charge,
                 Basis(ncut=basis['ncut'], transmon_levels=basis['local_levels']),
                 dict(channel_selection=selection, provisional_auxiliary_eigenbasis=True))


def recover_feasible_geometry(evaluator, seed):
    """Preserve the fitted geometry and null physical OFF at the working basis."""
    controls = np.asarray(seed, dtype=float).copy()
    if not (.15 <= controls[3] <= .6 and 6.5001 <= controls[4] < controls[5] < 10
            and 4.4 <= controls[6] <= 5.8):
        raise ValueError('Physical frequency or EC bound')

    def exchange(frequency):
        controls[5] = frequency
        return evaluator(controls)['metrics']['g_off_mhz']

    if abs(exchange(controls[5])) > 1e-6:
        controls[5] = recover_off_root(exchange, controls[4]+.0001, 9.9999999, controls[5])
    candidate = evaluator(controls)
    if abs(candidate['metrics']['g_off_mhz']) > 1e-6:
        raise ValueError('Physical OFF residual exceeds 1 Hz at working basis')
    return candidate


def calibrate_exact(circuit, selection, candidate, duration, deadline, warm=None, *,
                    on_floor=6.5001, b_bounds=(4.4, 5.8)):
    """Share all fixed-duration spectra and phase-pi roots between objectives."""
    began = time.perf_counter()
    model = build_gate_model(circuit, selection, candidate, FINE)
    controls = candidate['x']
    frequency_bounds = (max(b_bounds[0], controls[6]-.2), min(b_bounds[1], controls[6]+.2))
    coupler_bounds = (on_floor, min(controls[5]-.0001, max(controls[4]+.5, 7.2)))
    if coupler_bounds[1] <= coupler_bounds[0]:
        raise ValueError('No ON frequency interval below physical OFF')
    initial_builds = PhaseCalibration.spectrum.cache_info().misses

    def guard():
        if time.time() >= deadline:
            raise BudgetExpired('Exact-duration calibration budget exhausted')

    class BoundedCalibration(PhaseCalibration):
        def spectrum(self, frequency):
            guard()
            return super().spectrum(frequency)

    @lru_cache(maxsize=64)
    def calibration(coupler):
        return BoundedCalibration(model, float(coupler), FINE, frequency_bounds,
                                  phase_samples=17, minimum_midpoint_b20=.5, selection=selection)

    def at(variables):
        guard()
        return calibration(float(variables[1])).at(float(variables[0]), float(duration))

    seeds = [(float(np.clip(controls[4], *coupler_bounds)), controls[6])]
    if warm:
        seeds.insert(0, (float(np.clip(warm['fc_ghz'], *coupler_bounds)),
                         float(np.clip(warm['fb_ghz'], *frequency_bounds))))
    seeds.extend([(max(on_floor, controls[4]-.08), controls[6]),
                  (min(coupler_bounds[1], controls[4]+.12), controls[6]-.015)])
    phase_roots = []
    diagnostics = []
    for coupler, center in seeds:
        if time.time() >= deadline:
            break
        local = BoundedCalibration(model, coupler, FINE,
            (max(frequency_bounds[0], center-.035), min(frequency_bounds[1], center+.035)),
            phase_samples=13, minimum_midpoint_b20=.5, selection=selection)
        try:
            row = local.phase_root(duration, objective='postselected_cz_fidelity', minimum_return=None)
            phase_roots.append(row)
            diagnostics.append(row)
        except ValueError:
            try:
                diagnostics.append(at([center, coupler]))
            except ValueError:
                pass
            except BudgetExpired:
                break
        except BudgetExpired:
            break
        if len(phase_roots) >= 2:
            break
    proposals = [row for row in phase_roots if gate_valid(row)]
    for policy in POLICIES:
        starts = sorted(phase_roots, key=lambda row: objective(row, policy), reverse=True)[:2]
        for start_row in starts:
            if time.time()>=deadline:
                break
            origin = np.array([start_row['fb_ghz'], start_row['fc_ghz']])
            scales = np.array([.01, .1])
            def scaled_at(value):
                return at(origin + scales*np.asarray(value))
            bounds = np.array([frequency_bounds, coupler_bounds])
            try:
                fit = minimize(lambda value: 1-objective(scaled_at(value), policy), np.zeros(2),
                    method='SLSQP', bounds=list(zip((bounds[:,0]-origin)/scales, (bounds[:,1]-origin)/scales)),
                    constraints=[dict(type='eq', fun=lambda value: scaled_at(value)['phase_error_rad']),
                                 dict(type='ineq', fun=lambda value: .19999-mixing_ratio(scaled_at(value),'gate'))],
                    options=dict(maxiter=30, ftol=1e-7, eps=2e-5))
                row = scaled_at(fit.x)
                diagnostics.append(row)
                if gate_valid(row):
                    proposals.append(row)
            except (ValueError, np.linalg.LinAlgError, BudgetExpired):
                continue
    # Either local search can find the best result for the other objective.
    results = {}
    for policy in POLICIES:
        best = max(proposals, key=lambda row: objective(row, policy), default=None)
        diagnostic = max(diagnostics, key=lambda row: objective(row, policy), default=None)
        if best is not None and abs(best['time_ns']-duration) > 1e-12:
            raise RuntimeError('Exact-duration contract violated')
        results[policy] = dict(best=best, diagnostic=diagnostic,
                               objective_value=objective(best,policy) if best else None)
    return dict(policies=results, seconds=time.perf_counter()-began,
                spectrum_builds=PhaseCalibration.spectrum.cache_info().misses-initial_builds)


def selection_for(comparison, family, fallback=None):
    eligible = [row for row in comparison['records'] if row['screened']]
    if not eligible:
        if fallback is None:
            raise ValueError('No initial feasible target transition')
        return fallback, False
    winner = min(eligible, key=lambda row: row['extended_score'])
    selection = ChannelSelection(
        source_logical=winner['source'], auxiliary=winner['auxiliary'], moved_pair='B',
        gate_frequency_ghz=winner['fb_ghz'], s1=winner['S1'],
        intended_g_mhz=winner['intended_g_mhz'], target_g_mhz=winner['intended_g_mhz'],
        maximum_logical_ratio=winner['maximum_logical_ratio'],
        score_basis_id='xm-full-cosine-4^4',
        comparison_id=hashlib.sha256(json.dumps(comparison,sort_keys=True).encode()).hexdigest(),
        idle_frequency_ghz=family['idle_frequencies_ghz'][1],
        stationary_frequency_ghz=family['idle_frequencies_ghz'][0],
        selection_rule='minimum_extended_score_at_common_intended_g',
        provisional=True, extended_score=winner['extended_score'])
    return selection.to_dict(), True


def idle_splittings_mhz(config, family):
    values = family.get('idle_isolated_splittings_mhz',
                        config['template_request'].get('idle_isolated_splittings_mhz'))
    splittings = np.asarray(values, dtype=float)
    if splittings.shape != (2,) or not np.all(np.isfinite(splittings) & (splittings > 0)):
        raise ValueError('Supply two positive isolated idle splittings in MHz, in A/B order')
    return splittings.tolist()


def prepare_family(config, family, selection):
    request = deepcopy(config['template_request'])
    ec = family['loaded_ec_ghz']
    request['loaded_ec_ghz'].update(dict(zip(('A1','A2','B1','B2'), ec)))
    a,b = family['idle_frequencies_ghz']
    request['idle_bare_frequencies_ghz'].update(A1=a,A2=a,B1=b,B2=b)
    request['idle_isolated_splittings_mhz'] = idle_splittings_mhz(config, family)
    request['channel_selection'] = selection
    request['provisional_auxiliary_eigenbasis'] = True
    # Initial seed construction is only a positive self-capacitance fit. Use
    # smaller links so a new EC tuple cannot fail this initialization budget.
    for edge in request['seed_grounded_three_body']['physical']['physical_links']:
        edge['capacitance_ff'] *= .75
    model, record = construct(request['seed_grounded_three_body'], request)
    return CompensatedCircuit(request,record,model)


def audit_policy(circuit, selection, candidate, gate, duration, deadline):
    began=time.perf_counter()
    model = build_gate_model(circuit,selection,candidate,FINE)
    cal = PhaseCalibration(model,gate['fc_ghz'],AUDIT,
        (max(4.4,gate['fb_ghz']-.02), min(5.8,gate['fb_ghz']+.02)),phase_samples=17,
        minimum_midpoint_b20=.5,selection=selection)
    if time.time() >= deadline:
        return dict(status='Audit budget exhausted')
    def evaluate(frequency):
        if time.time() >= deadline:
            raise BudgetExpired('Audit budget exhausted')
        return cal.at(frequency,duration)

    fixed = None
    try:
        fixed = evaluate(gate['fb_ghz'])
        corrected = correct_gate_phase(evaluate, gate, bounds=cal.fb_bounds)
        if not gate_valid(corrected):
            return dict(status='Audit gate validity screen failed', fixed_controls=fixed)
    except BudgetExpired:
        return dict(status='Audit budget exhausted', fixed_controls=fixed)
    except ValueError:
        return dict(status='Local phase-pi audit transfer failed', fixed_controls=fixed)
    keys = ('raw_cz_fidelity','postselected_cz_fidelity','logical_survival')
    changes = {key:abs(corrected[key]-gate[key]) for key in keys}
    fixed_changes = {key:abs(fixed[key]-gate[key]) for key in keys}
    return dict(status='Complete',basis=AUDIT,fixed_controls=fixed,phase_corrected=corrected,
                probability_changes=changes,fixed_control_changes=fixed_changes,
                converged=all(np.isfinite(value) and value<=GATE_ERROR_ABS
                              for value in (*changes.values(),*fixed_changes.values())),
                seconds=time.perf_counter()-began)


def solve_point(config, family, circuit, selection, comparison, selection_verified,
                duration, folder, seeds, warm, point_deadline):
    began = time.perf_counter()
    target = 1000/(2*duration)
    search_deadline=point_deadline-45
    coarse = TimedEvaluator(circuit,selection,COARSE,search_deadline)
    fine = TimedEvaluator(circuit,selection,FINE,search_deadline)
    coarse.target = fine.target = target
    history = []
    best = {policy:None for policy in POLICIES}
    coupling_seed_only = config.get('nominal_coupling_seed_only', False)
    stale = 0
    def checkpoint():
        result = dict(family=family['name'],duration_ns=duration,target_g_mhz=target,
            selection=selection,selection_verified=selection_verified,comparison=comparison,
            best=best,trials=history,seconds=time.perf_counter()-began,
            coarse_evaluations=coarse.calls,fine_evaluations=fine.calls,
            complete=False,provisional=True)
        write_json(folder/'result.json',result)
        return result
    pending = [list(seed) for seed in seeds] if coupling_seed_only else []
    for seed in seeds:
        if not coupling_seed_only:
            pending.append(list(seed))
        for ratio_factor in (.9,1.1):
            point=np.asarray(seed).copy()
            point[0]*=np.sqrt(ratio_factor)
            point[1]/=np.sqrt(ratio_factor)
            pending.append(point.tolist())
    if coupling_seed_only:
        for link_scale, ec_scale in ((.88, 1.0), (1.08, .83), (.80, 1.16)):
            point = np.asarray(seeds[0], dtype=float).copy()
            point[:2] *= link_scale
            point[2] *= link_scale**2
            point[3] = np.clip(point[3]*ec_scale, .15, .6)
            pending.insert(len(seeds), point.tolist())
    # Explore EC and bias as well as the link ratio; continuation alone would
    # otherwise freeze the previous duration's coupler design. These are starts,
    # not additional acceptance constraints. The linked solve restores g/OFF.
    for ec_factor, on_shift, off_shift in ((.85,.08,0.),(1.25,.18,0.),
                                         (1.,.35,-.15),(1.5,.12,-.05),
                                         (.9,.5,-.1),(1.2,.25,-.2)):
        point=np.asarray(seeds[0]).copy()
        point[3]=float(np.clip(point[3]*ec_factor,.15,.6))
        point[4]=max(6.5001,point[4]+on_shift)
        point[5]=max(point[4]+.2,min(9.9999,point[5]+off_shift))
        pending.append(point.tolist())
    seen = set()
    try:
        for number, point in enumerate(pending[:config.get('max_geometry_trials',12)]):
            identity=tuple(round(float(v),8) for v in point)
            if identity in seen:
                continue
            seen.add(identity)
            record=dict(trial=number,seed=point)
            old_values={policy:objective(best[policy]['gate'],policy) if best[policy] else -1 for policy in POLICIES}
            try:
                if coupling_seed_only:
                    candidate = recover_feasible_geometry(fine, point)
                else:
                    screen=solve_geometry(coarse,point,target)
                    candidate=solve_geometry(fine,screen['x'],target)
                calibration_deadline = search_deadline
                if coupling_seed_only:
                    calibration_deadline = min(
                        search_deadline, time.time()+config.get('calibration_seconds_per_geometry', 45))
                calibration=calibrate_exact(circuit,selection,candidate,duration,calibration_deadline,warm)
                has_gate = any(calibration['policies'][p]['best'] is not None for p in POLICIES)
                record.update(status='Calibrated' if has_gate else 'No feasible phase-pi gate',
                              controls=candidate['x'],calibration=calibration)
                for policy in POLICIES:
                    gate=calibration['policies'][policy]['best']
                    if gate is not None and (best[policy] is None or objective(gate,policy)>objective(best[policy]['gate'],policy)):
                        best[policy]=dict(gate=gate,candidate=candidate,policy=policy,
                                          target_transition=f"{selection['source_logical']}L-{selection['auxiliary']}")
            except (ValueError,np.linalg.LinAlgError) as error:
                record.update(status='Search failure',reason=str(error))
            history.append(record)
            checkpoint()
            gains=[objective(best[p]['gate'],p)-old_values[p] if best[p] else 0 for p in POLICIES]
            stale=stale+1 if all(value<1e-4 for value in gains) and all(best.values()) else 0
            if not coupling_seed_only and stale>=3 and len(history)>=10:
                break
    except BudgetExpired as error:
        history.append(dict(status='Budget exhausted',reason=str(error)))
    result=checkpoint()
    closest=fine.closest or coarse.closest
    if not all(best.values()) and closest is not None and time.time()<point_deadline-5:
        # Preserve a gate diagnostic even if target-strength synthesis fails.
        fine.deadline=point_deadline
        controls=np.asarray(closest['x']).copy()
        try:
            def physical_off(frequency):
                point=controls.copy();point[5]=frequency
                return fine(point)['metrics']['g_off_mhz']
            controls[5]=recover_off_root(physical_off,controls[4]+.0001,9.9999999,controls[5])
            diagnostic_candidate=fine(controls)
            result['diagnostic_calibration']=calibrate_exact(circuit,selection,diagnostic_candidate,
                                                              duration,point_deadline,warm)
            result['diagnostic_candidate']=diagnostic_candidate
        except (ValueError,np.linalg.LinAlgError,BudgetExpired) as error:
            result['diagnostic_failure']=str(error)
    status = 'No accepted phase-pi design in finite search'
    if all(best.values()):
        status = 'Calibrated' if selection_verified else 'Diagnostic phase-pi gate with unverified target selection'
    result.update(complete=True,closest_geometry=closest,seconds=time.perf_counter()-began,status=status)
    write_json(folder/'result.json',result)
    return result


def family_worker(config, family, output):
    output=Path(output)/family['name']
    output.mkdir(parents=True,exist_ok=True)
    results=[]
    selection=None
    circuit=None
    seeds=[]
    warm=None
    previous_target=None
    signature=speed_source_signature()
    split_ghz = [split/1000 for split in idle_splittings_mhz(config, family)]
    for duration in config['durations_ns']:
        if speed_source_signature()!=signature:
            raise RuntimeError('Numerical source changed during campaign')
        folder=output/f'{duration:03d}ns'
        existing=folder/'result.json'
        if existing.exists():
            result=json.loads(existing.read_text())
            if result.get('complete'):
                results.append(result)
                if result['selection'] is None:
                    continue
                selection=result['selection']
                if circuit is None:
                    circuit=prepare_family(config,family,selection)
                winners=[result['best'][p] for p in POLICIES if result['best'][p]]
                if winners:
                    seeds=[list(winner['candidate']['x']) for winner in winners]
                    warm=winners[0]['gate']
                elif result.get('closest_geometry'):
                    seeds=[list(result['closest_geometry']['x'])]
                previous_target=result['target_g_mhz']
                continue
        if time.time()>=config['search_deadline_epoch']:
            continue
        comparison=compare(dict(loaded_ec_ghz=family['loaded_ec_ghz'],
            idle_frequencies_ghz=family['idle_frequencies_ghz'],logical_splittings_ghz=split_ghz,
            target_time_ns=duration,b_frequency_bounds_ghz=[4.4,5.8],mixing_ratio_limit=.2))
        if selection is None and not any(row['screened'] for row in comparison['records']):
            result=dict(family=family['name'],duration_ns=duration,selection=None,selection_verified=False,
                        comparison=comparison,best={},trials=[],complete=True,provisional=True,
                        status='No screened channel at common target coupling')
            results.append(result)
            write_json(existing,result)
            continue
        selection,verified=selection_for(comparison,family,selection)
        if circuit is None:
            circuit=prepare_family(config,family,selection)
        circuit.request['channel_selection']=selection
        target=1000/(2*duration)
        if not seeds:
            anchor=np.asarray(config['seed_controls']).copy()
            factor=target/config['seed_target_g_mhz']
            anchor[:2]*=np.sqrt(factor)
            anchor[2]*=factor
            anchor[6]=selection['gate_frequency_ghz']+.08
            seeds=[anchor.tolist()]
        elif previous_target and config.get('nominal_coupling_seed_only', False):
            scaled = np.asarray(seeds[0]).copy()
            factor = target/previous_target
            scaled[:2] *= np.sqrt(factor)
            scaled[2] *= factor
            seeds.append(scaled.tolist())
        elif previous_target:
            factor=target/previous_target
            for point in seeds:
                point[0]*=np.sqrt(factor);point[1]*=np.sqrt(factor);point[2]*=factor
        # A different EC/frequency start supplies recovery beyond one continuation basin.
        alternative=np.asarray(seeds[0]).copy()
        alternative[3]=max(.15,min(.4,alternative[3]*1.1))
        alternative[4]=max(6.5001,alternative[4]+.08)
        if len(seeds)<2:
            seeds.append(alternative.tolist())
        if config.get('nominal_coupling_seed_only', False):
            historical = family.get('geometry_starts_by_duration', {})
            seeds = historical.get(str(duration), family.get('fallback_geometry_starts', [])) + seeds
            seeds = list({tuple(row): row for row in seeds}.values())
        budget=config['long_point_seconds'] if duration>=50 else config['short_point_seconds']
        deadline=min(config['search_deadline_epoch'],time.time()+budget)
        write_json(output/'status.json',dict(stage='search',duration_ns=duration,completed=len(results),pid=os.getpid()))
        result=solve_point(config,family,circuit,selection,comparison,verified,duration,folder,seeds,warm,deadline)
        results.append(result)
        winners=[result['best'][p] for p in POLICIES if result['best'][p]]
        if winners:
            seeds=[list(winner['candidate']['x']) for winner in winners]
            warm=winners[0]['gate']
        elif result.get('closest_geometry'):
            seeds=[list(result['closest_geometry']['x'])]
        previous_target=target
        write_json(output/'status.json',dict(stage='search',duration_ns=duration,completed=len(results),pid=os.getpid(),last_status=result['status']))
        print('POINT_COMPLETE',family['name'],duration,result['seconds'],[w['gate']['postselected_cz_fidelity'] for w in winners],flush=True)
    # Only local phase correction is allowed during the larger-basis audit.
    audits_pending = 0
    for result in results:
        selection=result['selection']
        for policy in POLICIES:
            winner=result['best'].get(policy)
            if not winner or winner.get('audit', {}).get('status') == 'Complete':
                continue
            if time.time()>=config['deadline_epoch']:
                audits_pending += 1
                continue
            try:
                winner['audit']=audit_policy(circuit,selection,winner['candidate'],winner['gate'],
                                            result['duration_ns'],config['deadline_epoch'])
            except (ValueError,np.linalg.LinAlgError) as error:
                winner['audit']=dict(status='Audit failure',reason=str(error))
            if winner['audit']['status'] == 'Audit budget exhausted':
                audits_pending += 1
        write_json(output/f"{result['duration_ns']:03d}ns"/'result.json',result)
    exhausted=len(results)<len(config['durations_ns']) or audits_pending>0
    write_json(output/'status.json',dict(stage='budget exhausted' if exhausted else 'complete',
                                        completed=len(results),audits_pending=audits_pending,pid=os.getpid()))
    return dict(family=family['name'],points=len(results),audits_pending=audits_pending,budget_exhausted=exhausted)
