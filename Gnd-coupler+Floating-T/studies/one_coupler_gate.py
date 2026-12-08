"""One-coupler gate studies with a stationary ON coupler and one driven transmon."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import sys
from time import perf_counter
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import eigh
from scipy.optimize import brentq, linear_sum_assignment, minimize, root_scalar

from b1_adiabatic_ramp import odd_hamiltonian, schedule, simulate, spectral_path
from core.cz_channel_policy import LOGICAL_ORDER, one_excitation_indices
from floating_coupler.design import ej_for_frequency
from floating_coupler.precision import GATE_PHASE_TOL
from floating_coupler.model import build_model
from floating_coupler.pulsed_gate import (
    PulseModel,
    metrics_at,
    phase_pi_candidates,
    propagate_schedule,
)


class OneCouplerPulseModel(PulseModel):
    """Track the logical states to ON and drive one member of a rail pair."""

    def __init__(self, model, off, fa2, fc, **basis):
        # The usual OFF assignment supplies reliable labels. Follow the four
        # eigenbranches to C=ON once to define the references. This continuation
        # is a labeling calculation and does not enter the pulse propagator.
        super().__init__(model, off, fa2, fc, **basis)
        off_ej = self.idle_ej.copy()
        on_ej = off_ej.copy()
        on_ej[2] = ej_for_frequency(fc, model.ec[2], self.ncut)
        for samples in (32, 128, 512):
            inputs = self.inputs.copy()
            minimum_overlap = 1.0
            for c_ej in np.linspace(off_ej[2], on_ej[2], samples + 1)[1:]:
                trial = off_ej.copy()
                trial[2] = c_ej
                h = self.hamiltonian(trial)
                energy, vectors = eigh(h)
                overlap = inputs.T @ vectors
                rows, cols = linear_sum_assignment(-abs(overlap)**2)
                minimum_overlap = min(minimum_overlap, float(min(abs(overlap[rows, cols])**2)))
                inputs = vectors[:, cols] * np.sign(overlap[rows, cols])
            if minimum_overlap >= 0.98:
                break
        else:
            raise ValueError("Could not track the dressed logical states to fixed C=ON")

        self.idle_ej = on_ej
        self.h_idle = h
        self.inputs = inputs
        self.idle_logical_energies = energy[cols]
        products = self.logical_products()
        self.on_reference_tracking = dict(
            samples=samples, minimum_step_overlap=minimum_overlap,
            off_product_overlap=self.input_weights.tolist(),
            on_product_overlap=(abs(np.sum(products * inputs, axis=0))**2
                                / np.sum(products**2, axis=0)).tolist(),
        )

    def controls(self, endpoint, fc):
        ej = self.idle_ej.copy()
        index = self.pair_indices[0]
        ej[index] = ej_for_frequency(endpoint, self.model.ec[index], self.ncut)
        ej[2] = ej_for_frequency(fc, self.model.ec[2], self.ncut)
        return ej

    def propagate_edge(self, endpoint, fc, chirp, step_ns, integrator):
        """Shape the edge in the isolated rail, then propagate the five-mode inputs."""
        final = self.controls(endpoint, fc)
        indices = list(self.pair_indices)
        moved = indices[0]
        stationary = np.arange(len(final)) != moved
        if not np.array_equal(final[stationary], self.idle_ej[stationary]):
            raise ValueError("Only the selected transmon may move during the pulse")
        extent = self.direction * (final[moved] - self.idle_ej[moved])
        if extent <= 0:
            raise ValueError(self.endpoint_error)
        pair = odd_hamiltonian(
            self.model.ec[indices], self.model.j[min(indices), max(indices)],
            self.idle_ej[indices], final[moved], self.edge_levels, self.ncut,
        )
        path = spectral_path(*pair, extent)
        time, excursion, slew = schedule(path, *chirp)
        envelope = CubicHermiteSpline(time, excursion / extent, slew / extent)
        ham = self.hamiltonian(final)
        delta = ham - self.h_idle
        ramped, info = integrator(
            self.h_idle, delta, self.inputs, envelope, float(time[-1]), step_ns,
        )
        return final, ham, delta, ramped, info


class A2PulseModel(OneCouplerPulseModel):
    """Raise A2 with A1 fixed; optionally resolve the dressed A02 channel."""

    pair_indices = (1, 0)
    direction = 1
    edge_levels = 5
    endpoint_error = "A2 endpoint must be above idle"

    def gate_pair_vectors(self, ej, first, second):
        """Return ground, lower/upper one-excitation, and 20/11/02 vectors."""
        a, b = (self.local[index] for index in (first, second))
        ha = np.diag(a["energy"]) - (ej[first] - self.reference_ej[first]) * a["cos"]
        hb = np.diag(b["energy"]) - (ej[second] - self.reference_ej[second]) * b["cos"]
        ham = np.kron(ha, np.eye(len(hb))) + np.kron(np.eye(len(ha)), hb)
        ham += self.model.j[first, second] * np.kron(a["charge"], b["charge"])
        energy, vectors = eigh(ham)
        ua, ub = eigh(ha)[1], eigh(hb)[1]
        occupations = ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
        refs = np.column_stack([np.kron(ua[:, i], ub[:, j]) for i, j in occupations])
        weights = abs(refs.T @ vectors)**2
        one = one_excitation_indices(energy, np.sum(weights[:2], axis=0))
        two = np.argsort(np.sum(weights[2:], axis=0))[-3:]
        _, match = linear_sum_assignment(-weights[2:, two])
        return vectors[:, [0, *one, *two[match]]].reshape(len(ha), len(hb), 6)

    def dressed_a02(self, ej, vectors):
        """Express the canonical coupler-dressed A02 vector in the ON eigenbasis."""
        a = self.gate_pair_vectors(ej, 0, 1)
        b = self.gate_pair_vectors(ej, 3, 4)
        coupler = self.local[2]
        h_c = np.diag(coupler["energy"]) - (ej[2] - self.reference_ej[2]) * coupler["cos"]
        c = eigh(h_c)[1][:, 0]
        a1, a2, ci, b1, b2 = self.states.T
        pairs = [(0, 0), *product((1, 2), repeat=2)]
        pairs += [(3, 0), (4, 0), (5, 0), (0, 3), (0, 4), (0, 5)]
        refs = np.column_stack([a[a1, a2, i] * b[b1, b2, j] * c[ci] for i, j in pairs])
        # The product-excitation cutoff slightly changes norms and overlaps.
        left, product_singular, right = np.linalg.svd(refs, full_matrices=False)
        projected = (left @ right).T @ vectors
        _, cols = linear_sum_assignment(-abs(projected)**2)
        # Use the orthogonal factor to retain coherent amplitudes across the
        # matched eigenstates when measuring occupation of the A02 channel.
        left, dressed_singular, right = np.linalg.svd(projected[:, cols])
        a02 = pairs.index((5, 0))
        weights = np.zeros(vectors.shape[1])
        weights[cols] = (left @ right)[a02]
        return weights, dict(
            reference="Canonical coupler-dressed A02 in the full ON pulse basis",
            minimum_product_projection=float(product_singular[-1]**2),
            minimum_dressed_subspace_overlap=float(dressed_singular[-1]**2),
        )

    def chirped_spectrum(self, fa2, fc, chirp, step_ns, *, a02_audit=False):
        final, ham, _, ramped, info = self.propagate_edge(
            fa2, fc, chirp, step_ns, propagate_schedule,
        )
        e, vectors = eigh(ham)
        spectrum = dict(
            energy=e - e[0], coefficients=vectors.T @ ramped,
            edge=info, fb_ghz=fa2, fc_ghz=fc, gate_ej=final,
            norm_error=float(np.max(abs(ramped.conj().T @ ramped - np.eye(4)))),
        )
        if a02_audit:
            spectrum["a02_weights"], spectrum["a02_frame"] = self.dressed_a02(final, vectors)
        return spectrum


def a02_hold_profile(spectrum, hold):
    """Coherent A02 occupation after the upward chirp and during the hold."""
    time = np.linspace(0, hold, int(np.ceil(hold / 0.1)) + 1)
    phase = np.exp(-2j * np.pi * time[:, None] * spectrum["energy"])
    amplitudes = phase @ (spectrum["a02_weights"][:, None] * spectrum["coefficients"])
    pop = abs(amplitudes)**2
    index = LOGICAL_ORDER.index("11")
    return dict(
        source="11", auxiliary="A02", input_order=list(LOGICAL_ORDER),
        entry_by_input=pop[0].tolist(), peak_by_input=pop.max(axis=0).tolist(),
        exit_by_input=pop[-1].tolist(), source_peak_time_ns=float(time[np.argmax(pop[:, index])]),
    )


def tag(row, fa2):
    # metrics_at uses the moved B frequency name for the standard pulse path.
    result = dict(row, a2_bare_ghz=float(fa2))
    result.pop("fb_ghz")
    return result


def evaluate(config, chirp, fa2, basis, step, holds, fixed_hold, a02_audit=False):
    model = build_model(config)
    fc = config["on_ghz"]
    pulse = A2PulseModel(model, config["off_ghz"], fa2, fc, **basis)
    spectrum = pulse.chirped_spectrum(fa2, fc, chirp, step, a02_audit=a02_audit)
    # A hold-time scan locates conditional-phase pi roots within the bounds
    # (ns). Supplying a fixed hold evaluates that duration directly, even when
    # its conditional phase misses pi.
    if fixed_hold is None:
        roots = phase_pi_candidates(
            spectrum, tuple(holds), points=int(np.ceil(np.ptp(holds) / 0.125)) + 1,
        )
    else:
        roots = [metrics_at(spectrum, fixed_hold)]
    result = dict(
        a2_bare_ghz=fa2, roots=[tag(row, fa2) for row in roots],
        edge=spectrum["edge"], norm_error=spectrum["norm_error"],
        reference_tracking=pulse.on_reference_tracking, basis=pulse.basis,
        initial_ej_ghz=dict(zip(model.names, pulse.idle_ej.tolist(), strict=True)),
        hold_ej_ghz=dict(zip(model.names, spectrum["gate_ej"].tolist(), strict=True)),
    )
    if a02_audit:
        result["a02_frame"] = spectrum["a02_frame"]
        for row in result["roots"]:
            row["a02_hold_population"] = a02_hold_profile(spectrum, row["hold_ns"])
    return result


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def a2_cli(argv=None):
    parser = argparse.ArgumentParser(description='Scan A2 endpoints and calibrate the hold at fixed coupler bias.')
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--chirp", type=Path, required=True, help="Isolated A2 ramp summary")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frequencies", nargs="+", type=float, required=True)
    parser.add_argument("--hold-bounds", nargs=2, type=float, default=(0, 150))
    parser.add_argument("--fixed-hold", type=float)
    parser.add_argument("--a02-audit", action="store_true", help="Track dressed A02 occupation from all logical inputs")
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--coupler-levels", type=int, default=5)
    parser.add_argument("--cutoff", type=int, default=4)
    parser.add_argument("--ncut", type=int, default=35)
    parser.add_argument("--step", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    config = json.loads(args.input.read_text(encoding="utf-8"))
    chirp = json.loads(args.chirp.read_text(encoding="utf-8"))
    parameters = (chirp["transverse_amplitude"], chirp["phase_boundary_length"])
    basis = dict(local_levels=args.levels, coupler_levels=args.coupler_levels,
                 excitation_cutoff=args.cutoff, ncut=args.ncut)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "settings.json", dict(
        input=str(args.input), chirp=str(args.chirp), basis=basis, step_ns=args.step,
        hold_bounds_ns=args.hold_bounds, fixed_hold_ns=args.fixed_hold,
        fixed_coupler_ghz=config["on_ghz"],
        references="Dressed logical states at A2 idle and coupler ON",
        target_channel="11 to A02" if args.a02_audit else None,
    ))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            frequency: pool.submit(
                evaluate, config, parameters, frequency, basis, args.step,
                args.hold_bounds, args.fixed_hold, args.a02_audit,
            )
            for frequency in sorted(set(args.frequencies))
        }
        for frequency, job in jobs.items():
            row = job.result()
            write(args.output / f"a2-{frequency:.10f}.json", row)
            # Keep every candidate in the endpoint JSON. The console shows
            # only the candidate with the highest raw CZ fidelity.
            best = max(row["roots"], key=lambda gate: gate["raw_cz_fidelity"], default={})
            print(frequency, len(row["roots"]), best.get("raw_cz_fidelity"),
                  best.get("hold_ns"), row["edge"]["edge_duration_ns"], flush=True)


# Saved Design 7 inputs and output location for the fixed-hold B1 campaign.
WF = Path(__file__).resolve().parents[1]
OUT = WF / "output/design7-b1-only-hold50"
DESIGN = WF / "configs/one-coupler-gate/design7-five-body.json"
SAVED_CHIRP = WF / "configs/one-coupler-gate/design7-b1-chirp.json"
HOLD_NS = 50.0
BASIS = dict(
    screen=dict(local_levels=5,coupler_levels=5,excitation_cutoff=4,ncut=35),
    verify=dict(local_levels=7,coupler_levels=7,excitation_cutoff=6,ncut=40),
    final=dict(local_levels=9,coupler_levels=9,excitation_cutoff=8,ncut=45),
)
STEP = dict(screen=.3,verify=.16,final=.10)


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/name
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temporary.replace(path)


def spectral_edge(h0,delta,inputs,envelope,duration,step_ns,rank=None):
    """Apply the same fourth-order Magnus factors using real symmetric eigensolves."""
    projection_error=0.0
    if rank is not None and len(h0)>rank:
        from scipy.linalg import svd
        refs=[]
        for fraction in (0.,.5,1.):
            _,vectors=eigh(h0+fraction*delta,subset_by_index=(0,rank-1))
            refs.append(vectors)
        space,singular,_=svd(np.column_stack(refs),full_matrices=False)
        space=space[:,singular>1e-9]
        reduced=space.T@inputs
        projection_error=float(np.max(abs(inputs-space@reduced)))
        h0,delta=space.T@h0@space,space.T@delta@space
        inputs=reduced
    else:
        space=None
    dimension=len(h0)
    eye=np.eye(dimension)
    h0=h0-eye*np.trace(h0)/dimension
    delta=delta-eye*np.trace(delta)/dimension
    steps=int(np.ceil(duration/step_ns))
    dt=duration/steps
    mids=(np.arange(steps)+.5)*dt
    s1=envelope(mids-dt*np.sqrt(3)/6)
    s2=envelope(mids+dt*np.sqrt(3)/6)
    a1,a2=(3-2*np.sqrt(3))/12,(3+2*np.sqrt(3))/12
    factors=np.column_stack((a2*s1+a1*s2,a1*s1+a2*s2)).ravel()
    out=np.array(inputs,dtype=complex)
    for batch in np.array_split(factors,int(np.ceil(len(factors)/32))):
        energy,vectors=np.linalg.eigh(.5*h0[None]+batch[:,None,None]*delta[None])
        phase=np.exp(-2j*np.pi*dt*energy)
        for rotation,p in zip(vectors,phase,strict=True):
            out=rotation@(p[:,None]*(rotation.T@out))
    if space is not None:
        out=space@out
    return out,dict(edge_duration_ns=float(duration),steps=steps,step_ns=float(dt),
                    integration="spectral CF4",integration_dimension=dimension,
                    projection_error=projection_error)


class B1PulseModel(OneCouplerPulseModel):
    """Lower B1 with B2 fixed and resolve bare B20 occupation."""

    pair_indices = (3, 4)
    direction = -1
    edge_levels = 4
    endpoint_error = "B1 endpoint must be below idle"

    def b1_spectrum(self, b1, fc, chirp, step_ns, integrator):
        _, _, delta, out, edge = self.propagate_edge(b1, fc, chirp, step_ns, integrator)
        energy,vectors=eigh(self.h_idle+delta)
        b20=np.flatnonzero(np.all(self.states==[0,0,0,2,0],axis=1)).item()
        return dict(coefficients=vectors.T@out,energy=energy-energy[0],
                    b20_eigenvector=vectors[b20,:], edge=edge,fb_ghz=b1,fc_ghz=fc,
                    basis=self.basis,reference_tracking=self.on_reference_tracking,
                    norm_error=float(np.max(abs(out.conj().T@out-np.eye(4)))))


def evaluate_spectrum(spectrum,hold_ns):
    times=np.linspace(0,hold_ns,max(2,int(np.ceil(hold_ns/.2))+1))
    phases=np.exp(-2j*np.pi*times[:,None]*spectrum["energy"])
    population=abs(phases@(spectrum["b20_eigenvector"][:,None]*spectrum["coefficients"]))**2
    details={key:spectrum[key] for key in ("edge","basis","reference_tracking","norm_error")}
    details["peak_b20_bare_population_by_input"]=np.max(population,axis=0).tolist()
    return dict(metrics_at(spectrum,hold_ns),**details)


class Evaluator:
    def __init__(self,basis,step_ns=None,method="spectral"):
        config=json.loads(DESIGN.read_text(encoding="utf-8"))
        self.model=build_model(config)
        self.off=config["off_ghz"]
        chirp=json.loads(SAVED_CHIRP.read_text(encoding="utf-8"))
        if (not np.allclose(self.model.ec[[3,4]],chirp["b_ec_ghz"],rtol=0,atol=1e-12)
                or not np.isclose(self.model.j[3,4],chirp["b1_b2_charge_coefficient_ghz"],atol=1e-12)):
            raise ValueError("Saved ramp hardware differs from the nominal gate circuit")
        assert chirp["b1_idle_ghz"] == config["idle_bare_frequencies_ghz"]["B1"]
        assert chirp["b2_fixed_ghz"] == config["idle_bare_frequencies_ghz"]["B2"]
        self.chirp=(chirp["transverse_amplitude"],chirp["phase_boundary_length"])
        self.basis=basis
        self.step=STEP[basis] if step_ns is None else step_ns
        if method=="sparse":
            self.integrator=propagate_schedule
        elif method in ("projected","projected-wide"):
            from functools import partial
            self.integrator=partial(spectral_edge,rank=19 if method=="projected" else 27)
        else:
            self.integrator=spectral_edge
        self.cache={}

    def __call__(self,b1,fc):
        key=float(b1),float(fc)
        if key not in self.cache:
            start=perf_counter()
            result=evaluate_spectrum(self.spectrum(*key),HOLD_NS)
            self.cache[key]=dict(result,seconds=perf_counter()-start)
        return self.cache[key]

    def spectrum(self,b1,fc):
        pulse=B1PulseModel(self.model,self.off,b1,fc,**BASIS[self.basis])
        return pulse.b1_spectrum(b1,fc,self.chirp,self.step,self.integrator)


def row_at(args):
    b1,fc,basis,step,method=args
    return Evaluator(basis,step,method)(b1,fc)


def roots_at_coupler(args):
    fc,b_bounds,samples=args
    evaluate=Evaluator("screen")
    points=np.linspace(*b_bounds,samples)
    rows=[evaluate(b1,fc) for b1 in points]
    roots=[]
    for left,right in zip(rows[:-1],rows[1:]):
        a,b=left["phase_error_rad"],right["phase_error_rad"]
        if a*b<0 and abs(a-b)<np.pi:
            b1=brentq(lambda y:evaluate(y,fc)["phase_error_rad"],left["fb_ghz"],right["fb_ghz"],
                      xtol=5e-11)
            candidate=evaluate(b1,fc)
            if abs(candidate["phase_error_rad"])<=GATE_PHASE_TOL:
                roots.append(candidate)
    return dict(fc_ghz=fc,points=rows,phase_pi_roots=roots,evaluations=len(evaluate.cache))


def refine(start,b_bounds,c_bounds,basis="screen",step_ns=None):
    evaluate=Evaluator(basis,step_ns)
    center=np.array([start["fb_ghz"],start["fc_ghz"]])
    scale=np.array([.01,.2])
    bounds=(np.array([b_bounds,c_bounds])-center[:,None])/scale[:,None]
    best=None

    def at(x):
        nonlocal best
        result=evaluate(*(center+scale*np.asarray(x)))
        if (abs(result["phase_error_rad"])<=GATE_PHASE_TOL
                and (best is None or result["raw_cz_fidelity"]>best["raw_cz_fidelity"])):
            best=result
        if len(evaluate.cache)>48:
            raise RuntimeError("Local evaluation budget reached")
        return result

    start_value=at(np.zeros(2))
    status="not run"
    try:
        fit=minimize(lambda x:-at(x)["raw_cz_fidelity"],np.zeros(2),method="SLSQP",
                     bounds=bounds,constraints=[dict(type="eq",fun=lambda x:at(x)["phase_error_rad"])],
                     options=dict(maxiter=12,ftol=5e-9,eps=3e-5))
        status=fit.message
    except RuntimeError as exc:
        if str(exc)!="Local evaluation budget reached":
            raise
        status=str(exc)
    return dict(seed=start_value,best=best,status=status,evaluations=len(evaluate.cache))


def summary(row):
    return {k:row[k] for k in ("fb_ghz","fc_ghz","raw_cz_fidelity","postselected_cz_fidelity",
                              "logical_survival","phase_error_rad","hold_ns","total_ns","seconds")}


def phase_audit(seed,basis,step,method,correct):
    b1,fc=seed["fb_ghz"],seed["fc_ghz"]
    evaluate=Evaluator(basis,step,method)
    fixed=evaluate(b1,fc)
    best=fixed
    correction_status="fixed-control comparison"
    if correct and abs(fixed["phase_error_rad"])>GATE_PHASE_TOL:
        def phase(y):
            if abs(y-b1)>.006 or len(evaluate.cache)>=6:
                raise ValueError("Bounded phase-correction budget reached")
            return evaluate(y,fc)["phase_error_rad"]
        shift=.00015
        try:
            solution=root_scalar(phase,x0=b1,x1=b1+shift,method="secant",xtol=1e-10,maxiter=5)
            if solution.converged:
                best=evaluate(solution.root,fc)
                correction_status="phase transfer"
        except ValueError as exc:
            correction_status=str(exc)
        if abs(best["phase_error_rad"])>GATE_PHASE_TOL:
            best=min(evaluate.cache.values(),key=lambda row:abs(row["phase_error_rad"]))
            correction_status="phase transfer not converged: "+correction_status
    return dict(fixed=fixed,best=best,correction_status=correction_status,
                evaluations=len(evaluate.cache))


def diagnose(row):
    from dataclasses import replace
    from floating_coupler.pairs import PairModel
    from floating_coupler.paired_design import channel_scores
    model=Evaluator("screen").model
    ej=model.ej.copy()
    ej[3]=ej_for_frequency(row["fb_ghz"],model.ec[3],45)
    pair=PairModel(replace(model,ej=ej,electrostatics={}),local_levels=8,pair_states=20,
                   coupler_levels=8,ncut=45)
    detail=pair.evaluate(row["fc_ghz"])
    control=detail["logical_local_energy_frame"]["local_rotations"]
    from floating_coupler.on_gate import energy_axis_matter_hamiltonian
    h=energy_axis_matter_hamiltonian(detail,control)
    source,target=(detail["reference_labels"].index(s) for s in ("10","B20"))
    scores=channel_scores(detail,"10","B20")
    diagnostics={key:scores[key] for key in ("S1","S2","maximum_logical_ratio","intended_g_mhz")}
    diagnostics["intended_detuning_mhz"]=float(1000*(h[source,source]-h[target,target]))
    summary=json.loads(SAVED_CHIRP.read_text(encoding="utf-8"))
    ei=ej_for_frequency(summary["b1_idle_ghz"],model.ec[3],45)
    b2=ej_for_frequency(summary["b2_fixed_ghz"],model.ec[4],45)
    controls=(model.ec[[3,4]],model.j[3,4],[ei,b2],ej[3])
    path=spectral_path(*odd_hamiltonian(*controls,4,45),ei-ej[3])
    time,positions,slope=schedule(path,summary["transverse_amplitude"],summary["phase_boundary_length"])
    _,_,_,error,drift=simulate(*odd_hamiltonian(*controls,8,45),time,positions,slope,3e-10,.015)
    return dict(ON_diagnostics=diagnostics,isolated_pair_ramp_error=error.max(axis=0).tolist(),
                isolated_pair_final_error=error[-1].tolist(),isolated_pair_norm_drift=float(drift),
                source=str(DESIGN),rate_source=str(SAVED_CHIRP),conditional_phase_tolerance=GATE_PHASE_TOL,
                preparation="adiabatically labeled dressed logical states at B idle and selected fixed coupler ON")


def b1_cli(argv=None):
    parser=argparse.ArgumentParser(description="Calibrate the Design 7 B1 gate at a 50 ns hold.")
    parser.add_argument("stage",choices=("point","scan","refine","audit","diagnose"))
    parser.add_argument("--b1",type=float,default=5.11526)
    parser.add_argument("--fc",type=float,default=6.5555)
    parser.add_argument("--basis",choices=tuple(BASIS),default="screen")
    parser.add_argument("--step",type=float)
    parser.add_argument("--method",choices=("spectral","projected","projected-wide","sparse"),default="spectral")
    parser.add_argument("--b-range",nargs=2,type=float,default=(5.085,5.145))
    parser.add_argument("--fc-range",nargs=2,type=float,default=(6.5,9.7))
    parser.add_argument("--couplers",nargs="+",type=float)
    parser.add_argument("--samples",type=int,default=17)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--label",default="run")
    parser.add_argument("--source",type=Path)
    parser.add_argument("--starts",type=int,default=3)
    parser.add_argument("--correct-phase",action="store_true")
    args=parser.parse_args(argv)
    if args.stage=="point":
        row=row_at((args.b1,args.fc,args.basis,args.step,args.method))
        save(f"{args.label}.json",row)
        print(summary(row),flush=True)
    elif args.stage=="audit":
        row=phase_audit(dict(fb_ghz=args.b1,fc_ghz=args.fc),args.basis,args.step,args.method,args.correct_phase)
        save(f"{args.label}.json",row)
        print("fixed",summary(row["fixed"]),"best",summary(row["best"]),row["correction_status"],flush=True)
    elif args.stage=="diagnose":
        row=diagnose(dict(fb_ghz=args.b1,fc_ghz=args.fc))
        save(f"{args.label}.json",row)
        print(row,flush=True)
    elif args.stage=="scan":
        couplers=args.couplers if args.couplers is not None else np.linspace(*args.fc_range,17)
        result=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(roots_at_coupler,[(float(fc),args.b_range,args.samples) for fc in couplers]):
                result.append(row)
                save(f"{args.label}.json",result)
                best=max(row["phase_pi_roots"],key=lambda r:r["raw_cz_fidelity"],default=None)
                best_grid=max(row["points"],key=lambda r:r["raw_cz_fidelity"])
                print(row["fc_ghz"],len(row["phase_pi_roots"]),summary(best) if best else None,
                      "grid raw",best_grid["raw_cz_fidelity"],flush=True)
    elif args.stage=="refine":
        source=json.loads(args.source.read_text(encoding="utf-8"))
        candidates=[row for column in source for row in column["phase_pi_roots"]]
        candidates=sorted(candidates,key=lambda r:r["raw_cz_fidelity"],reverse=True)
        seeds=[]
        for row in candidates:
            if all(abs(row["fc_ghz"]-other["fc_ghz"])>.04
                   or abs(row["fb_ghz"]-other["fb_ghz"])>.002 for other in seeds):
                seeds.append(row)
            if len(seeds)>=args.starts:
                break
        with ProcessPoolExecutor(max_workers=min(args.workers,len(seeds))) as pool:
            futures=[pool.submit(refine,seed,args.b_range,args.fc_range,args.basis,args.step) for seed in seeds]
            results=[]
            for future in futures:
                row=future.result()
                results.append(row)
                save(f"{args.label}.json",results)
                print(row["status"],row["evaluations"],summary(row["best"]) if row["best"] else None,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rail", choices=("a2", "b1"), help="transmon to pulse")
    args = parser.parse_args(sys.argv[1:2])
    if args.rail == "a2":
        a2_cli(sys.argv[2:])
    else:
        b1_cli(sys.argv[2:])


if __name__ == "__main__":
    main()
