"""Resumable coarse EC scan with independent readout coupling capacitors.

Five search coordinates are mean bare frequency, differential bare frequency
in 10 MHz units, C12, C1r and C2r. Every candidate uses exact loaded ECs.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import json,time,argparse
from pathlib import Path
from dataclasses import replace,asdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.optimize import least_squares
from readout_workflow import calculation as s
from readout_workflow.direct_ec_feasibility import point
from readout_workflow.validation import audit_point
from readout_workflow.storage import atomic_json,utc


def policy():
    s.CONDITIONS=replace(s.Conditions(),operation_frequency_ghz=(5.,6.),logical_frequency_ghz=(.18,.22))
    s.BASELINE=dict(ec_min=150.,H=.95,logical_frequency=(.18,.22),ej_ec=50.,fixed=False)
    s.BARE_RESONATOR_GHZ=6.
    s.MODE_IMPEDANCE_OHM=50.


def evaluate(ec,x):
    """Use the shared fixed-loaded-EC evaluator for historical campaigns."""
    return point(*ec, x, s.SCREENING_BASIS)


def solve(ec):
    policy();start=time.monotonic();attempts=[];closest=None
    low=[4.8,-15,.005,.1,.1];high=[6.2,15,15,25,25]
    for mean,cg,diff in ((5.05,8,0),(5.25,12,0),(5.45,6,0),(5.1,16,2),(5.3,10,-2),(5.65,4,0)):
        c12=np.clip(.1* (19370/ec[0]+19370/ec[1]) / mean, .1,14.)
        seed=[mean,diff,c12,cg,cg*(ec[0]/ec[1])**.25]
        cache={}
        def at(x):
            key=tuple(x)
            if key not in cache:cache[key]=evaluate(ec,x)
            return cache[key]
        def residual(x):return s.violations(at(x),margin=.03)
        fit=least_squares(residual,seed,bounds=(low,high),x_scale=[1,1,2,5,5],diff_step=2e-5,max_nfev=40,ftol=1e-8,xtol=1e-8,gtol=1e-8)
        p=at(fit.x)
        if closest is None or np.linalg.norm(s.violations(p))<np.linalg.norm(s.violations(closest)):closest=p
        entry=dict(seed=seed,x=fit.x.tolist(),nfev=fit.nfev,failures=s.failures(p));attempts.append(entry)
        for q in list(cache.values()):
            if s.failures(q):continue
            audited=audit_point(q)
            failed=s.failures(audited,require_sign_check=True)
            entry['audit_failures']=failed
            if not failed:return dict(ec_mhz=ec,status='validated_pass',point=audited,attempts=attempts,seconds=time.monotonic()-start)
            break
    return dict(ec_mhz=ec,status='no_validated_solution_found',point=None,closest=closest,attempts=attempts,seconds=time.monotonic()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--ec-step-mhz',type=int,default=10)
    parser.add_argument('--refine-from',type=Path)
    args=parser.parse_args()
    if args.ec_step_mhz<=0:parser.error('EC step must be positive')
    if not args.run:return
    policy();out=args.output;out.mkdir(parents=True,exist_ok=True)
    settings=dict(conditions=asdict(s.CONDITIONS),resonator_ghz=6.,impedance_ohm=50.,ec_step_mhz=args.ec_step_mhz,refine_from=str(args.refine_from) if args.refine_from else None,orientation='EC1 <= EC2, including diagonal',independent_readout_caps=True,workers=args.workers)
    atomic_json(out/'settings.json',settings)
    (out/'source_snapshot.py').write_text(Path(__file__).read_text(encoding='utf-8-sig'),encoding='utf-8')
    targets=[(a,b) for a in range(150,400,args.ec_step_mhz) for b in range(a,400,args.ec_step_mhz)]
    if args.refine_from:
        coarse=json.loads(args.refine_from.read_text(encoding='utf-8-sig'))
        good=[r['ec_mhz'] for r in coarse if r['status']=='validated_pass']
        targets=[ec for ec in targets if any(max(abs(ec[i]-q[i]) for i in (0,1))<=10 for q in good)]
        settings['refinement_rule']='2D neighborhoods within 10 MHz of coarse passing tuples; no global boundary guarantee'
        atomic_json(out/'settings.json',settings)
    rows=[json.loads(p.read_text(encoding='utf-8-sig')) for p in out.glob('ec_*.json')];done={tuple(r['ec_mhz']) for r in rows}
    def progress(phase):atomic_json(out/'progress.json',dict(phase=phase,total=len(targets),completed=len(rows),passed=sum(r['status']=='validated_pass' for r in rows),updated_utc=utc(),pid=os.getpid()))
    progress('running')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(solve,ec):ec for ec in targets if ec not in done}
        for future in as_completed(futures):
            ec=futures[future]
            try:row=future.result()
            except Exception as error:row=dict(ec_mhz=ec,status='execution_error',error=repr(error))
            atomic_json(out/f'ec_{ec[0]}_{ec[1]}.json',row);rows.append(row);progress('running')
            print(ec,row['status'],flush=True)
    atomic_json(out/'results.json',rows);progress('complete')

if __name__=='__main__':main()
