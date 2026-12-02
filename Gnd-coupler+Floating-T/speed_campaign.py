"""Launch an explicitly configured, bounded exact-duration coupler campaign."""

import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor, wait
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parent/'2Q-gate_XM')]
from studies.speed_sweep import family_worker, idle_splittings_mhz, speed_source_signature, write_json


def validate_config(config):
    """Validate the fields that control worker identity and deadline handling."""
    families=config['families']
    names=[family['name'] for family in families]
    if not names or len({name.casefold() for name in names})!=len(names):
        raise ValueError('Supply at least one family and give each a distinct name')
    for family in families:
        name=family['name']
        if not name or name.strip()!=name or name in {'.','..'} or any(char in name for char in '/\\:'):
            raise ValueError('A family name must be a single output directory name')
        idle_splittings_mhz(config,family)
    durations=config['durations_ns']
    if not durations or any(type(value) is not int or value<=0 for value in durations):
        raise ValueError('Supply positive integer hold durations in ns')
    if len(set(durations))!=len(durations):
        raise ValueError('Hold durations must be unique')
    search, overall=(config[key] for key in ('search_deadline_epoch','deadline_epoch'))
    if not (math.isfinite(search) and math.isfinite(overall) and search<=overall):
        raise ValueError('The finite search cutoff must be no later than the overall cutoff')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--benchmark',action='store_true',help='Run only the first requested point per tuple')
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    try:
        validate_config(config)
    except (KeyError,TypeError,ValueError) as error:
        parser.error(str(error))
    if args.benchmark:
        config['durations_ns']=config['durations_ns'][:1]
    output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    manifest=dict(config=config,source_signature=speed_source_signature(),benchmark=args.benchmark)
    path=output/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:
        raise ValueError('Inputs/source changed; choose a fresh output directory')
    write_json(path,manifest)
    failures=[]
    exhausted=[]
    began=time.time()
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(family_worker,config,family,str(output)):family['name'] for family in config['families']}
        previous={}
        while pending:
            done,_=wait(pending,timeout=30)
            for future in done:
                family=pending.pop(future)
                try:
                    result=future.result()
                    if result['budget_exhausted']:
                        exhausted.append(family)
                    print('FAMILY_FINISHED',json.dumps(result),flush=True)
                except Exception as error:
                    failures.append(dict(family=family,error=repr(error)))
                    print('FAMILY_FAILURE',family,repr(error),flush=True)
            for family in config['families']:
                status=output/family['name']/'status.json'
                if status.exists():
                    value=json.loads(status.read_text())
                    if value!=previous.get(family['name']):
                        print('STATUS',family['name'],json.dumps(value),flush=True)
                        previous[family['name']]=value
            write_json(output/'status.json',dict(stage='running' if pending else 'reporting',
                worker_status=previous,failures=failures,elapsed_seconds=time.time()-began))
    stage='partial' if failures or exhausted else 'complete'
    if args.benchmark:
        write_json(output/'benchmark-complete.json',dict(stage=stage,failures=failures,
                   budget_exhausted_families=exhausted,seconds=time.time()-began))
    else:
        from studies.speed_report import generate
        report=generate(output)
        write_json(output/'status.json',dict(stage=stage,report=str(report),failures=failures,
                                            budget_exhausted_families=exhausted,
                                            elapsed_seconds=time.time()-began))
        print('REPORT_COMPLETE',str(report),flush=True)
    return int(bool(failures))


if __name__=='__main__':
    raise SystemExit(main())
