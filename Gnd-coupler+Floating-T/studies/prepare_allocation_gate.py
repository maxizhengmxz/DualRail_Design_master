"""Prepare a five-mode ON-calibration input for one matched allocation."""
import argparse,json
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'Gnd-coupler+Floating-T')]
from integrated_readout_range import frozen_model
from floating_coupler.model import FULL


def main():
    p=argparse.ArgumentParser();p.add_argument('--allocation',required=True)
    p.add_argument('--self-fraction',type=float,required=True);p.add_argument('--template',required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    allocation=json.loads(Path(a.allocation).read_text())
    physical=allocation['solutions'][str(float(a.self_fraction))]['physical']
    spec=json.loads(Path(a.template).read_text());model=frozen_model(physical)
    old=spec['five_config'];transmons=deepcopy(old['transmons'])
    for i,name in enumerate(FULL):transmons[name]['ec_ghz']=float(model.ec[i])
    links=[]
    for i,name in enumerate(FULL):
        for j in range(i+1,len(FULL)):
            if model.j[i,j]!=0:links.append(dict(from_=name,to=FULL[j],charge_coupling_ghz=float(model.j[i,j])))
    links=[{'from':row.pop('from_'),'to':row.pop('to'),**row} for row in links]
    spec['five_config']=dict(nodes=list(FULL),channel_selection=old['channel_selection'],
        transmons=transmons,electrostatics=dict(mode='strengths',links=links,
        channel_selection=old['channel_selection']),basis=old['basis'])
    spec['physical_hardware_source']=str(Path(a.allocation).resolve())
    spec['allocation_self_fraction']=a.self_fraction
    spec['allocation_coupler_own_minimum']=allocation['coupler_self_minimum']
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(spec,indent=2)+'\n')


if __name__=='__main__':main()
