#!/usr/bin/env python3
"""Write soft-core activation observations and an exponential-average estimate."""

import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path

from matterweave import Cell,energy_perturbation,free_energy_difference
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path(__file__).with_name('softcore_lj.json'));parser.add_argument('--out',type=Path,required=True);parser.add_argument('--temperature',type=float,default=.7);parser.add_argument('--activation',type=float,default=.4);args=parser.parse_args();run=read_run(args.input);s=run.state;reference=tuple(run.potentials);perturbed=tuple(replace(p,activation=args.activation) for p in reference);observations=[];geometry={} if s.semiaxes is None else dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
    for frame in periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=reference,dt=run.dt,steps=run.steps,**geometry):
        state=replace(s,positions=tuple(map(tuple,frame.positions)),velocities=tuple(map(tuple,frame.velocities)),cell=frame.settings.cell or Cell(frame.settings.box),**(dict(quaternions=frame.quaternions,angular_momenta=frame.angular_momenta) if s.semiaxes is not None else {}));observations.append(energy_perturbation(state,reference,perturbed,args.temperature))
    result=dict(observations=[asdict(value) for value in observations],free_energy_difference=free_energy_difference((value.delta_energy for value in observations),args.temperature));args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
