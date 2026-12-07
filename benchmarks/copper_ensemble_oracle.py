#!/usr/bin/env python3
"""Systematic source energy and conjugate-virial controls at 64 primary states."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks import copper_ensemble as experiment
from benchmarks.copper_ensemble_case import ANALYSIS_PROTOCOL
from benchmarks.copper_ensemble_curvature import FrozenShear
from benchmarks.copper_confirmation_analysis import verify_case
from benchmarks.native_physics import write_data
from benchmarks.research_followup import digest,write_json
from matterweave import Cell,State


def source_case(data,case,out,lmp,p,ap):
    raw=data/'raw'/case['name'];verify_case(raw)
    with np.load(raw/'configurations.npz') as arrays:
        step=round(64/p['settings']['dt_ps']);index=arrays['steps'].tolist().index(step)
        positions=arrays['positions'][index];lengths=arrays['lengths']
    spec=p['models'][case['model']];potential=(lammps_potentials()/spec['file']).resolve()
    if digest(potential)!=spec['sha256']:raise ValueError('potential differs')
    cell=Cell(tuple(lengths));model=experiment.prior.load_model(potential,spec)
    frozen=FrozenShear(model,positions,cell,max(ap['energy_increments']),max(ap['shell_halfwidths_A']))
    commands=[];native=[]
    for k,h in enumerate(ap['energy_increments']):
        for sign,gamma in enumerate((-h,0.,h)):
            deformation=np.eye(3);deformation[0,1]=gamma;name=f'state-{k}-{sign}.data'
            state=State(tuple(range(len(positions))),(63.55,)*len(positions),positions@deformation.T,
                np.zeros_like(positions),Cell(cell.lengths,(gamma*cell.lengths[1],0.,0.)),types=(1,)*len(positions))
            write_data(out/name,state,{})
            value=frozen.evaluate(gamma);native.append(dict(energy=value['energy'],derivative=value['first']))
            commands+=['clear','units metal','atom_style full','boundary p p p',f'read_data {name}',
                *experiment.prior.pair_commands(potential,spec),'neighbor .3 bin','compute pv all pressure NULL virial',
                'thermo_style custom step pe c_pv[4]','thermo_modify norm no format float %.17g','run 0']
    (out/'in.run').write_text('\n'.join(commands)+'\n',encoding='ascii')
    run=subprocess.run([str(lmp),'-in','in.run','-log','none'],cwd=out,capture_output=True,text=True,timeout=180)
    (out/'screen.txt').write_text(run.stdout+run.stderr,encoding='ascii')
    if run.returncode:raise ValueError('systematic source static run failed')
    source=[];reading=False;bar=p['settings']['units']['lammps_bar_per_eV_per_A3']
    for line in run.stdout.splitlines():
        fields=line.split()
        if fields[:2]==['Step','PotEng']:reading=True
        elif fields[:2]==['Loop','time']:reading=False
        elif reading and len(fields)==3 and fields[0]=='0':source.append(dict(energy=float(fields[1]),derivative=-float(fields[2])/bar*cell.volume))
    if len(source)!=15:raise ValueError('all fifteen static source observations required')
    differences=[dict(energy=a['energy']-b['energy'],derivative=a['derivative']-b['derivative']) for a,b in zip(native,source)]
    maximum_energy=max(abs(r['energy']) for r in differences);maximum_virial=max(abs(r['derivative']) for r in differences)
    sweep=frozen.sweep(ap['energy_increments'],ap['shell_halfwidths_A']);curvatures={}
    for k,h in enumerate(ap['energy_increments']):
        rows=source[3*k:3*k+3];conversion=p['settings']['units']['GPa_per_eV_per_A3']/cell.volume
        energy=(rows[2]['energy']-2*rows[1]['energy']+rows[0]['energy'])/h**2
        virial=(rows[2]['derivative']-rows[0]['derivative'])/(2*h)
        curvatures[str(h)]=dict(source_energy_GPa=energy*conversion,source_virial_GPa=virial*conversion,
            native_termwise_energy_GPa=sweep['energy_curvature_eV'][str(h)]*conversion,
            native_virial_GPa=sweep['virial_curvature_eV'][str(h)]*conversion)
    result=dict(case=case['name'],model=case['model'],step=step,volume_A3=cell.volume,native=native,source=source,
        differences=differences,maximum_energy_difference_eV=maximum_energy,maximum_potential_virial_difference_eV=maximum_virial,
        curvatures=curvatures,passed=bool(maximum_energy<ap['static_oracle']['energy_gate_eV'] and maximum_virial<ap['static_oracle']['potential_virial_gate_eV']),
        configuration_sha256=digest(raw/'configurations.npz'),source_case_sha256=digest(raw/'complete.json'))
    for path in sorted(out.iterdir()):
        if path.suffix in ('.data','.txt'):
            path.with_name(path.name+'.gz').write_bytes(gzip.compress(path.read_bytes(),mtime=0));path.unlink()
    return result


def run(data,lmp):
    p=json.loads(experiment.PROTOCOL.read_text());ap=json.loads(ANALYSIS_PROTOCOL.read_text());results=[]
    environment=json.loads((data/'environment.json').read_text())
    if environment['lammps_sha256']!=digest(lmp):raise ValueError('source executable differs from production')
    folder=data/'oracle';folder.mkdir(exist_ok=False)
    plan=[c for c in experiment.cases(p) if c.get('response')=='fluctuation']
    if len(plan)!=64:raise ValueError('all unstrained cases required')
    for case in plan:
        out=folder/case['name'];out.mkdir()
        try:result=source_case(data,case,out,lmp,p,ap)
        except Exception as error:result=dict(case=case['name'],passed=False,error=str(error))
        results.append(result);write_json(out/'result.json',result)
    artifacts={str(path.relative_to(data)):digest(path) for path in sorted(folder.rglob('*')) if path.is_file()}
    report=dict(passed=all(r['passed'] for r in results),configurations=64,energy_evaluations=960,results=results,
        artifacts=artifacts,program_sha256=digest(__file__),analysis_protocol_sha256=digest(ANALYSIS_PROTOCOL),lammps_sha256=digest(lmp),
        note='Every unstrained branch at its first primary configuration, all five increments. Same simple-shear energy and conjugate potential virial, not an interchange with a Green-strain Born tensor. All curvature differences retained; small-increment energy cancellation is not filtered out.')
    write_json(data/'oracle.json',report)
    if not report['passed']:raise ValueError('systematic static oracle failed; all outcomes retained')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--lmp',type=Path,required=True)
    args=parser.parse_args();r=run(args.data.resolve(),args.lmp.resolve());print('Passed',r['configurations'],'systematic static configurations and',r['energy_evaluations'],'source energy/virial evaluations.')
