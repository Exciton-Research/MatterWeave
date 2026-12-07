#!/usr/bin/env python3
"""Benchmark the new derivatives on all 72 earlier static source controls."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks.copper_ensemble_curvature import FrozenShear
from benchmarks import copper_response as earlier
from benchmarks.research_followup import digest,write_json
from matterweave import Cell


def run(data,out):
    out.mkdir(parents=True,exist_ok=False)
    p=json.loads(earlier.PROTOCOL.read_text());oracle=json.loads((data/'oracle.json').read_text())
    evidence=json.loads((data/'evidence.json').read_text());inputs={};results=[]
    h=1e-4;conversion=p['settings']['units']['GPa_per_eV_per_A3'];bar=p['settings']['units']['lammps_bar_per_eV_per_A3']
    for row in oracle['results']:
        config=data/'raw'/row['case']/'curvature-configurations.npz';relative=str(config.relative_to(data))
        if digest(config)!=evidence['artifacts'][relative]:raise ValueError('earlier configuration changed')
        inputs[relative]=digest(config)
        with np.load(config) as arrays:
            positions=arrays['positions'][arrays['steps'].tolist().index(row['step'])];cell=Cell(tuple(arrays['lengths']))
        model_name='mishin' if 'mishin' in row['case'] else 'u3';spec=p['models'][model_name]
        potential=lammps_potentials()/spec['file']
        if digest(potential)!=spec['sha256']:raise ValueError('potential changed')
        model=earlier.prior.load_model(potential,spec)
        curve=FrozenShear(model,positions,cell).sweep([.001,.0003,.0001,.00003,.00001],[.0003,.001,.003,.01,.03])
        relative=f'oracle/{row["case"]}/{row["step"]}/screen.txt';stored=evidence['storage'].get(relative,relative)
        payload=(data/stored).read_bytes();payload=gzip.decompress(payload) if stored!=relative else payload
        if hashlib.sha256(payload).hexdigest()!=evidence['artifacts'][relative]:raise ValueError('earlier source screen changed')
        inputs[relative]=hashlib.sha256(payload).hexdigest()
        rows=[];reading=False
        for line in payload.decode('ascii').splitlines():
            fields=line.split()
            if fields[:2]==['Step','PotEng']:reading=True
            elif fields[:2]==['Loop','time']:reading=False
            elif reading and len(fields)==4 and fields[0]=='0':rows.append(list(map(float,fields)))
        if len(rows)!=3:raise ValueError('source observations incomplete')
        source_first=[-r[2]/bar*cell.volume for r in rows]
        source_virial_curvature=(source_first[2]-source_first[0])/(2*h)
        delta=dict(center_energy_eV=curve['energy_eV']-rows[1][1],conjugate_virial_eV=curve['derivative_eV']-source_first[1],
            energy_curvature_GPa=(curve['energy_curvature_eV']['0.0001']-row['source_curvature_eV'])/cell.volume*conversion,
            virial_curvature_GPa=(curve['virial_curvature_eV']['0.0001']-source_virial_curvature)/cell.volume*conversion)
        passed=all(abs(delta[k])<limit for k,limit in (('center_energy_eV',1e-7),('conjugate_virial_eV',1e-7),('energy_curvature_GPa',.02),('virial_curvature_GPa',.02)))
        results.append(dict(case=row['case'],step=row['step'],model=model_name,volume_A3=cell.volume,curve=curve,
            source_conjugate_derivatives_eV=source_first,source_virial_curvature_eV=source_virial_curvature,differences=delta,passed=passed))
    if len(results)!=72:raise ValueError('all earlier static configurations required')
    report=dict(passed=all(r['passed'] for r in results),configurations=72,results=results,input_original_sha256=inputs,
        source_oracle_sha256=digest(data/'oracle.json'),program_sha256=digest(__file__),
        derivative_helper_sha256=digest(earlier.ROOT/'benchmarks/copper_ensemble_curvature.py'),
        maximum_differences={key:max(abs(r['differences'][key]) for r in results) for key in results[0]['differences']},
        limits=dict(center_energy_eV=1e-7,conjugate_virial_eV=1e-7,energy_curvature_GPa=.02,virial_curvature_GPa=.02),
        environment=dict(python=sys.version,numpy=np.__version__,extended_sum_mantissa_bits=np.finfo(np.longdouble).nmant),
        scope='Implementation preflight on all earlier archived static controls, not fresh production configurations or independent new replicas. Both energy and conjugate-virial curvature use the same simple-shear path and original potential. All increments and failures retained.')
    write_json(out/'results.json',report)
    if not report['passed']:raise ValueError('derivative implementation preflight failed')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,default=earlier.ROOT/'benchmarks/results/copper-response')
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();r=run(args.data.resolve(),args.out.resolve())
    print('Passed',r['configurations'],'archived static implementation checks:',r['maximum_differences'])
