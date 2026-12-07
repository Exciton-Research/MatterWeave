#!/usr/bin/env python3
"""Recheck the post hoc static Cu diagnostic without rerunning dynamics."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks.copper_curvature_diagnostic import INCREMENTS,cutoff_terms,selections
from benchmarks import copper_response as experiment
from benchmarks.research_followup import digest,write_json
from matterweave import Cell


def verify(data,out):
    report=json.loads((out/'results.json').read_text());protocol=json.loads((out/'protocol.json').read_text())
    helper=experiment.ROOT/'benchmarks/copper_curvature_diagnostic.py'
    if not report['passed'] or report['static_energy_evaluations']!=84 or report['helper_sha256']!=digest(helper):raise ValueError('diagnostic identity differs')
    if protocol['helper_sha256']!=digest(helper) or protocol['oracle_sha256']!=digest(data/'oracle.json') or report['source_oracle_sha256']!=digest(data/'oracle.json'):
        raise ValueError('diagnostic input changed')
    if protocol['cases']!=selections(data) or protocol['increments']!=list(INCREMENTS):raise ValueError('selection or sweep changed')
    for name,wanted in report['artifacts'].items():
        if digest(out/name)!=wanted:raise ValueError('static observation changed: '+name)
    p=json.loads(experiment.PROTOCOL.read_text());maximum=0.
    if len(report['results'])!=4:raise ValueError('all selected configurations required')
    for selected,row in zip(protocol['cases'],report['results']):
        if any(row[k]!=v for k,v in selected.items()):raise ValueError('selected state changed')
        with np.load(data/'raw'/row['case']/'curvature-configurations.npz') as arrays:
            positions=arrays['positions'][arrays['steps'].tolist().index(row['step'])];lengths=arrays['lengths']
        cell=Cell(tuple(lengths));spec=p['models'][row['model']]
        if not row['passed'] or row['volume_A3']!=cell.volume:raise ValueError('configuration metadata differs')
        potential=lammps_potentials()/spec['file']
        if digest(potential)!=spec['sha256']:raise ValueError('potential changed')
        model=experiment.prior.load_model(potential,spec)
        if row['cutoff']!=cutoff_terms(model,positions,lengths):raise ValueError('cutoff calculation differs')
        screen=gzip.decompress((out/row['label']/'screen.txt.gz').read_bytes()).decode('ascii')
        energies=[];reading=False
        for line in screen.splitlines():
            fields=line.split()
            if fields==['Step','PotEng']:reading=True
            elif fields[:2]==['Loop','time']:reading=False
            elif reading and len(fields)==2 and fields[0]=='0':energies.append(float(fields[1]))
        if len(energies)!=21:raise ValueError('source energies incomplete')
        for k,h in enumerate(INCREMENTS):
            native=experiment.shear_curvature(model,(1,)*len(positions),h)(positions,cell)
            value=row['increments'][str(h)];source=energies[3*k:3*k+3]
            conversion=p['settings']['units']['GPa_per_eV_per_A3']/cell.volume
            source_curvature=(source[2]-2*source[1]+source[0])/h**2
            if value['source_energies_eV']!=source or value['native_GPa']!=native['curvature']*conversion or value['source_GPa']!=source_curvature*conversion:
                raise ValueError('static curvature reanalysis differs')
            if value['native_minus_source_GPa']!=(native['curvature']-source_curvature)*conversion or value['derivative_plus_virial_eV']!=native['derivative']+native['virial_xy'] or value['linearized_cutoff_GPa']!=row['cutoff']['increments'][str(h)]['linearized_cutoff_curvature_eV']*conversion:
                raise ValueError('static derivative diagnostic differs')
            reconstructed=[native['energy']+.5*h*h*native['curvature']-h*native['derivative'],native['energy'],
                native['energy']+.5*h*h*native['curvature']+h*native['derivative']]
            gap=max(abs(a-b) for a,b in zip(reconstructed,source));maximum=max(maximum,gap)
            if gap!=value['maximum_energy_difference_eV'] or gap>=protocol['energy_gate_eV']:raise ValueError('static energy gate differs')
    result=dict(passed=True,exact_static_reanalysis=True,static_energy_evaluations=84,artifacts_verified=len(report['artifacts']),
        maximum_energy_difference_eV=maximum,results_sha256=digest(out/'results.json'),helper_sha256=digest(helper),
        verifier_sha256=digest(__file__),source_oracle_sha256=digest(data/'oracle.json'),
        scope='Exact reanalysis of post hoc selected static configurations and all retained source energies; no trajectory rerun, uncertainty calibration or convergence bound on an ensemble mean.')
    write_json(out/'verification.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,default=experiment.ROOT/'benchmarks/results/copper-response')
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    print(verify(args.data.resolve(),args.out.resolve()))
