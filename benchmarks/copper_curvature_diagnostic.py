#!/usr/bin/env python3
"""Post hoc static diagnosis of the Cu curvature-increment sensitivity."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks import copper_response as experiment
from benchmarks.native_physics import write_data
from benchmarks.research_followup import digest,write_json
from matterweave import Cell,State
from matterweave.array_eam import _ArrayTable


INCREMENTS=(1e-3,3e-4,1e-4,3e-5,1e-5,3e-6,1e-6)


def selections(data):
    oracle=json.loads((data/'oracle.json').read_text());selected=[]
    for label,condition,later in (('cold','u3-N108-T300',False),('warm','u3-N108-T600',False),
            ('warm-later','u3-N108-T600',True),('mishin','mishin-N864-T600',False)):
        candidates=[r for r in oracle['results'] if condition in r['case'] and (not later or r['step']>0)]
        def score(row):
            with np.load(data/'raw'/row['case']/'curvature-configurations.npz') as arrays:volume=float(np.prod(arrays['lengths']))
            return abs(row['native']['1e-05']['curvature']-row['native']['0.0001']['curvature'])/volume
        row=max(candidates,key=score)
        selected.append(dict(label=label,case=row['case'],step=row['step'],selection_score_eV_per_A3=score(row)))
    return selected


def cutoff_terms(model,positions,lengths):
    i,j=np.triu_indices(len(positions),1);delta=positions[i]-positions[j]
    delta-=lengths*np.rint(delta/lengths);r=np.linalg.norm(delta,axis=1)
    inside=r<model.cutoff
    density,_=_ArrayTable(model._density[0]).at(r[inside])
    rho=np.bincount(np.concatenate((i[inside],j[inside])),weights=np.tile(density,2),minlength=len(positions))
    _,embedding_prime=_ArrayTable(model._embedding[0]).at(rho)
    density_value,density_prime=model._density[0].at(model.cutoff)
    pair_value,pair_prime=model._pair[0].at(model.cutoff)
    phi=pair_value/model.cutoff;phi_prime=(pair_prime-phi)/model.cutoff
    closest=np.argsort(abs(r-model.cutoff))[:8]
    # Linearize only pairs that can cross the cutoff in this sweep.
    near=abs(r-model.cutoff)<2*model.cutoff*max(INCREMENTS)
    ii,jj,d=i[near],j[near],delta[near]
    coefficient=(embedding_prime[ii]+embedding_prime[jj])*density_prime+phi_prime
    constant=(embedding_prime[ii]+embedding_prime[jj])*density_value+phi
    terms={}
    for h in INCREMENTS:
        values=[];counts=[]
        for gamma in (-h,0.,h):
            moved=d.copy();moved[:,0]+=gamma*d[:,1]
            gap=np.linalg.norm(moved,axis=1)-model.cutoff
            counts.append(int(np.count_nonzero(gap<0)))
            values.append(float(np.sum((constant+coefficient*gap)*(gap<0))))
        terms[str(h)]=dict(linearized_cutoff_curvature_eV=(values[2]-2*values[1]+values[0])/h**2,
            near_cutoff_pair_counts=counts)
    return dict(cutoff_A=model.cutoff,density_at_cutoff=density_value,density_derivative_at_cutoff=density_prime,
        pair_energy_at_cutoff_eV=phi,pair_derivative_at_cutoff_eV_per_A=phi_prime,
        closest_pairs=[dict(i=int(i[k]),j=int(j[k]),distance_A=float(r[k]),gap_A=float(r[k]-model.cutoff),
            energy_radial_derivative_inside_cutoff_eV_per_A=float((embedding_prime[i[k]]+embedding_prime[j[k]])*density_prime+phi_prime)) for k in closest],
        increments=terms,note='First-order energy continuation near the cutoff, with embedding derivatives frozen at the central configuration. Diagnostic only; no potential or trajectory is modified.')


def run(data,out,lmp):
    out.mkdir(parents=True,exist_ok=False)
    p=json.loads(experiment.PROTOCOL.read_text());plan=selections(data)
    write_json(out/'protocol.json',dict(selection='Post hoc maxima of the absolute 1e-5 minus 1e-4 curvature change per volume, within cold u3, warm u3, warm u3 noninitial boundaries, and Mishin groups.',
        cases=plan,increments=list(INCREMENTS),energy_gate_eV=1e-7,oracle_sha256=digest(data/'oracle.json'),
        helper_sha256=digest(__file__),lammps_sha256=digest(lmp),scope='Static explanation of observed increment sensitivity, selected after the registered study. No new trajectories, independent replicas, error bound on an ensemble mean, or corrected production estimator.'))
    results=[];artifacts={}
    for selected in plan:
        raw=data/'raw'/selected['case'];folder=out/selected['label'];folder.mkdir()
        with np.load(raw/'curvature-configurations.npz') as arrays:
            index=arrays['steps'].tolist().index(selected['step']);positions=arrays['positions'][index];lengths=arrays['lengths']
        cell=Cell(tuple(lengths));model_name='mishin' if 'mishin' in selected['case'] else 'u3'
        spec=p['models'][model_name];potential=(lammps_potentials()/spec['file']).resolve()
        model=experiment.prior.load_model(potential,spec);commands=[];native={}
        for k,h in enumerate(INCREMENTS):
            native[str(h)]=experiment.shear_curvature(model,(1,)*len(positions),h)(positions,cell)
            for sign,gamma in enumerate((-h,0.,h)):
                f=np.eye(3);f[0,1]=gamma;name=f'state-{k}-{sign}.data'
                state=State(tuple(range(len(positions))),(63.55,)*len(positions),positions@f.T,
                    np.zeros_like(positions),Cell(cell.lengths,(gamma*cell.lengths[1],0.,0.)),types=(1,)*len(positions))
                write_data(folder/name,state,{})
                commands+=['clear','units metal','atom_style full','boundary p p p',f'read_data {name}',
                    *experiment.prior.pair_commands(potential,spec),'neighbor .3 bin',
                    'thermo_style custom step pe','thermo_modify norm no format float %.17g','run 0']
        (folder/'in.run').write_text('\n'.join(commands)+'\n',encoding='ascii')
        completed=subprocess.run([str(lmp),'-in','in.run','-log','none'],cwd=folder,capture_output=True,text=True,timeout=180)
        (folder/'screen.txt').write_text(completed.stdout+completed.stderr,encoding='ascii')
        if completed.returncode:raise ValueError('static diagnostic source run failed')
        energies=[];reading=False
        for line in completed.stdout.splitlines():
            fields=line.split()
            if fields==['Step','PotEng']:reading=True
            elif fields[:2]==['Loop','time']:reading=False
            elif reading and len(fields)==2 and fields[0]=='0':energies.append(float(fields[1]))
        if len(energies)!=3*len(INCREMENTS):raise ValueError('static diagnostic observations incomplete')
        increments={};maximum=0.
        cutoff=cutoff_terms(model,positions,lengths)
        for k,h in enumerate(INCREMENTS):
            minus,center,plus=energies[3*k:3*k+3];value=native[str(h)]
            native_energies=[value['energy']+.5*h*h*value['curvature']-h*value['derivative'],value['energy'],
                value['energy']+.5*h*h*value['curvature']+h*value['derivative']]
            gap=max(abs(a-b) for a,b in zip(native_energies,(minus,center,plus)));maximum=max(maximum,gap)
            source=(plus-2*center+minus)/h**2;conversion=p['settings']['units']['GPa_per_eV_per_A3']/cell.volume
            increments[str(h)]=dict(native_GPa=value['curvature']*conversion,source_GPa=source*conversion,
                native_minus_source_GPa=(value['curvature']-source)*conversion,maximum_energy_difference_eV=gap,
                derivative_plus_virial_eV=value['derivative']+value['virial_xy'],
                linearized_cutoff_GPa=cutoff['increments'][str(h)]['linearized_cutoff_curvature_eV']*conversion,
                source_energies_eV=[minus,center,plus])
        result=dict(selected,model=model_name,volume_A3=cell.volume,increments=increments,cutoff=cutoff,
            maximum_energy_difference_eV=maximum,passed=maximum<1e-7)
        results.append(result)
        for path in sorted(folder.iterdir()):
            if path.suffix in ('.data','.txt'):
                compressed=path.with_name(path.name+'.gz');compressed.write_bytes(gzip.compress(path.read_bytes(),mtime=0));path.unlink()
    for path in sorted(out.rglob('*')):
        if path.is_file():artifacts[str(path.relative_to(out))]=digest(path)
    report=dict(passed=all(r['passed'] for r in results),static_energy_evaluations=len(plan)*len(INCREMENTS)*3,
        results=results,artifacts=artifacts,helper_sha256=digest(__file__),source_oracle_sha256=digest(data/'oracle.json'),
        note='All frozen energy discrepancies are retained. Curvature differences amplify energy cancellation at small increments. Static agreement and a few selected configurations do not establish convergence of a sampled modulus.')
    write_json(out/'results.json',report)
    if not report['passed']:raise ValueError('static diagnostic energy gate failed')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,default=experiment.ROOT/'benchmarks/results/copper-response')
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--lmp',type=Path,required=True)
    args=parser.parse_args();r=run(args.data.resolve(),args.out.resolve(),args.lmp.resolve())
    print('Static diagnostic:',r['static_energy_evaluations'],'energies, passed:',r['passed'])
