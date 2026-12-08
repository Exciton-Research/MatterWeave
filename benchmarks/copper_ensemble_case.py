#!/usr/bin/env python3
"""Analyze one complete unstrained pair without inferring a partial cohort."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks import copper_ensemble as cohort
from benchmarks.copper_ensemble_curvature import FrozenShear
from benchmarks.copper_confirmation_analysis import verify_case
from benchmarks.copper_temperature_analysis import measurements,interval_rows
from benchmarks.research_followup import digest
from matterweave import Cell

ANALYSIS_PROTOCOL=cohort.ROOT/'benchmarks/protocols/copper-ensemble-analysis-protocol.json'
HELPERS=('benchmarks/copper_ensemble_case.py','benchmarks/copper_ensemble_curvature.py',
    'benchmarks/protocols/copper-ensemble-analysis-protocol.json')


def analyze_case(data,case,write=True):
    p=json.loads(cohort.PROTOCOL.read_text());ap=json.loads(ANALYSIS_PROTOCOL.read_text())
    if ap['md_protocol_sha256']!=digest(cohort.PROTOCOL):raise ValueError('analysis and production designs differ')
    if case not in cohort.cases(p) or case['ensemble']!='NVT' or case['amount']!=0:
        raise ValueError('a declared unstrained case is required')
    folder=data/'raw'/case['name'];receipt=verify_case(folder)
    if receipt['status']!='completed' or any(receipt.get(k)!=v for k,v in case.items()):raise ValueError('case identity differs')
    s=p['settings'];dt=s['dt_ps'];volume=None;results=[]
    with np.load(folder/'configurations.npz') as arrays:
        x=arrays['positions'];steps=arrays['steps'];lengths=arrays['lengths'];virials=arrays['virials']
    expected_steps=np.arange(round(s['nvt']['duration_ps']/p['configuration_ps'])+1)*round(p['configuration_ps']/dt)
    expected_virial_steps=np.arange(round(s['nvt']['duration_ps']/p['virial_ps'])+1)*round(p['virial_ps']/dt)
    if x.shape!=(81,case['particles'],3) or not np.array_equal(steps,expected_steps) or virials.shape!=(801,4) or not np.array_equal(virials[:,0],expected_virial_steps):
        raise ValueError('recorded configuration or potential-virial grid differs')
    if not np.isfinite(x).all() or not np.isfinite(virials).all():raise ValueError('nonfinite frozen observations')
    cell=Cell(tuple(lengths));volume=cell.volume
    if not np.all(virials[:,1]==virials[0,1]) or not np.isclose(virials[0,1],volume,rtol=1e-14,atol=0.):
        raise ValueError('unstrained reference volume changed')
    spec=p['models'][case['model']];potential=lammps_potentials()/spec['file']
    if digest(potential)!=spec['sha256']:raise ValueError('potential changed')
    model=cohort.prior.load_model(potential,spec);rows=measurements(folder/'energies.csv.gz')
    scalar={int(r['step']):r for r in rows};virial={int(r[0]):r for r in virials};energy_error=virial_error=0.
    for positions,step in zip(x,steps):
        value=FrozenShear(model,positions,cell,max(ap['energy_increments']),max(ap['shell_halfwidths_A'])).sweep(ap['energy_increments'],ap['shell_halfwidths_A'])
        energy_error=max(energy_error,abs(value['energy_eV']-scalar[int(step)]['potential']))
        virial_error=max(virial_error,abs(value['derivative_eV']+virial[int(step)][2]))
        results.append(dict(step=int(step),**value))
    if energy_error>1e-7 or virial_error>1e-7:raise ValueError('recorded energy or potential virial differs from frozen evaluation')
    windows={};conversion=s['units']['GPa_per_eV_per_A3']/volume;kbt=case['target']*s['units']['kb_eV_per_K']
    for name,start,end in (('full',64.,160.),('early',64.,112.),('late',112.,160.)):
        selected=[r for r in results if start<=r['step']*dt<end]
        w=virials[(virials[:,0]*dt>=start)&(virials[:,0]*dt<end),2]
        if len(selected)!=(48 if name=='full' else 24) or len(w)!=(480 if name=='full' else 240):raise ValueError('analysis window differs')
        fluctuation=-float(np.var(w,ddof=0))/kbt*conversion;centering=float(np.mean(w))**2/kbt*conversion
        pyy=float(np.mean([r['pyy'] for r in interval_rows(rows,dt,start,end)]))
        regular=float(np.mean([r['regular_eV'] for r in selected]))*conversion
        def estimates(affine):return dict(affine_GPa=affine,total_GPa=affine+fluctuation,green_total_GPa=affine+fluctuation+pyy)
        entry=dict(window_ps=[start,end],configurations=len(selected),virial_observations=len(w),
            fluctuation_GPa=fluctuation,centering_GPa=centering,normal_pressure_GPa=pyy,regular_GPa=regular,
            energy={},virial={},shell={})
        for h in map(str,ap['energy_increments']):
            entry['energy'][h]=estimates(float(np.mean([r['energy_curvature_eV'][h] for r in selected]))*conversion)
            entry['energy'][h]['bulk_affine_GPa']=float(np.mean([r['bulk_energy_curvature_eV'][h] for r in selected]))*conversion
            entry['energy'][h]['crossing_configurations']=sum(r['cutoff_crossing_pairs'][h]>0 for r in selected)
            entry['virial'][h]=estimates(float(np.mean([r['virial_curvature_eV'][h] for r in selected]))*conversion)
        for width in map(str,ap['shell_halfwidths_A']):
            correction=float(np.mean([r['cutoff_shell_eV'][width] for r in selected]))*conversion
            entry['shell'][width]=dict(estimates(regular+correction),boundary_GPa=correction,
                pair_observations=sum(r['cutoff_shell_pair_counts'][width] for r in selected))
        windows[name]=entry
    report=dict(case=case,volume_A3=volume,observations=results,windows=windows,
        source_case_receipt_sha256=digest(folder/'complete.json'),analysis_protocol_sha256=digest(ANALYSIS_PROTOCOL),
        helper_sha256={name:digest(cohort.ROOT/name) for name in HELPERS},
        maximum_frozen_energy_difference_eV=energy_error,maximum_recorded_virial_difference_eV=virial_error,
        note='One parent-level conditional record; cohort inference requires all 224 completed pairs and all 64 unstrained analyses. Population virial variance uses the dense 0.2-ps grid; curvature uses the common 2-ps grid. No increment selection.')
    if write:
        out=data/'curvature-cases';out.mkdir(exist_ok=True);path=out/(case['name']+'.json.gz')
        payload=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode('ascii')
        if path.exists():
            if gzip.decompress(path.read_bytes())!=payload:raise ValueError('refuse to replace a different case analysis')
        else:path.write_bytes(gzip.compress(payload,mtime=0))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--case',required=True)
    a=parser.parse_args();p=json.loads(cohort.PROTOCOL.read_text());case=next(c for c in cohort.cases(p) if c['name']==a.case)
    r=analyze_case(a.data.resolve(),case);print('Analyzed complete unstrained pair:',r['case']['name'])
