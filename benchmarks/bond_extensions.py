"""Extended bond source controls, FENE core offsets and stable tail checks."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import log,pi,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (GeneralizedFENEBonds,GaussianBonds,NoseHoover,IsotropicNPT,Langevin,State,Cell,evaluate)
from matterweave.bond_extensions import repulsive_nm
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from tests.test_bond_extensions import system,models,SCHEMAS,write_data,reference_law


def correction(s,m):
    if type(m) is not GeneralizedFENEBonds:return 0.
    _,k,maximum,depth,minimum,n,a=m.coefficients[0]
    return sum(depth for i,j,t in m.bonds if sum(v*v for v in s.displacement(i,j))<minimum*minimum)


def compare(args,m,label='full',bath='nve',state=None,steps=16):
    name=type(m).__name__+'-'+label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=system() if state is None else state;style,_=SCHEMAS[type(m)];data=root/'molecule.data';write_data(data,m,s)
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    dt=.0005
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],dt,steps,
        data_file=data,pre_commands=('bond_style '+style,),fixes=fixes,record_cells=True,independent_thermo=True,
        special='special_bonds lj/coul 0 1 1')
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7);raw=0.;corrections=[]
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        source=replace(s,positions=a[:,1:4],cell=cell);shift=correction(source,m);corrections.append(shift)
        current=f.settings.cell or Cell(f.settings.box);raw=max(raw,abs(f.potential_energy-t[1]))
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]-shift),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>3e-10:raise AssertionError((name,errors))
    (root/'energy-correction.json').write_text(json.dumps(corrections)+'\n')
    if steps:continuation(root/'restart.npz',frames)
    result=dict(case=name,frames=len(frames),exact_restart=bool(steps),max_raw_energy_difference=raw,
        core_active_counts=sorted(set(round(v/m.coefficients[0][3]) for v in corrections)) if type(m) is GeneralizedFENEBonds else None,
        max_errors=dict(zip(('position','velocity','force','corrected_energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def independent():
    rows=[]
    for m,r in product(models(),(.8,1.1,1.4)):
        pair=replace(m,bonds=((0,1,1),));s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2)
        actual=evaluate(s,(pair,));energy,force=reference_law(m,r)
        error=max(abs(actual.energy-energy)/max(1,abs(energy)),abs(actual.forces[0][0]-force)/max(1,abs(force)))
        if error>3e-14:raise AssertionError(('manual bond law',type(m).__name__,r,error))
        rows.append(dict(model=type(m).__name__,radius=r,energy=energy,force=force,scaled_error=error))
    return rows


def stable_limits():
    rows=[]
    for n,m,r in product((12.,6.000000000001),(6.,),(.7,1.1*(1-1e-8),1.1*(1-1e-12))):
        actual=repulsive_nm(r,.4,1.1,n,m)
        with localcontext() as ctx:
            ctx.prec=90;dn,dm,dr,minimum,depth=map(Decimal.from_float,(n,m,r,1.1,.4))
            first=(dn*(minimum/dr).ln()).exp();second=(dm*(minimum/dr).ln()).exp()
            expected=(float(depth*(dm*first-dn*second)/(dn-dm)+depth),float(depth*dn*dm/(dn-dm)/dr*(first-second)))
        relative=max(abs(a-b)/abs(b) for a,b in zip(actual,expected))
        if relative>3e-13:raise AssertionError(('stable generalized core',n,m,r,relative))
        rows.append(dict(n=n,m=m,radius=r,energy=expected[0],force=expected[1],relative_error=relative))
    p=GaussianBonds(((0,1,1),),((1,.2,((.3,.4,1.),)),))
    s=State((0,1),(1.,)*2,((50.,0.,0.),(0.,)*3),((0.,)*3,)*2)
    actual=evaluate(s,(p,));energy=-.2*log(.3/(.4*sqrt(pi/2)))+.4*(49/.4)**2;force=-.8*49/.4**2
    errors=dict(energy=abs(actual.energy-energy),force=abs(actual.forces[0][0]-force))
    if max(errors.values())>2e-12:raise AssertionError(('Gaussian far tail',errors))
    return rows,dict(radius=50.,energy=energy,force=force,max_errors=errors)


def native_runs(args):
    s=system();records=[];refinement=[]
    for m in models():
        name=type(m).__name__
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),
                ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),
                    dt=.0005,steps=8,pressure=True,**geometry,**control))
                case=f'ensemble-{name}-{kind}-{bath}';continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('bond energy refinement',name,drifts,ratios))
        refinement.append(dict(model=name,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for m in models():
        for bath in ('nve','nvt','npt'):rows.append(compare(args,m,bath=bath))
        for radius in (.8,1.,1.15,1.4,1.85):
            s=system();x=list(s.positions);x[0]=(x[1][0]-radius,x[1][1],x[1][2])
            rows.append(compare(args,m,label='static-'+str(radius),state=replace(s,positions=x),steps=0))
    for n,m in ((12.,6.),(2.,6.)):
        p=replace(models()[0],coefficients=((1,2.,2.4,.2,1.15,n,m),))
        for bath in ('nve','nvt','npt'):rows.append(compare(args,p,label=f'powers-{n}-{m}',bath=bath))
    p=replace(models()[-1],coefficients=((1,.2,((.3,.4,1.2),)),))
    for bath in ('nve','nvt','npt'):rows.append(compare(args,p,label='single-Gaussian',bath=bath))
    for p,radius,label,velocity in ((models()[0],1.1501,'core-crossing',None),(models()[3],1.7999,'cutoff-crossing',(-.2,0.,0.))):
        s=system();x=list(s.positions);x[0]=(x[1][0]-radius,x[1][1],x[1][2]);v=list(s.velocities)
        if velocity is not None:v[0]=velocity
        for bath in ('nve','nvt','npt'):rows.append(compare(args,p,label=label,bath=bath,state=replace(s,positions=x,velocities=v)))
    ensembles,refinement=native_runs(args);cores,tail=stable_limits()
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),stable_cores=cores,gaussian_tail=tail,native_ensembles=ensembles,
        refinement=refinement,exact_continuations=sum(v['exact_restart'] for v in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
