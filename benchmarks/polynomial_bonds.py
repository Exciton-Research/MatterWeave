"""GROMOS and quartic/exponential bonds, independent decimal laws and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import nextafter
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_polynomial_bonds import models,STYLES,write_data,decimal_radial
from tests.test_angle_extensions import system


def profiles():
    g,q=models()
    return (('gromos',g),('gromos-signed',replace(g,coefficients=((1,-.4,1.2),))),
        ('gromos-negative-reference',replace(g,coefficients=((1,.4,-1.2),))),('quartic-exp',q),
        ('quartic-no-exp',replace(q,coefficients=((1,1.2,.4,-.15,.12,0.,0.),))),
        ('signed-growing-exp',replace(q,coefficients=((1,1.2,0.,0.,0.,-.2,-.7),))))


def compare(args,label,p,bath='static',r=1.1,wound=False):
    name=label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system()
    s=replace(s,positions=((2.+r+(10. if wound else 0.),2.,2.),*s.positions[1:]));data=root/'molecule.data';write_data(data,p,s)
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0002,steps,data_file=data,
        pre_commands=('bond_style '+STYLES[type(p)][1],),fixes=fixes,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0002,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),np.max(abs(np.array(f.pressure_tensor)-t[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((name,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    record=dict(case=name,frames=len(frames),exact_restart=bool(steps),
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for label,p in profiles():
        for r in (0.,.1,.3,.8,1.1,nextafter(1.2,0.),1.2,nextafter(1.2,2.),1.7,2.3):
            actual=p._terms[0].radial(r);expected=decimal_radial(p,r);error=max(abs(x-y) for x,y in zip(actual,expected))
            if error>3e-14:raise AssertionError(('independent',label,r,error))
            records.append(dict(case=label,radius=r,energy=actual[0],force=actual[1],max_error=error))
    return records


def audits(args):
    records=[]
    p=replace(models()[1],coefficients=((1,0.,0.,0.,0.,1e300,1.),));s=replace(system(),cell=Cell((2000.,)*3),positions=((800.,0.,0.),(0.,)*3,(2.,3.,4.)))
    root=args.out/'audit-exponential-underflow';root.mkdir(parents=True,exist_ok=True);write_data(root/'molecule.data',p,s)
    rows,atoms=reference(root,args.lmp,s,{},['pair_style zero 1000','pair_coeff * *'],.0002,0,data_file=root/'molecule.data',pre_commands=('bond_style quartic/exp',))
    native=evaluate(s,(p,));expected=decimal_radial(p,800.);relative=abs(native.energy/expected[0]-1)
    if rows[0,1]!=0. or not 0<native.energy or relative>5e-14:raise AssertionError('source exponential underflow audit')
    records.append(dict(case='exponential-underflow',raw_source_energy=float(rows[0,1]),native_energy=native.energy,analytic_energy=expected[0],relative_error=relative))
    p=models()[1];s=replace(system(),positions=((2.,2.,2.),(2.,2.,2.),(3.,3.,2.)))
    root=args.out/'audit-overlap-cusp';root.mkdir(parents=True,exist_ok=True);write_data(root/'molecule.data',p,s)
    rows,atoms=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0002,0,data_file=root/'molecule.data',pre_commands=('bond_style quartic/exp',))
    try:evaluate(s,(p,))
    except ValueError as error:message=str(error)
    else:raise AssertionError('overlap cusp must fail')
    records.append(dict(case='overlap-cusp',raw_source_energy=float(rows[0,1]),raw_source_max_force=float(np.max(abs(atoms[0][:,7:10]))),
        analytic_radial_force=decimal_radial(p,0.)[1],native_error=message))
    return records


def native_controls(args):
    rows=[];refinement=[];s=system()
    for p in models():
        label=STYLES[type(p)][0]
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*3)),('body',dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0002,steps=8,pressure=True,**params,**controls))
                name='ensemble-'+label+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)))
            e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',label,drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for label,p in profiles():
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
        for i,r in enumerate((.2,.8,1.1,1.2,1.5,2.,2.7)):rows.append(compare(args,label+'-scan-'+str(i),p,r=r))
    for p in models():rows.append(compare(args,STYLES[type(p)][0]+'-wound',p,wound=True))
    rows.append(compare(args,'gromos-overlap',models()[0],r=0.))
    p=replace(models()[1],coefficients=((1,0.,.4,.1,.2,0.,0.),));rows.append(compare(args,'quartic-stationary-overlap',p,r=0.))
    native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),numerical_audits=audits(args),native_ensembles=native,refinement=refinement,
        exact_continuations=sum(row['exact_restart'] for row in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
