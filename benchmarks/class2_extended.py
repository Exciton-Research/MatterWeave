"""Class2/p6 and class2xe source controls, asymptotes, ensembles and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,exp,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,Class2XEAngles,Class2XEDihedrals,NoseHoover,IsotropicNPT,Langevin,State,evaluate
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from tests.test_class2 import state
from tests.test_class2_extended import models,SCHEMAS,write_data,torsion_reference


def compare(args,name,s,m,bath='nve'):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    style,kind,*_=SCHEMAS[type(m)];data=root/'molecule.data';write_data(data,m,s)
    # Test helpers write the small eight-unit fixture; replace the bounds when
    # checking stretched geometries in a larger source/native cell.
    text=data.read_text()
    for axis,length in zip('xyz',s.cell.lengths):text=text.replace(f'0 8 {axis}lo {axis}hi',f'0 {length:.17g} {axis}lo {axis}hi')
    data.write_text(text)
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    dt,steps=.0005,16
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],dt,steps,
        data_file=data,pre_commands=(kind[:-1].lower()+'_style '+style,),fixes=fixes,record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=(m,),dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors)>1e-10:raise AssertionError((name,errors))
    continuation(root/'restart.npz',frames)
    result=dict(case=name,source_style=style,bath=bath,frames=len(frames),exact_restart=True,
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def isolated(m,active):
    fields={'coefficients':list(m.coefficients)}
    style,kind,angles,groups=SCHEMAS[type(m)]
    if active!='coefficients':
        fields['coefficients']=[(r[0],*(v if i in angles else 0. for i,v in enumerate(r[1:]))) for r in m.coefficients]
    for field,section,token,indices in groups:
        if field==active:continue
        rows=[]
        for row in getattr(m,field):
            if type(m) is Class2XEAngles:
                keep=(1,2,3) if field=='bond_bond' else (2,3,4,5)
            elif type(m) is Class2XEDihedrals:
                keep={'middle_bond_torsion':(0,4),'end_bond_torsion':(0,1,8,9),
                    'angle_torsion':(6,7),'angle_angle_torsion':(1,2),'bond_bond13':(1,2,3)}[field]
            else:keep=(1,2) if field=='bond_bond' else (2,3)
            rows.append((row[0],*(v if i in keep else 0. for i,v in enumerate(row[1:]))))
        fields[field]=tuple(rows)
    return replace(m,**fields)


def independent():
    rows=[]
    for r1,r2,theta in product((.8,1.,2.,20.),(.9,1.2,3.),(.7,1.1,2.2)):
        s=State((0,1,2),(1.,)*3,((r1,0.,0.),(0.,0.,0.),(r2*cos(theta),r2*sin(theta),0.)),((0.,)*3,)*3)
        m=Class2XEAngles(((0,1,2,1),),((1,.9,.8,-.1,.2),),bond_bond=((1,.4,1.3,1.,1.),),
            bond_angle=((1,.3,-.2,.8,1.1,1.,1.),))
        d=theta-.9;a,b=1-exp(-1.3*(r1-1)),1-exp(-1.3*(r2-1))
        coupling=.3*(1-exp(-.8*(r1-1)))-.2*(1-exp(-1.1*(r2-1)))
        energy=.8*d*d-.1*d**3+.2*d**4+.4*a*b+coupling*d
        radial=.4*1.3*exp(-1.3*(r1-1))*b+.3*.8*exp(-.8*(r1-1))*d
        angular=1.6*d-.3*d*d+.8*d**3+coupling
        actual=evaluate(s,(m,));error=max(abs(actual.energy-energy),abs(actual.forces[0][0]+radial),abs(actual.forces[0][1]-angular/r1))
        if error>4e-15:raise AssertionError(('Class II independent angle',error))
        rows.append(dict(r1=r1,r2=r2,theta=theta,energy=energy,max_error=error))
    return rows


def native_runs(args):
    refinements=[];ensembles=[];s=state()
    for m in models():
        name=type(m).__name__;drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=(m,),dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames]
            drifts.append(max(abs(v-energies[0]) for v in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.5<r<4.5 for r in ratios):raise AssertionError(('extended Class II refinement',name,drifts,ratios))
        refinements.append(dict(model=name,max_energy_drifts=drifts,refinement_ratios=ratios))
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),
                ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),
                    dt=.0005,steps=8,pressure=True,**geometry,**control))
                continuation(args.out/f'ensemble-{name}-{kind}-{bath}.npz',frames)
                ensembles.append(dict(model=name,kind=kind,bath=bath,exact_restart=True))
    return refinements,ensembles


def analytic_torsions():
    results=[]
    for r1,r2,r3,phi in product((.8,2.),(.9,1.7),(.7,2.3),(-1.1,.4,2.2)):
        s,m,energy,force=torsion_reference(r1,r2,r3,phi);actual=evaluate(s,(m,))
        error=max(abs(actual.energy-energy),abs(actual.forces[0][0]-force[0]),abs(actual.forces[0][2]-force[1]))
        if error>4e-16:raise AssertionError(('independent XE torsion',error))
        results.append(dict(r1=r1,r2=r2,r3=r3,phi=phi,energy=energy,max_error=error))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for m in models():
        name=type(m).__name__;style,kind,angles,groups=SCHEMAS[type(m)]
        for active in ('full','coefficients')+tuple(g[0] for g in groups):
            selected=m if active=='full' else isolated(m,active)
            for bath in ('nve','nvt','npt'):rows.append(compare(args,name+'-'+active+'-'+bath,state(),selected,bath))
        if type(m) is not Class2XEDihedrals:
            for factor in (1.001,2.,4.):
                s=state();x=list(s.positions);x[0]=tuple(b+factor*(a-b) for a,b in zip(x[0],x[1]))
                rows.append(compare(args,name+'-stretch-'+str(factor),replace(s,positions=x,cell=Cell((32.,)*3)),m))
    refinement,ensembles=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,analytic_angles=independent(),analytic_torsions=analytic_torsions(),refinement=refinement,native_ensembles=ensembles,
        exact_continuations=len(rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
