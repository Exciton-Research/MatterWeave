"""Typed molecular bending trajectories, analytic laws and energy refinement."""

import argparse
from dataclasses import replace
import json
from math import atan2,cos,degrees,hypot,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import (Cell,CosineSquaredAngles,CosineDeltaAngles,FourierAngles,IsotropicNPT,
                        NoseHoover,State,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.mixed_aspheres import continuation
from benchmarks.native_physics import reference
from tests.test_angle_models import models,system


def energy_reference(state,model):
    parameters={row[0]:row[1:] for row in model.coefficients}
    energy=0.
    for i,j,k,label in model.angles:
        a,b=state.displacement(i,j),state.displacement(k,j)
        cross=(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
        theta=atan2(hypot(*cross),sum(x*y for x,y in zip(a,b)))
        coefficient,*values=parameters[label]
        if isinstance(model,CosineSquaredAngles):energy+=coefficient*(cos(theta)-cos(values[0]))**2
        elif isinstance(model,CosineDeltaAngles):energy+=coefficient*(1-cos(theta-values[0]))
        else:energy+=coefficient*(values[0]+values[1]*cos(theta)+values[2]*cos(2*theta))
    return energy


def compare(args,name,state,p):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    style=('cosine/squared' if isinstance(p,CosineSquaredAngles) else
           'cosine/delta' if isinstance(p,CosineDeltaAngles) else 'fourier')
    commands=['pair_style zero 3.5','pair_coeff * *','angle_style '+style]
    for label,*values in p.coefficients:
        if style!='fourier':values[-1]=degrees(values[-1])
        commands.append('angle_coeff '+str(label)+' '+' '.join(format(v,'.17g') for v in values))
    dt,steps=.0005,20
    rows,atoms=reference(root,args.lmp,state,dict(angles=p.angles),commands,dt,steps)
    frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
        types=state.types,potentials=[p],dt=dt,steps=steps,pressure=True))
    maximum=np.zeros(5);same=np.zeros(4);analytic=0.
    for f,row,a in zip(frames,rows,atoms):
        maximum=np.maximum(maximum,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))])
        parsed=replace(state,positions=a[:,1:4],velocities=a[:,4:7])
        actual=evaluate(parsed,[p],virial=True)
        kinetic=[sum(m*v[i]*v[j] for m,v in zip(state.masses,parsed.velocities))
            for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
        same=np.maximum(same,[abs(actual.energy-row[1]),np.max(abs(np.asarray(actual.forces)-a[:,7:10])),
            np.max(abs((np.asarray(actual.virial)+kinetic)/state.cell.volume-row[5:11])),
            abs(actual.energy-energy_reference(parsed,p))])
        analytic=max(analytic,abs(f.potential_energy-energy_reference(replace(state,positions=f.positions),p)))
    if max(maximum)>3e-12 or max(same)>3e-12 or analytic>3e-14:
        raise AssertionError(('molecular angle source',name,maximum,same,analytic))
    continuation(args.out/(name+'.npz'),frames)
    record=dict(case=name,source_style=style,frames=len(frames),exact_restart=True,
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_pressure'),map(float,maximum))),
        **dict(zip(('same_energy','same_force','same_pressure','same_analytic_energy'),map(float,same))),
        analytic_energy_error=analytic)
    print(json.dumps(record),flush=True);return record


def refinement(args,index,p):
    s=system();drifts=[]
    for dt in (.004,.002,.001):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],
            dt=dt,steps=round(.08/dt),pressure=True))
        energy=lambda f:f.potential_energy+f.kinetic_energy
        drifts.append(max(abs(energy(f)-energy(frames[0])) for f in frames))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.5<r<4.5 for r in ratios):raise AssertionError(('molecular angle refinement',index,drifts,ratios))
    for mode,extra in (('nvt',dict(nvt=NoseHoover(.1,.3))),
        ('npt',dict(npt=IsotropicNPT(temperature=.1,pressure=.001,tdamp=.3,pdamp=.7)))):
        cell=Cell(s.cell.lengths) if mode=='npt' else s.cell
        frames=list(periodic_md(s.positions,s.velocities,cell,masses=s.masses,potentials=[p],
            dt=.0005,steps=10,pressure=True,**extra))
        continuation(args.out/('model'+str(index)+'-'+mode+'.npz'),frames)
    record=dict(model=index,dt=[.004,.002,.001],duration=.08,max_energy_drifts=drifts,
        refinement_ratios=ratios,nvt_exact_restart=True,npt_exact_restart=True)
    print(json.dumps(record),flush=True);return record


def collinear():
    # Independent smooth limiting values and an explicitly nonsmooth case.
    cases=[]
    for theta in (0.,pi):
        s=State(range(3),(1.,)*3,((1.,0.,0.),(0.,)*3,((1. if theta==0 else -1.),0.,0.)),((0.,)*3,)*3)
        for cls in (CosineSquaredAngles,CosineDeltaAngles):
            for target in (0.,pi):
                p=cls(((0,1,2,1),),((1,.7,target),))
                actual=evaluate(s,[p])
                expected=(.7*(cos(theta)-cos(target))**2 if cls is CosineSquaredAngles else .7*(1-cos(theta-target)))
                error=max(abs(actual.energy-expected),max(abs(x) for row in actual.forces for x in row))
                if error>1e-15:raise AssertionError('collinear analytic angle')
                cases.append(dict(style=cls.__name__,theta=theta,theta0=target,error=error))
    p=CosineDeltaAngles(((0,1,2,1),),((1,.7,1.8),))
    try:evaluate(s,[p])
    except ValueError:pass
    else:raise AssertionError('collinear cosine-delta cusp must fail')
    return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    records=[];refinements=[]
    for index,p in enumerate(models(),1):
        for name,cell in (('orthogonal',Cell((8.,9.,10.))),('triclinic',system().cell),
            ('partial',Cell((8.,9.,10.),(.4,-.3,.2),(True,False,True))),
            ('open',Cell((8.,9.,10.),periodic=(False,)*3))):
            records.append(compare(args,'model'+str(index)+'-'+name,replace(system(),cell=cell),p))
        refinements.append(refinement(args,index,p))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial MOLECULE EXTRA-MOLECULE',
        comparisons=records,energy_refinement=refinements,collinear_limits=collinear(),
        conventions='Typed cosine/squared, cosine/delta and Fourier angle coefficients retain source K '
        'without a one-half factor; source equilibrium degrees convert explicitly to native radians. '
        'Two angle types with distinct parameters are compared in fixed orthogonal/triclinic, partially '
        'periodic and open cells. All Cartesian forces and six pressure components use finished native '
        'evaluation. Independent direct angular energy formulas and exact collinear limits are checked. '
        'Native cosine-delta uses an unclamped conservative derivative and rejects collinear interior-target '
        'cusps; source clamps sin(theta) to .001. Source trajectories here stay away from that clamp. '
        'Three second-order NVE refinements and 18 exact NVE/NVT/NPT continuations are present.'),indent=2)+'\n')


if __name__=='__main__':
    main()
