"""CVFF and inversion laws: unchanged-source trajectories and analytic limits."""

import argparse
from dataclasses import replace
import json
from math import atan2,cos,degrees,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import (CVFFImpropers,UmbrellaImpropers,FourierImpropers,Cell,NoseHoover,
    IsotropicNPT,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.mixed_aspheres import continuation
from benchmarks.native_physics import reference
from tests.test_improper_models import models,system,inversion_state


def energy_reference(s,p):
    index={pid:i for i,pid in enumerate(s.ids)};parameters={r[0]:r[1:] for r in p.coefficients};total=0.
    for *ids,label in p.impropers:
        i,j,k,l=(index[pid] for pid in ids);values=parameters[label];stiffness=values[0]
        if type(p) is CVFFImpropers:
            _,sign,n=values
            if not stiffness or not n:total+=stiffness*(1+sign);continue
            a,b,c=[np.array(v) for v in (s.displacement(i,j),s.displacement(k,j),s.displacement(l,k))]
            first,last=np.cross(b,a),np.cross(b,c)
            phi=atan2(np.linalg.norm(b)*float(first@c),float(first@last))
            total+=stiffness*(1+sign*cos(n*phi));continue
        groups=((j,k,l),)
        if type(p) is FourierImpropers and values[-1]:groups+=((l,j,k),(k,l,j))
        for group in groups:
            a,b,c=[np.array(s.displacement(n,i)) for n in group]
            a/=np.linalg.norm(a);b/=np.linalg.norm(b);c/=np.linalg.norm(c)
            normal=np.cross(a,b);normal/=np.linalg.norm(normal)
            cosine=float(np.linalg.norm(np.cross(normal,c)))
            if float(c@(a+b))>0:cosine=-cosine
            if type(p) is UmbrellaImpropers:
                target=values[1]
                total+=stiffness*(1-cosine) if target==0 else .5*stiffness*((cosine-cos(target))/sin(target))**2
            else:
                _,c0,c1,c2,_=values;total+=stiffness*(c0+c1*cosine+c2*(2*cosine*cosine-1))
    return total


def commands(p):
    style='cvff' if type(p) is CVFFImpropers else 'umbrella' if type(p) is UmbrellaImpropers else 'fourier'
    lines=['pair_style zero 3.5','pair_coeff * *','improper_style '+style]
    for label,*values in p.coefficients:
        if style=='umbrella':values[-1]=degrees(values[-1])
        lines.append('improper_coeff '+str(label)+' '+' '.join(format(v,'.17g') for v in values))
    return style,lines


def compare(args,name,s,p):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    style,lines=commands(p);dt=.0005;steps=20
    rows,atoms=reference(root,args.lmp,s,dict(impropers=p.impropers),lines,dt,steps)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=[p],dt=dt,steps=steps,pressure=True))
    maximum=np.zeros(5);analytic=0.
    for f,t,a in zip(frames,rows,atoms):
        maximum=np.maximum(maximum,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]))])
        analytic=max(analytic,abs(f.potential_energy-energy_reference(replace(s,positions=f.positions),p)))
    if max(maximum)>3e-11 or analytic>4e-13:raise AssertionError(('improper source trajectory',name,maximum,analytic))
    continuation(args.out/(name+'.npz'),frames)
    record=dict(case=name,source_style=style,frames=len(frames),exact_restart=True,analytic_energy_error=analytic,
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_pressure'),map(float,maximum))))
    print(json.dumps(record),flush=True);return record


def refinement(args,index,p):
    s=system();drifts=[]
    for dt in (.004,.002,.001):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
            potentials=[p],dt=dt,steps=round(.08/dt),pressure=True))
        initial=frames[0].potential_energy+frames[0].kinetic_energy
        drifts.append(max(abs(f.potential_energy+f.kinetic_energy-initial) for f in frames))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.5<r<4.5 for r in ratios):raise AssertionError(('improper refinement',index,drifts,ratios))
    for ensemble,bath in (('nvt',dict(nvt=NoseHoover(.1,.3))),
            ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.)))):
        series=list(periodic_md(s.positions,s.velocities,Cell(s.cell.lengths),masses=s.masses,types=s.types,
            potentials=[p],dt=.0005,steps=10,pressure=True,**bath))
        continuation(args.out/('model-'+str(index)+'-'+ensemble+'.npz'),series)
    return dict(model=index,dt=(.004,.002,.001),duration=.08,energy_drifts=drifts,refinement_ratios=ratios,
        nvt_exact_restart=True,npt_exact_restart=True)


def near_cusp_audits(args):
    omega=pi/2-1e-5
    state=inversion_state(omega);state=replace(state,positions=tuple(tuple(v+3 for v in row) for row in state.positions),cell=Cell((8.,)*3))
    definitions=(UmbrellaImpropers(((0,1,2,3,1),),((1,.7,0.),)),
        FourierImpropers(((0,1,2,3,1),),((1,.7,.2,-.4,.6,0),)),
        FourierImpropers(((0,1,2,3,1),),((1,.7,.2,0.,.6,0),)))
    records=[]
    for index,p in enumerate(definitions):
        root=args.out/('source-clamp-audit-'+str(index));root.mkdir(exist_ok=True)
        _,lines=commands(p);rows,atoms=reference(root,args.lmp,state,dict(impropers=p.impropers),lines,.0001,0)
        actual=evaluate(state,[p],virial=True);analytic=energy_reference(state,p)
        if abs(actual.energy-analytic)>2e-15:raise AssertionError('analytic near-cusp inversion energy')
        record=dict(model=type(p).__name__,coefficients=p.coefficients,omega=omega,native_energy=actual.energy,
            analytic_energy=analytic,raw_source_energy=float(rows[0,1]),raw_source_energy_difference=abs(actual.energy-rows[0,1]),
            raw_source_force_difference=float(np.max(abs(np.asarray(actual.forces)-atoms[0][:,7:10]))),
            native_forces=actual.forces,raw_source_forces=atoms[0][:,7:10].tolist())
        (root/'comparison.json').write_text(json.dumps(record,indent=2)+'\n');records.append(record)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    group=((0,1,2,3,1),)
    definitions=[('cvff-'+str(sign)+'-'+str(n),CVFFImpropers(group,((1,.7,sign,n),))) for sign in (-1,1) for n in range(7)]
    definitions += [('umbrella-'+str(t),UmbrellaImpropers(group,((1,.7,t),))) for t in (0.,.4,pi/2,2.4)]
    definitions += [('fourier-'+str(flag)+'-'+str(c1),FourierImpropers(group,((1,.7,.2,c1,.6,flag),))) for flag in (0,1) for c1 in (0.,-.4)]
    definitions += [('typed-'+str(i),p) for i,p in enumerate(models())]
    comparisons=[]
    for name,cell in (('orthogonal',Cell((8.,9.,10.))),('triclinic',system().cell),
            ('partial',Cell((8.,9.,10.),(.4,0.,0.),(True,False,True))),('open',Cell((8.,9.,10.),periodic=(False,)*3))):
        for label,p in definitions:comparisons.append(compare(args,name+'-'+label,replace(system(),cell=cell,types=(1,2,1,2,3)),p))
    result=dict(python=platform.python_version(),numpy=np.__version__,comparisons=comparisons,
        refinements=[refinement(args,i,p) for i,p in enumerate(models())],source_clamp_audits=near_cusp_audits(args),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial MOLECULE/EXTRA-MOLECULE',
        conventions='Typed CVFF preserves source plane-dihedral ordering, both signs and implemented multiplicities '
        '0 through 6, including source-supported 5 omitted from its manual list. Umbrella/Fourier inversion '
        'retains the first center, fourth axis, bisector-selected hemisphere, and optional sum of three axes '
        'with source default all=1. Native differentiates the complete unclamped energy. Source sine/length '
        'clamps are excluded from matched trajectories and audited separately at identical coordinates. '
        'Undefined hemisphere boundaries and non-even perpendicular-axis cusps are rejected; even-polynomial '
        'limits, constants and disabled terms retain their smooth conservative limits. Coefficient units are '
        'explicit, with only imported umbrella degrees converted to native radians.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
