"""AIREBO image graphs: source trajectories, explicit supercells and radial sums."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from math import exp,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (AIREBO,AIREBOMorse,AIREBOBC,AIREBOImages,State,Cell,evaluate,
    NoseHoover,IsotropicNPT,TriclinicNPT,Langevin)
from matterweave.array_md import periodic_md
from benchmarks.rebo_images import compare,AMU
from benchmarks.particle_expressions import continuation
from tests.test_rebo_images import graphene,diamond,chain
from tests.test_airebo import state
from tests.test_airebo_images import periodic_switch


FAMILIES=((AIREBO,'airebo','airebo','CH.airebo'),(AIREBOMorse,'airebo-morse','airebo/morse','CH.airebo-m'),
    (AIREBOBC,'airebo-bc','airebo/bc','CH.airebo-bc'))


def geometries():
    sheet=graphene();delta=(.13,-.08,3.35)
    bilayer=replace(sheet,ids=range(4),types=(1,)*4,masses=(1.,)*4,charges=(0.,)*4,
        positions=(*sheet.positions,*(tuple(x+d for x,d in zip(row,delta)) for row in sheet.positions)),
        velocities=(*sheet.velocities,(-.01,.02,.01),(.02,-.01,-.02)))
    paths=replace(state('path'),cell=Cell((7.2,12.,12.),periodic=(True,False,False)))
    outer=State((0,),(1.,),((.1,.2,.3),),((.01,-.02,.03),),Cell((4.5,)*3))
    fractional=replace(outer,cell=Cell((1.85,10.,10.),periodic=(True,False,False)))
    null=replace(sheet,ids=(0,1,2),types=(1,1,3),masses=(1.,)*3,charges=(0.,)*3,
        positions=(*sheet.positions,sheet.positions[0]),velocities=(*sheet.velocities,(.02,.01,-.01)))
    inner=periodic_switch();inner=replace(inner,positions=tuple((x,y+3.,z+3.) for x,y,z in inner.positions))
    rows=dict(graphene=sheet,bilayer=bilayer,paths=paths,inner=inner,outer=outer,
        diamond=diamond(),mixed=chain(),fractional=fractional,null=null)
    return {name:replace(s,masses=tuple((12.011 if t==1 else 1.008 if t==2 else 5.)*AMU for t in s.types)) for name,s in rows.items()}


def native_runs(args,p,label):
    records=[];s=geometries()['outer'];images=AIREBOImages(p)
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,),angular_velocities=((.1,.2,.3),))),
            ('body',dict(semiaxes=((.2,.3,.4),),angular_momenta=((.00001,.00002,.00003),)))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.005,.1))),
                ('npt',dict(npt=IsotropicNPT(.005,.0001,.1,1.))),('langevin',dict(thermostat=Langevin(.005,.1,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(images,),
                dt=.000002,steps=8,pressure=True,**params,**control))
            case=f'{label}-ensemble-{geometry}-{bath}';continuation(args.out/(case+'.npz'),frames)
            records.append(dict(case=case,exact_restart=True))
    s=geometries()['diamond'];drifts=[]
    for dt in (.00004,.00002,.00001):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
            potentials=(images,),dt=dt,steps=round(.001/dt)))
        energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.7<r<4.3 for r in ratios):raise AssertionError((label,'NVE refinement',drifts,ratios))
    return records,dict(max_energy_drifts=drifts,ratios=ratios)


def independent(model):
    results=[];c=model.parameters
    for scale,length in ((1.4,4.),(1.4,4.5),(1.4,4.76),(3.,5.7),(3.,8.2),(3.,10.2)):
        term=replace(model,cutoff_scale=scale,cutoff_min=None);p=AIREBOImages(term)
        s=State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((length,)*3))
        energy=0.;work=[0.]*6
        for shift in product(range(-2,3),repeat=3):
            if not any(shift):continue
            r=length*sqrt(sum(n*n for n in shift))
            if r>=scale*c[59]:continue
            if isinstance(model,AIREBOMorse):
                x=exp(-c[68]*(r-c[71]));v=c[65]*x*(x-2.);dv=2*c[65]*c[68]*x*(1.-x)
            else:
                sixth=(c[59]/r)**6;v=4*c[56]*sixth*(sixth-1.);dv=24*c[56]*sixth*(1.-2*sixth)/r
            lo,hi=term.cutoff_min*c[59],scale*c[59];t=max(0.,(r-lo)/(hi-lo));fc=1.-t*t*(3.-2*t)
            df=6.*(t*t-t)/(hi-lo) if r>lo else 0.
            energy+=.5*v*fc
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):work[k]-=.5*(dv*fc+v*df)/r*length**2*shift[a]*shift[b]
        actual=evaluate(s,(p,),virial=True);error=max(abs(actual.energy-energy),*(abs(a-b) for a,b in zip(actual.virial,work)))
        if actual.forces!=((0.,)*3,) or error>1e-14:raise AssertionError(('outer self-image sum',scale,length,error))
        results.append(dict(kind='independent_self_sum',scale=scale,length=length,expected_energy=energy,max_error=error))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--potentials',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[];ensembles=[];refinement={};analytic={};hashes={}
    states=geometries()
    for cls,label,style,filename in FAMILIES:
        args.potential=(args.potentials/filename).resolve();hashes[filename]=hashlib.sha256(args.potential.read_bytes()).hexdigest()
        model=cls.from_file(args.potential,cutoff_scale=1.4)
        for lj,torsion in product((False,True),repeat=2):
            p=replace(model,lj=lj,torsion=torsion)
            for name in ('graphene','bilayer','paths','inner','outer'):
                rows.append(compare(args,f'{label}-{name}-lj{int(lj)}-tor{int(torsion)}',states[name],p,wrapper=AIREBOImages,style=style))
        for name in ('diamond','mixed','fractional','null'):
            p=replace(model,type_elements=((1,'C'),(2,'H'),(3,None))) if name=='null' else model
            rows.append(compare(args,f'{label}-{name}',states[name],p,wrapper=AIREBOImages,style=style))
        for name in ('graphene','paths','outer'):
            s=states[name];counts=tuple(6 if flag else 1 for flag in s.cell.periodic)
            rows.append(compare(args,f'{label}-{name}',s,model,copies=counts,wrapper=AIREBOImages,style=style))
        for name,baths in (('diamond',('nve','nvt','npt')),('bilayer',('nve','nvt')),('paths',('nve','nvt'))):
            for bath in baths:rows.append(compare(args,f'{label}-{name}',states[name],model,bath=bath,wrapper=AIREBOImages,style=style))
        for name in ('bilayer','outer'):
            s=replace(states[name],cell=Cell((5.7,)*3)) if name=='outer' else states[name]
            rows.append(compare(args,f'{label}-{name}-default-cutoff',s,replace(model,cutoff_scale=3.,cutoff_min=None),wrapper=AIREBOImages,style=style))
        native,drift=native_runs(args,model,label);ensembles.extend(native);refinement[label]=drift;analytic[label]=independent(model)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        potential_sha256=hashes,source_controls=rows,native_ensembles=ensembles,refinement=refinement,independent=analytic,
        exact_continuations=sum(row['exact_restart'] for row in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
