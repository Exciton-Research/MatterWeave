"""Primitive REBO image graphs against native/source supercells and dynamics."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from math import cos,exp,pi,sin
from pathlib import Path
import platform
import shutil

import numpy as np

from matterweave import (REBO,REBOImages,State,Cell,NoseHoover,IsotropicNPT,TriclinicNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference,write_data
from benchmarks.particle_expressions import continuation
from tests.test_rebo_images import graphene,diamond,chain,repeated


AMU=1.0364269e-4
PRESSURE=1.6021765e6
BOLTZ=8.617343e-5


def cases(model):
    def mass(s):return replace(s,masses=tuple((12.011 if t==1 else 1.008 if t==2 else 5.)*AMU for t in s.types))
    sheet=graphene();c0,c1=sheet.positions
    hydrogens=((c0[0],c0[1],c0[2]-1.1),(c1[0],c1[1],c1[2]+1.1))
    graphane=replace(sheet,ids=range(4),types=(1,1,2,2),masses=(1.,)*4,charges=(0.,)*4,
        positions=(*sheet.positions,*hydrogens),velocities=(*sheet.velocities,(.01,.02,.03),(-.01,.01,-.02)))
    carbon=State((0,),(1.,),((.1,.2,.3),),((.01,-.02,.03),),Cell((1.85,)*3))
    hydrogen=State((0,),(1.,),((.15,4.,5.),),((.01,-.02,.03),),Cell((1.6,10.,10.),periodic=(True,False,False)),types=(2,))
    null=replace(sheet,ids=(0,1,2),types=(1,1,3),masses=(1.,)*3,charges=(0.,)*3,
        positions=(*sheet.positions,sheet.positions[0]),velocities=(*sheet.velocities,(.02,.01,-.01)))
    excluded=replace(model,type_elements=((1,'C'),(2,'H'),(3,None)))
    return [('diamond',mass(diamond()),model),('graphene-flat',mass(graphene(0.)),model),
        ('graphene-buckled',mass(sheet),model),('hydrogenated',mass(graphane),model),('mixed-chain',mass(chain()),model),
        ('fractional-self-carbon',mass(carbon),model),('self-hydrogen-chain',mass(hydrogen),model),('null-overlap',mass(null),excluded)]


def compare(args,name,s,model,*,bath='static',copies=None,wrapper=REBOImages,style='rebo',pair_commands=None,neighbor_skin=None):
    suffix='primitive' if copies is None else 'supercell-'+'x'.join(map(str,copies))
    case=f'{name}-{suffix}-{bath}';root=args.out/case;root.mkdir(parents=True,exist_ok=True)
    counts=(1,1,1) if copies is None else copies;count=int(np.prod(counts));big=s if copies is None else repeated(s,counts)
    source=replace(big,masses=tuple(m/AMU for m in big.masses));shutil.copyfile(args.potential,root/'model.rebo')
    mapping=['C' if model._labels.get(t)==0 else 'H' if model._labels.get(t)==1 else 'NULL'
        for t in range(1,max(source.types)+1)]
    if pair_commands is not None:commands=list(pair_commands)
    else:
        settings=style if style=='rebo' else f'{style} {model.cutoff_scale:.17g} {int(model.lj)} {int(model.torsion)} {model.cutoff_min:.17g}'
        if 'NULL' in mapping:
            commands=[f'pair_style hybrid/overlay {settings} zero 2',f'pair_coeff * * {style} model.rebo '+' '.join(mapping),'pair_coeff * * zero']
        else:commands=['pair_style '+settings,'pair_coeff * * model.rebo '+' '.join(mapping)]
    # read_data requires all declared masses, including absent lower types.
    data=root/'source.data';write_data(data,source,{})
    missing=''.join(f'{t} 1\n' for t in range(1,max(source.types)+1) if t not in source.types)
    data.write_text(data.read_text().replace('\nMasses\n\n','\nMasses\n\n'+missing))
    controls,fixes={},[];temp=.005;pressure=.0001
    if bath=='nvt':
        controls['nvt']=NoseHoover(temp,.1,tchain=3)
        fixes=['unfix integrate',f'fix bath all nvt temp {temp/BOLTZ:.17g} {temp/BOLTZ:.17g} .1 tchain 3',
            'fix_modify bath temp full']
    elif bath=='npt':
        cls=TriclinicNPT if any(s.cell.tilts) else IsotropicNPT
        controls['npt']=cls(temp,pressure,.1,1.,mtk=False,tchain=3,pchain=3)
        mode='tri' if cls is TriclinicNPT else 'iso';p=pressure*PRESSURE
        fixes=['unfix integrate',f'fix bath all npt temp {temp/BOLTZ:.17g} {temp/BOLTZ:.17g} .1 '
            f'{mode} {p:.17g} {p:.17g} 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0 flip no',
            'fix_modify bath temp full press tensor']
    dt,steps=.000002,0 if bath=='static' else 12
    if neighbor_skin is not None:fixes.append(f'neighbor {neighbor_skin} bin')
    rows,atoms,cells=reference(root,args.lmp,source,{},commands,dt,steps,fixes=fixes,units='metal',data_file=data,
        record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    p=wrapper(model);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=(p,),dt=dt,steps=steps,pressure=True,**controls))
    translations=np.asarray([s.cell.cartesian(shift) for shift in product(*(range(n) for n in counts))])
    errors=np.zeros(7);spread=0.
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        source_atoms=a.reshape(count,len(s.ids),-1);force=source_atoms[:,:,7:10].mean(axis=0)
        spread=max(spread,float(np.max(abs(source_atoms[:,:,7:10]-force))))
        positions=(source_atoms[:,:,1:4]-translations[:,None,:]).mean(axis=0)
        velocities=source_atoms[:,:,4:7].mean(axis=0)
        lx,ly,lz=cell.lengths;xy,xz,yz=cell.tilts;nx,ny,nz=counts
        primitive=Cell((lx/nx,ly/ny,lz/nz),(xy/ny,xz/nz,yz/nz),s.cell.periodic)
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-positions)),np.max(abs(f.velocities-velocities)),
            np.max(abs(f.forces-force)),abs(f.potential_energy-row[1]/count),abs(f.kinetic_energy-row[2]/count),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]/PRESSURE)),np.max(abs(np.asarray(current.vectors)-primitive.vectors))])
    if max(errors)>3e-8:raise AssertionError((case,errors))
    if steps:continuation(root/'restart.npz',frames)
    result=dict(case=case,primary_particles=len(s.ids),source_particles=len(big.ids),frames=len(frames),exact_restart=bool(steps),
        max_source_force_spread=spread,max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def native_runs(args,model):
    s=cases(model)[0][1];p=REBOImages(model);records=[]
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*len(s.ids),angular_velocities=((.1,.2,.3),)*len(s.ids))),
            ('body',dict(semiaxes=((.2,.3,.4),)*len(s.ids),angular_momenta=((.00001,.00002,.00003),)*len(s.ids)))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.005,.1))),
                ('npt',dict(npt=TriclinicNPT(.005,.0001,.1,1.))),('langevin',dict(thermostat=Langevin(.005,.1,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=(p,),dt=.000002,steps=8,pressure=True,**params,**control))
            case=f'ensemble-{geometry}-{bath}';continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
    drifts=[]
    for dt in (.00004,.00002,.00001):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.001/dt)))
        energy=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energy[0]) for e in energy))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('REBO images refinement',drifts,ratios))
    return records,dict(max_energy_drifts=drifts,refinement_ratios=ratios)


def independent(model):
    records=[];p=REBOImages(model);c=model.parameters
    for labels,index in (((1,1),0),((1,2),1),((2,2),2)):
        for r in (.8*c[index],.5*(c[index]+c[3+index])):
            lo,hi=c[index],c[3+index];fraction=max(0.,(r-lo)/(hi-lo));cut=.5*(1+cos(pi*fraction))
            slope=-.5*pi*sin(pi*fraction)/(hi-lo) if r>lo else 0.
            q,alpha,a=c[14+index],c[17+index],c[20+index]
            b,betas=c[23+3*index:26+3*index],c[32+3*index:35+3*index]
            rep=a*(1+q/r)*exp(-alpha*r);attr=sum(v*exp(-d*r) for v,d in zip(b,betas))
            derivative=a*exp(-alpha*r)*(-q/r**2-alpha*(1+q/r))+sum(v*d*exp(-d*r) for v,d in zip(b,betas))
            energy=cut*(rep-attr);force=slope*(rep-attr)+cut*derivative
            s=State((0,1),(1.,)*2,((0.,)*3,(r,0.,0.)),((0.,)*3,)*2,types=labels)
            result=evaluate(s,(p,),virial=True);error=max(abs(result.energy-energy),abs(result.forces[0][0]-force))
            if error>2e-10:raise AssertionError(('REBO image dimer limit',labels,r,error))
            records.append(dict(kind='isolated_dimer',labels=labels,radius=r,energy=energy,force=force,max_error=error))
    s=State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((1.85,)*3));a,b=.9998,1.0002
    def scaled(value):return replace(s,positions=tuple(tuple(x*value for x in row) for row in s.positions),cell=Cell(tuple(x*value for x in s.cell.lengths)))
    rules=[np.polynomial.legendre.leggauss(n) for n in (8,16)];evaluations=0
    def quadrature(lo,hi,rule):
        nonlocal evaluations
        work=0.
        for node,weight in zip(*rule):
            factor=(lo+hi)/2+(hi-lo)/2*float(node);result=evaluate(scaled(factor),(p,),virial=True)
            evaluations+=1
            if result.forces!=((0.,)*3,):raise AssertionError('self-image REBO owner force is not exactly zero')
            work-=float(weight)*sum(result.virial[:3])/factor*(hi-lo)/2
        return work
    def integrate(lo,hi,tolerance,depth=0):
        coarse,fine=(quadrature(lo,hi,rule) for rule in rules)
        if abs(fine-coarse)<max(tolerance,1e-16):return fine
        if depth==16:raise AssertionError(('cell-work quadrature did not converge across spline knots',lo,hi,coarse,fine,tolerance))
        mid=(lo+hi)/2
        return integrate(lo,mid,tolerance/2,depth+1)+integrate(mid,hi,tolerance/2,depth+1)
    work=integrate(a,b,2e-13)
    difference=evaluate(scaled(b),(p,)).energy-evaluate(scaled(a),(p,)).energy;error=abs(difference-work)
    if error>2e-11:raise AssertionError(('REBO image cell work',difference,work,error))
    records.append(dict(kind='fractional_self_cell_work',energy_difference=difference,integrated_negative_virial=work,
        quadrature_evaluations=evaluations,max_error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--potential',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();args.potential=args.potential.resolve();args.out.mkdir(parents=True,exist_ok=True)
    model=REBO.from_file(args.potential);rows=[]
    for name,s,p in cases(model):
        for bath in ('static','nve','nvt'):rows.append(compare(args,name,s,p,bath=bath))
        if all(s.cell.periodic):rows.append(compare(args,name,s,p,bath='npt'))
        for count in (4,6):rows.append(compare(args,name,s,p,copies=tuple(count if flag else 1 for flag in s.cell.periodic)))
    ensembles,refinement=native_runs(args,model)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=rows,
        potential_sha256=hashlib.sha256(args.potential.read_bytes()).hexdigest(),native_ensembles=ensembles,refinement=refinement,
        independent=independent(model),amu_to_native_mass=AMU,source_pressure_conversion=PRESSURE,source_boltzmann=BOLTZ,
        exact_continuations=sum(row.get('exact_restart',False) for row in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
