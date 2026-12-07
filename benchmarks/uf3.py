"""Matched UF3 ordered pairs, tensors, periodic images and native continuation."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
import shutil

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from matterweave import UF3,Cell,State,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.uf3 import _Basis,_PairSpline,_TensorSpline
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_uf3 import model,system,write_model,curve,independent_triplet,oracle


def compare(args,label,p,s,bath='static',real_file=None):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True)
    if real_file:shutil.copyfile(real_file,root/'model.uf3')
    else:write_model(root/'model.uf3',p)
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    options={};fixes=[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    mapping=dict(p.type_elements);names=' '.join(mapping[i] for i in range(1,max(s.types)+1))
    thermo,atoms,cells=reference(root,args.lmp,s,{},['pair_style uf3 '+str(p.body_order),'pair_coeff * * model.uf3 '+names],.0001,steps,
        fixes=fixes,units=p.units,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options))
    pressure_factor=1602176.5 if p.units=='metal' else 1.;errors=np.zeros(7)
    for f,row,a,c in zip(frames,thermo,atoms,cells):
        cell=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11]/pressure_factor)),np.max(abs(np.array(cell.vectors)-c.vectors))])
    if max(errors)>3e-10:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n')
    record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent(real):
    records=[]
    for alloy,nonuniform,order in product((False,True),(False,True),(2,3)):
        p=model(alloy,nonuniform,order);s=replace(system(alloy),cell=None);a=evaluate(s,(p,),virial=True);e,f,v=oracle(p,s)
        error=max(abs(a.energy-e),np.max(abs(np.array(a.forces)-f)),np.max(abs(np.array(a.virial)-v)))
        if error>1e-14:raise AssertionError(('independent de Boor',error))
        records.append(dict(case=f'open-{alloy}-{nonuniform}-{order}',max_error=float(error)))
    for order in (2,3):
        p=model(body_order=order)
        for periodic in ((True,)*3,(True,True,False),(True,False,False)):
            s=State((0,),(1.,),((.3,.4,.2),),((0.,)*3,),Cell((1.5,)*3,periodic=periodic));a=evaluate(s,(p,),virial=True);e,f,v=oracle(p,s)
            error=max(abs(a.energy-e),np.max(abs(np.array(a.virial)-v)),np.max(abs(np.array(a.forces))))
            if error>4e-15:raise AssertionError(('primitive lattice',error))
            records.append(dict(case=f'primitive-{order}-{periodic}',max_error=float(error)))
    pair=real.pairs[0];spline=_PairSpline(pair[2],_Basis(pair[3]),pair[4])
    for r in (.001,.5,1.7,2.8,4.,6.,7.999999):
        expected=curve(pair[3],pair[4],r);actual=spline.sample(r,{})
        error=max(abs(a-b) for a,b in zip(actual,expected))
        if error>2e-11:raise AssertionError(('Nb de Boor pair',error))
        records.append(dict(case='Nb-pair-'+str(r),max_error=error))
    row=real.triplets[0];spline=_TensorSpline(row[3],tuple(_Basis(t) for t in row[4]),row[5])
    for radii in ((1.7,2.8,3.1),(2.8,2.8,2.8),(3.2,2.7,3.8),(3.999999,3.2,6.1)):
        expected=independent_triplet(row,radii);actual=spline.sample(radii,{})
        error=max(abs(actual[0]-expected[0]),max(abs(a-b) for a,b in zip(actual[1],expected[1])))
        if error>2e-13:raise AssertionError(('Nb de Boor tensor',error))
        records.append(dict(case='Nb-tensor-'+str(radii),max_error=error))
    return records


def ensembles(args):
    records=[];refinement=[]
    for order,nonuniform in product((2,3),(False,True)):
        p=model(True,nonuniform,order);s=system(True,Cell((9.,10.,11.)))
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls))
                name=f'ensemble-{order}-{nonuniform}-{geometry}-{bath}';continuation(args.out/(name+'.npz'),frames);records.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)))
            e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',drifts,ratios))
        refinement.append(dict(order=order,nonuniform=nonuniform,max_energy_drifts=drifts,ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--nb-file',type=Path,default=lammps_potentials()/'Nb.uf3');args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for order,nonuniform,alloy in product((2,3),(False,True),(False,True)):
        p=model(alloy,nonuniform,order);s=system(alloy);label=f'{order}-{nonuniform}-{alloy}'
        for bath in ('static','nve','nvt','npt'):rows.append(compare(args,label,p,s,bath))
        # Distances on interior knots, approaching the force-free outer tail.
        for r in (.200001,.61,1.42,2.37,2.999999):
            dimer=State((0,1),(1.,1.),((2.,2.,2.),(2.+r,2.,2.)),((0.,)*3,)*2,Cell((9.,)*3),types=(1,2) if alloy else (1,1))
            rows.append(compare(args,label+'-dimer-'+str(r),p,dimer))
        primitive=State((0,),(1.,),((.3,.4,.2),),((0.,)*3,),Cell((1.5,)*3))
        # Use the single-element subset while retaining unused file blocks.
        subset=replace(p,type_elements=((1,'A'),))
        rows.append(compare(args,label+'-primitive',subset,primitive))
        wound=list(s.positions);wound[1]=tuple(a+b for a,b in zip(wound[1],s.cell.cartesian((1,-1,1))))
        rows.append(compare(args,label+'-wound',p,replace(s,positions=wound)))
    real=UF3.from_file(args.nb_file);zero=(0.,)*3
    for scale in (1.,1.07):
        s=State(range(2),(1.,1.),((.2,.3,.4),(1.85*scale,1.95*scale,2.05*scale)),(zero,)*2,Cell((3.3*scale,)*3))
        rows.append(compare(args,'Nb-primitive-'+str(scale),real,s,real_file=args.nb_file))
    native,refinement=ensembles(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        nb_sha256=hashlib.sha256(args.nb_file.read_bytes()).hexdigest(),source_controls=rows,independent=independent(real),native_ensembles=native,refinement=refinement,
        exact_continuations=sum(r['exact_restart'] for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
