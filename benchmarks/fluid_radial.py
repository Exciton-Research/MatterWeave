"""Born/Gaussian, Pedone, Uhlenbeck-Ford and harmonic fluids against source."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import isfinite
from pathlib import Path
import platform

import numpy as np

from matterweave import (BornGaussian,Pedone,UhlenbeckFord,HarmonicRepulsion,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_fluid_radial import models,table,STYLES,system,write_data,oracle


def profiles():
    b,p,u,h=models()
    return (('born-gaussian',b),('born-gaussian-signed',replace(b,amplitude=-.7,attraction=-.2)),
        ('born-gaussian-even',replace(b,alpha=0.,center=0.)),('pedone',p),('pedone-morse',replace(p,repulsion=0.)),
        ('ufm',u),('ufm-narrow',replace(u,sigma=.6)),('harmonic',h))


def source_style(p):
    return STYLES[type(p)][0]+('' if isinstance(p,HarmonicRepulsion) else ' '+str(p.cutoff))


def compare(args,label,p,bath='static',s=None,mixing='geometric',diagonal=False,weighted=False,images=False):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);s=replace(system(),charges=(0.,)*4) if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    t=table(p,mixing);special=SpecialBonds(((0,1),(1,2),(2,3)),(.3,.6,.9),(0.,0.,0.)) if weighted else None
    if special is not None:t=replace(t,special_bonds=special)
    data=root/'molecule.data';write_data(data,t,s,diagonal,special);pre=['pair_style '+source_style(p)];commands=['pair_modify mix '+mixing];fixes=[];options={}
    if special is not None:pre+=['bond_style harmonic']
    if p.cutoff_mode=='energy_shift':commands+=['pair_modify shift yes']
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    thermo,atoms,cells=reference(root,args.lmp,s,{},commands,.0001,steps,data_file=data,pre_commands=pre,fixes=fixes,record_cells=True,independent_thermo=True,special='special_bonds lj .3 .6 .9 coul 0 0 0' if weighted else 'special_bonds lj/coul 1 1 1')
    term=PeriodicImages(t) if images else t;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(term,),dt=.0001,steps=steps,pressure=True,**options));errors=np.zeros(7)
    for f,row,a,cell in zip(frames,thermo,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.array(f.pressure_tensor)-row[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>8e-11:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n');record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for label,p in (*profiles(),('ufm-scaled-tail',UhlenbeckFord(1e300,1.,40.))):
        for r in (.01,.2,.5,.9,1.1,1.2,1.8,2.3,2.999999,30.):
            expected=oracle(p,r);error=max(abs(a/b-1) if b else abs(a) for a,b in zip(p.radial(r),expected))
            if error>4e-13:raise AssertionError(('independent law',label,r,error))
            records.append(dict(case=label,distance=r,max_relative_error=error))
    for r in (1e-200,1e-160,1e-154,1e-10,1e-8):
        p=UhlenbeckFord();error=max(abs(a/b-1) for a,b in zip(p.radial(r),oracle(p,r)))
        if error>8e-14:raise AssertionError(('independent core',r,error))
        records.append(dict(case='ufm-core',distance=r,max_relative_error=error))
    for epsilon,sigma,scaled in product((1e-300,.3,1e300),(1e-100,.9,1e100),(.01,.5,1.,1.001,3.,10.,30.)):
        p=UhlenbeckFord(epsilon,sigma,1.);r=sigma*scaled;expected=oracle(p,r)
        if not all(isfinite(v) for v in expected):
            try:p.radial(r)
            except ValueError:
                records.append(dict(case='ufm-explicit-overflow',epsilon=epsilon,sigma=sigma,scaled_distance=scaled,max_relative_error=0.));continue
            raise AssertionError(('expected explicit overflow',epsilon,sigma,scaled))
        error=max(abs(a/b-1) if b else abs(a) for a,b in zip(p.radial(r),expected))
        if error>4e-13:raise AssertionError(('UFM unit scales',epsilon,sigma,scaled,error))
        records.append(dict(case='ufm-unit-scales',epsilon=epsilon,sigma=sigma,scaled_distance=scaled,max_relative_error=error))
    return records


def audit(args,label,p,r,shift=False,global_cut=None):
    root=args.out/('audit-'+label);root.mkdir(parents=True,exist_ok=True);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((24.,)*3),types=(1,2));t=table(p);data=root/'molecule.data';write_data(data,t,s)
    pre=['pair_style '+source_style(replace(p,cutoff=global_cut) if global_cut else p)];commands=['pair_modify shift yes'] if shift or p.cutoff_mode=='energy_shift' else []
    thermo,atoms=reference(root,args.lmp,s,{},commands,.0001,0,data_file=data,pre_commands=pre);native=evaluate(s,(t,));child=t._parameters[1,2];record=dict(case=label,source_energy=float(thermo[0,1]) if isfinite(thermo[0,1]) else str(thermo[0,1]),source_radial_force=float(atoms[0][1,7]) if isfinite(atoms[0][1,7]) else str(atoms[0][1,7]),native_energy=native.energy,native_radial_force=native.forces[1][0])
    if label=='born-gaussian-pair-cutoff':
        e,f=oracle(p,r);error=max(abs(e-thermo[0,1]),abs(f-atoms[0][1,7]))
        if error>4e-15 or native.energy!=0.:raise AssertionError((label,error,native.energy))
        record['independent_source_residual']=error
    elif label=='pedone-energy-shift':
        expected=2*child.repulsion/child.cutoff**12;error=abs(thermo[0,1]-native.energy-expected)
        if error>4e-15 or abs(native.forces[1][0]-atoms[0][1,7])>4e-15:raise AssertionError((label,error))
        record.update(predicted_energy_difference=expected,independent_source_residual=error)
    elif label=='ufm-small-core':
        # At this distance direct 1-exp(-x) rounds to zero in the source.
        e,f=oracle(child,r);error=max(abs(native.energy/e-1),abs(native.forces[1][0]/f-1))
        if isfinite(thermo[0,1]) or error>1e-12:raise AssertionError((label,error,thermo[0,1]))
        record['independent_native_relative_error']=error
    else:
        e,f=oracle(child,r);error=max(abs(native.energy/e-1),abs(native.forces[1][0]/f-1))
        if thermo[0,1]!=0. or error>2e-13:raise AssertionError((label,error,thermo[0,1]))
        record['independent_native_relative_error']=error
    (root/'thermo.json').write_text(json.dumps([[float(v) if isfinite(v) else str(v) for v in row] for row in thermo])+'\n');return record


def ensembles(args):
    rows=[];refinement=[];s=replace(system(),cell=Cell((8.,9.,10.)))
    for base,mode in product(models(),('none','energy_shift','force_shift')):
        p=replace(base,cutoff_mode=mode);label=type(p).__name__+'-'+mode
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls));name='ensemble-'+label+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)));e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',label,drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for label,p in profiles():
        for bath in ('nve','nvt','npt'):records.append(compare(args,label,p,bath))
        for r in (.8,1.,1.2,1.8,2.3,2.8,3.):
            s=State((0,1),(1.,)*2,((1.,1.,1.),(1.+r,1.,1.)),((0.,)*3,)*2,Cell((10.,)*3),types=(1,2));records.append(compare(args,label+'-scan-'+str(r),p,s=s))
        if not isinstance(p,Pedone) or not p.repulsion:records.append(compare(args,label+'-shifted',replace(p,cutoff_mode='energy_shift')))
    for p in models():
        for bath in ('nve','nvt','npt'):records.append(compare(args,type(p).__name__+'-weighted',p,bath,weighted=True))
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),types=(1,));records.append(compare(args,type(p).__name__+'-primitive',p,s=s,images=True))
    for p,rule,bath in product(models()[2:],('geometric','arithmetic','sixthpower'),('nve','nvt','npt')):records.append(compare(args,type(p).__name__+'-mixed-'+rule,p,bath,mixing=rule,diagonal=True))
    native,refinement=ensembles(args);audits=[audit(args,'born-gaussian-pair-cutoff',replace(models()[0],cutoff=1.5),2.,global_cut=3.),audit(args,'pedone-energy-shift',replace(models()[1],cutoff_mode='energy_shift'),1.2),audit(args,'ufm-small-core',models()[2],1e-9),audit(args,'ufm-far-tail',replace(models()[2],cutoff=8.),6.5)]
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),source_audits=audits,native_ensembles=native,refinement=refinement,exact_continuations=sum(r['exact_restart'] for r in records)+len(native));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
