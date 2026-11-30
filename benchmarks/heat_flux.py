"""Heat currents from independent particle decompositions and source stress arrays."""

import argparse
from dataclasses import asdict,replace
from itertools import combinations,product
import json
from math import degrees,fsum
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import Cell,State,LennardJones,HarmonicBonds,HarmonicAngles,evaluate,heat_flux
from matterweave.array_md import periodic_md
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import dump_rows,run_source
from tests.test_heat_flux import literal,fixture,fields


COMPONENTS=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))
BONDS=((0,1),(2,3))
ANGLES=((0,1,2),(1,2,3))


def potentials(model):
    result=[]
    if model!='ideal':result.append(LennardJones(epsilon=.03))
    if model=='bonds':result.append(HarmonicBonds(BONDS,.4,1.))
    if model=='angles':result.append(HarmonicAngles(ANGLES,.4,1.3))
    return tuple(result)


def particle_fields(s,model,centroid,kinetic_stress,kinetic_factor=1.):
    width=9 if centroid else 6;energies=[[] for _ in s.ids];stresses=[[[] for _ in range(width)] for _ in s.ids];lookup={pid:i for i,pid in enumerate(s.ids)}
    def view(indices):return State(tuple(s.ids[i] for i in indices),tuple(s.masses[i] for i in indices),tuple(s.positions[i] for i in indices),tuple(s.velocities[i] for i in indices),s.cell)
    def equal_share(indices,result):
        virial=result.virial+(result.virial[3],result.virial[4],result.virial[5]);share=1/len(indices)
        for i in indices:
            energies[i].append(result.energy*share)
            for k in range(width):stresses[i][k].append(-virial[k]*share)
    if model!='ideal':
        pair=LennardJones(epsilon=.03)
        for indices in combinations(range(len(s.ids)),2):equal_share(indices,evaluate(view(indices),(pair,),virial=True))
    if model=='bonds':
        for bond in BONDS:
            indices=tuple(lookup[pid] for pid in bond);equal_share(indices,evaluate(view(indices),(HarmonicBonds((bond,),.4,1.),),virial=True))
    if model=='angles':
        for angle in ANGLES:
            indices=tuple(lookup[pid] for pid in angle);result=evaluate(view(indices),(HarmonicAngles((angle,),.4,1.3),),virial=True)
            if not centroid:equal_share(indices,result);continue
            middle=s.positions[indices[1]];positions=tuple(tuple(a+d for a,d in zip(middle,s.displacement(i,indices[1]))) for i in indices);center=tuple(fsum(row[k] for row in positions)/3 for k in range(3))
            for i,row,force in zip(indices,positions,result.forces):
                energies[i].append(result.energy/3)
                for k,(a,b) in enumerate(COMPONENTS):stresses[i][k].append(-(row[a]-center[a])*force[b])
    kinetic=tuple(.5*mass*fsum(v*v for v in row)*kinetic_factor for mass,row in zip(s.masses,s.velocities))
    if kinetic_stress:
        for i,(mass,row) in enumerate(zip(s.masses,s.velocities)):
            for k,(a,b) in enumerate(COMPONENTS[:width]):stresses[i][k].append(-kinetic_factor*mass*row[a]*row[b])
    return kinetic,tuple(fsum(row) for row in energies),tuple(tuple(fsum(values) for values in row) for row in stresses)


def prepare(root,s,model,centroid,kinetic_stress,ids,dimension,units):
    root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));topology={}
    if model=='bonds':topology['bonds']=tuple((*bond,1) for bond in BONDS)
    if model=='angles':topology['angles']=tuple((*angle,1) for angle in ANGLES)
    write_data(root/'system.data',s,topology)
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units '+units,f'dimension {dimension}','atom_style full','boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq','special_bonds lj/coul 1 1 1',group]
    if model!='ideal':commands += ['pair_style lj/cut 2.5','pair_coeff * * .03 1','pair_modify shift yes']
    if model=='bonds':commands += ['bond_style harmonic','bond_coeff * .2 1']
    if model=='angles':commands += ['angle_style harmonic',f'angle_coeff * .2 {degrees(1.3):.17g}']
    commands += ['compute kinetic all ke/atom','compute potential all pe/atom','compute stress all '+('centroid/stress/atom' if centroid else 'stress/atom')+' NULL'+('' if kinetic_stress else ' virial'),'compute flux selected heat/flux kinetic potential stress','thermo_style custom step '+' '.join(f'c_flux[{i}]' for i in range(1,7)),'thermo_modify norm no format float %.17g','thermo 1'];return s,commands


def compare(args,name,s,model,centroid,kinetic_stress,*,ids=None,dimension=3,dynamic=False,units='lj'):
    root=args.out/name;s,commands=prepare(root,s,model,centroid,kinetic_stress,ids,dimension,units);width=9 if centroid else 6;columns='id xu yu zu vx vy vz c_kinetic c_potential '+' '.join(f'c_stress[{i}]' for i in range(1,width+1))
    if dynamic:commands += ['fix integrate all nve']
    commands += ['timestep .0001','dump samples all custom 1 owners.dump '+columns,'dump_modify samples sort id format float %.17g',f'run {8 if dynamic else 1}'];rows=run_source(args,root,commands,7);source=dump_rows(root/'owners.dump',len(s.ids))
    if dynamic:
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=potentials(model),dt=.0001,steps=8,pressure=True));snapshots=[replace(s,positions=f.positions,velocities=f.velocities) for f in frames]
    else:snapshots=[s,s]
    if len(rows)!=(9 if dynamic else 2) or len(source)!=len(rows):raise AssertionError('source heat-current frame count')
    pressure_factor=1. if units=='lj' else 1.6021765e6;kinetic_factor=1. if units=='lj' else 1.0364269e-4;error=0.;native=[]
    for row,owners,current in zip(rows,source,snapshots):
        kinetic,potential,stress=particle_fields(current,model,centroid,kinetic_stress,kinetic_factor);raw=tuple(tuple(value*pressure_factor for value in entry) for entry in stress);options=dict(ids=ids,stress_scale=1/pressure_factor);actual=heat_flux(current,potential,raw,kinetic_energies=kinetic if units!='lj' else None,**options);explicit=heat_flux(current,potential,raw,kinetic_energies=kinetic,**options);volume=64. if dimension==2 else current.cell.volume;normalized=heat_flux(current,potential,raw,kinetic_energies=kinetic,volume=volume,**options);expected=np.array((*actual.vector,*np.array(current.positions).ravel(),*np.array(current.velocities).ravel(),*kinetic,*potential,*np.array(stress).ravel()));observed=np.array((*row[1:],*owners[:,1:4].ravel(),*owners[:,4:7].ravel(),*owners[:,7],*owners[:,8],*(owners[:,9:]/pressure_factor).ravel()));error=max(error,float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected)))),float(np.max(abs(np.array(explicit.vector)-row[1:]))),float(np.max(abs(np.array(normalized.vector)-np.array(row[1:])/volume))));native.append(dict(flux=asdict(actual),normalized=asdict(normalized),kinetic=kinetic,potential=potential,stress_energy_units=stress))
    if not np.isfinite(error) or error>8e-12:raise AssertionError((name,error,rows,native))
    (root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');(root/'native.json').write_text(json.dumps(native,indent=2)+'\n');record=dict(case=name,frames=len(rows),max_scaled_error=error,units=units,stress_components=width);print(json.dumps(record),flush=True);return record


def range_audit(args,name,s,potential,*,bond=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));write_data(root/'system.data',s,dict(bonds=((0,1,1),)) if bond else {});commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq']
    if bond:commands += ['bond_style harmonic','bond_coeff * 2.5e307 0']
    commands += ['compute kinetic all ke/atom','compute potential all pe/atom','compute stress all stress/atom NULL pair','compute flux all heat/flux kinetic potential stress','thermo_style custom step '+' '.join(f'c_flux[{i}]' for i in range(1,7)),'thermo_modify norm no format float %.17g','run 0','write_dump all custom owners.dump id vx vy vz c_kinetic c_potential c_stress[1] modify sort id format float %.17g'];rows=run_source(args,root,commands,7);actual=heat_flux(s,potential);source=np.array(rows[0][1:]);expected=np.array(actual.vector)
    if not np.all(np.isfinite(expected)) or np.array_equal(source,expected):raise AssertionError('source raw heat contraction must lose the finite native result')
    owners=dump_rows(root/'owners.dump',len(s.ids))[0]
    if not np.all(np.isfinite(owners[:,4:])):raise AssertionError('audited source per-particle energy/stress inputs must remain finite')
    (root/'native.json').write_text(json.dumps(asdict(actual),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');return dict(case=name,source_vector=[v if np.isfinite(v) else str(v) for v in source],native_vector=actual.vector)


def independent():
    rng=Random(78);records=[]
    for i in range(36):
        s=fixture();s=replace(s,masses=tuple(rng.uniform(.1,8.) for _ in s.ids),velocities=tuple(tuple(rng.uniform(-2.,2.) for k in range(3)) for _ in s.ids));width=9 if i%2 else 6;potential=tuple(rng.uniform(-2.,2.) for _ in s.ids);stress=tuple(tuple(rng.uniform(-2.,2.) for k in range(width)) for _ in s.ids);kinetic=tuple(rng.uniform(0.,3.) for _ in s.ids) if i%3 else None;volume=(None,2.,'cell')[i%3];scale=.5 if i%2 else 2.;actual=heat_flux(s,potential,stress,kinetic_energies=kinetic,volume=volume,stress_scale=scale);expected=literal(s,potential,stress,kinetic,volume=volume,stress_scale=scale);error=max(abs(a-b) for row,target in zip((actual.total,actual.convective,actual.conductive),expected) for a,b in zip(row,target))
        if error>8e-14:raise AssertionError(('100-digit heat contraction',i,error))
        records.append(dict(case='100-digit-random',index=i,max_absolute_error=error))
    s=State((0,1),(2.,3.),((0.,)*3,)*2,((1.,2.,0.),(-1.,0.,2.)));actual=heat_flux(s)
    if actual.total!=(-2.5,10.,15.) or actual.conductive!=(0.,)*3:raise AssertionError('closed ideal-gas heat current')
    records.append(dict(case='closed-ideal-gas',current=actual.total))
    s=State((0,1),(1.,3.),((1.,1.,1.),(2.2,1.,1.)),((.1,.2,.3),(-.2,.1,.4)),Cell((8.,)*3));r=s.positions[1][0]-s.positions[0][0];six=(1/r)**6;energy=4*.03*(six*six-six)-4*.03*((1/2.5)**12-(1/2.5)**6);prefactor=24*.03*(2*six*six-six)/(r*r);force=(-prefactor*r,0.,0.);delta=(-r,0.,0.);kinetic,potential,stress=particle_fields(s,'lj',False,False);actual=heat_flux(s,potential,stress);conv=tuple(sum(.5*m*sum(v*v for v in row)*row[k] for m,row in zip(s.masses,s.velocities))+.5*energy*(s.velocities[0][k]+s.velocities[1][k]) for k in range(3));conduction=tuple(.5*delta[k]*sum(force[j]*(s.velocities[0][j]+s.velocities[1][j]) for j in range(3)) for k in range(3));error=max(abs(a-b) for a,b in zip(actual.total,tuple(a+b for a,b in zip(conv,conduction))))
    if error>4e-17:raise AssertionError('closed pair heat-current formula')
    records.append(dict(case='closed-LJ-pair-current',max_absolute_error=error))
    for volume in (1e200,'cell'):
        s=State((0,),(1e-200,),((0.,)*3,),((1e200,0.,0.),),Cell((1e200,)*3));actual=heat_flux(s,volume=volume);expected=literal(s,volume=volume);error=abs(actual.total[0]/expected[0][0]-1.)
        if error>6e-16:raise AssertionError('normalized heat current with unrepresentable intermediate products or cell volume')
        records.append(dict(case='closed-volume-range',volume=volume,relative_error=error))
    return records


def continuations(args):
    from matterweave import NoseHoover,IsotropicNPT,Langevin
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=fixture();records=[]
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));kinetic,potential,stress=particle_fields(current,'angles',True,False);return heat_flux(current,potential,stress),heat_flux(current,potential,stress,ids=(0,2),volume='cell')
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=potentials('angles'),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(f) for f in frames]
            if [observe(f) for f in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('physical heat current after exact ensemble restart')
            (args.out/(name+'.json')).write_text(json.dumps([[asdict(value) for value in pair] for pair in expected],indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=fixture();records=[];audits=[];models=('ideal','lj','bonds','angles')
    def state(geometry,boost,dimension):
        s=replace(base,cell=Cell((8.,)*3,(1.,-.5,.25) if geometry=='skew' else (0.,)*3))
        if geometry=='unwrapped':s=replace(s,positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(s.positions)))
        if boost:s=replace(s,velocities=tuple((x+.4,y-.2,z+.1) for x,y,z in s.velocities))
        if dimension==2:s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),velocities=tuple((x,y,0.) for x,y,z in s.velocities),cell=Cell((8.,)*3,(s.cell.tilts[0],0.,0.)))
        return s
    for model,centroid,kinetic_stress,group,geometry,boost,dimension in product(models,(False,True),(False,True),('all','half','empty'),('orthogonal','skew','unwrapped'),(False,True),(2,3)):
        s=state(geometry,boost,dimension);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'snapshot-{model}-{centroid}-{kinetic_stress}-{group}-{geometry}-{boost}-{dimension}',s,model,centroid,kinetic_stress,ids=ids,dimension=dimension))
    for model,centroid,kinetic_stress,group,geometry,dimension in product(models,(False,True),(False,True),('all','half','empty'),('orthogonal','skew'),(2,3)):
        s=state(geometry,False,dimension);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'trajectory-{model}-{centroid}-{kinetic_stress}-{group}-{geometry}-{dimension}',s,model,centroid,kinetic_stress,ids=ids,dimension=dimension,dynamic=True))
    for model,centroid,kinetic_stress,group in product(models,(False,True),(False,True),('all','half')):
        s=state('orthogonal',False,3);ids=None if group=='all' else s.ids[::2];records.append(compare(args,f'metal-{model}-{centroid}-{kinetic_stress}-{group}',s,model,centroid,kinetic_stress,ids=ids,units='metal'))
    s=State((0,1),(7e307,)*2,((1.,1.,1.),(3.,1.,1.)),((-2.,0.,0.),(2.,0.,0.)),Cell((8.,)*3));audits.append(range_audit(args,'audit-energy-addition',s,(5e307,)*2,bond=True))
    s=State((0,1,2),(1e308,)*3,((1.,1.,1.),(2.,1.,1.),(3.,1.,1.)),((1.5,0.,0.),(1.5,0.,0.),(-1.5,0.,0.)),Cell((8.,)*3));audits.append(range_audit(args,'audit-running-sum',s,(0.,)*3))
    s=State(tuple(range(16)),(1e-300,)*16,tuple((.5+.25*i,1.,1.) for i in range(16)),((1e-8,0.,0.),)*16,Cell((8.,)*3));audits.append(range_audit(args,'audit-collective-subnormal',s,(0.,)*16));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()
