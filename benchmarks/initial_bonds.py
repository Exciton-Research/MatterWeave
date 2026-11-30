"""Initial-length restraints, preserved source references and exact continuation."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import hypot
from pathlib import Path
import platform

import numpy as np

from matterweave import InitialLengthBonds,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_initial_bonds import model,system,write_data


def profiles(s):
    p=model(s)
    return (('ordinary',p),('signed',replace(p,coefficients=((1,-.4),))),
        ('typed',replace(p,bonds=((0,1,1),(1,2,2)),coefficients=((1,.4),(2,.7)))))


def compare(args,label,index,bath='static',shift=.1,wound=False):
    root=args.out/(label+'-'+bath);root.mkdir(parents=True,exist_ok=True);initial=system()
    if wound:initial=replace(initial,positions=((initial.positions[0][0]+10.,*initial.positions[0][1:]),*initial.positions[1:]))
    p=profiles(initial)[index][1];x=list(initial.positions);delta=(shift,.3*shift,-.2*shift);x[0]=tuple(a+b for a,b in zip(x[0],delta))
    s=replace(initial,positions=x);data=root/'molecule.data';write_data(data,p,initial)
    commands=['pair_style zero 3.5','pair_coeff * *','run 0 post no','group displaced id 1',
        'displace_atoms displaced move '+' '.join(format(v,'.17g') for v in delta)+' units box']
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0002,steps,data_file=data,
        pre_commands=('bond_style harmonic/restrain',),fixes=fixes,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0002,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),np.max(abs(np.array(f.pressure_tensor)-t[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-11:raise AssertionError((label,bath,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n');(root/'reference-lengths.json').write_text(json.dumps(p.reference_lengths)+'\n')
    record=dict(case=root.name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent():
    records=[];initial=system()
    for label,p in profiles(initial):
        lengths={tuple(row[:2]):row[2] for row in p.reference_lengths};strengths=dict(p.coefficients)
        for shift in (-.2,-.1,0.,.1,.3,.5):
            x=list(initial.positions);x[0]=tuple(a+b for a,b in zip(x[0],(shift,.3*shift,-.2*shift)));s=replace(initial,positions=x)
            energy=0.;forces=np.zeros((3,3))
            for i,j,t in p.bonds:
                w=np.array(s.displacement(i,j));r=np.linalg.norm(w);d=r-lengths[i,j];k=strengths[t]
                energy+=k*d*d;force=-2*k*d*w/r;forces[i]+=force;forces[j]-=force
            actual=evaluate(s,(p,));error=max(abs(actual.energy-energy),np.max(abs(np.array(actual.forces)-forces)))
            if error>3e-15:raise AssertionError('independent initial bond law')
            records.append(dict(case=label,shift=shift,max_error=float(error)))
    return records


def cell_reference_audit(args):
    s=replace(system(),positions=((9.5,2.,2.),(.5,2.,2.),(2.,3.,2.)))
    p=InitialLengthBonds.from_state(s,bonds=((0,1,1),),coefficients=((1,.4),));root=args.out/'audit-wound-reference-cell';root.mkdir(parents=True,exist_ok=True)
    write_data(root/'molecule.data',p,s)
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *','run 0 post no',
        'change_box all x scale .9 y scale .9 z scale .9 remap'],.0002,0,data_file=root/'molecule.data',
        pre_commands=('bond_style harmonic/restrain',),record_cells=True)
    current=replace(s,positions=atoms[0][:,1:4],cell=cells[0]);distance=hypot(*current.displacement(0,1))
    remapped_reference=hypot(*current.cell.minimum_image(tuple(a-b for a,b in zip(s.positions[0],s.positions[1]))))
    expected_source=.4*(distance-remapped_reference)**2;native=evaluate(current,(p,)).energy
    expected_native=.4*(distance-p.reference_lengths[0][2])**2
    if abs(rows[0,1]-expected_source)>1e-13 or abs(native-expected_native)>1e-15 or abs(native-rows[0,1])<.01:
        raise AssertionError(('reference-cell convention',rows[0,1],expected_source,native))
    return dict(raw_source_energy=float(rows[0,1]),source_reference_in_current_cell=remapped_reference,
        fixed_native_reference=p.reference_lengths[0][2],native_energy=native,analytic_source_error=abs(float(rows[0,1])-expected_source))


def native_controls(args):
    rows=[];s,p=system(),model()
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*3)),('body',dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0002,steps=8,pressure=True,**params,**controls))
            name='ensemble-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
    drifts=[]
    for dt in (.008,.004,.002):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.08/dt)))
        e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',drifts,ratios))
    return rows,dict(max_energy_drifts=drifts,ratios=ratios)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for index,(label,p) in enumerate(profiles(system())):
        for shift in (0.,.2):
            for bath in ('nve','nvt','npt'):rows.append(compare(args,label+'-shift-'+str(shift),index,bath,shift=shift))
        for shift in (-.2,.1,.3,.5):rows.append(compare(args,label+'-scan-'+str(shift),index,shift=shift))
    for shift in (0.,.2):rows.append(compare(args,'wound-'+str(shift),0,'nve',shift=shift,wound=True))
    native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),cell_reference_audit=cell_reference_audit(args),native_ensembles=native,refinement=refinement,
        exact_continuations=sum(r['exact_restart'] for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()
