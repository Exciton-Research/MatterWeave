"""Finished extended XYZ import versus unchanged LAMMPS dumps and analytic Morse."""

import argparse
from itertools import product
import json
from math import exp,sqrt
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,Morse,State,evaluate,iter_extxyz,iter_lammps_dump
from matterweave.array_md import periodic_md
from benchmarks.mixed_aspheres import continuation
from benchmarks.native_physics import write_data


def analytic(state):
    """Direct independent Morse pair sum, without native potential evaluation."""
    energy=0.;forces=np.zeros((len(state.ids),3))
    for i in range(len(state.ids)):
        for j in range(i):
            delta=state.cell.minimum_image(tuple(a-b for a,b in zip(state.positions[i],state.positions[j])))
            r=sqrt(sum(x*x for x in delta))
            if r>=1.8:continue
            t=exp(-1.3*(r-1.1))
            energy+=.4*(t*t-2*t)
            force=np.asarray(delta)*(.8*1.3*t*(t-1)/r)
            forces[i]+=force;forces[j]-=force
    return energy,forces


def compare(args,name,cell,*,save_screen=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    state=State((1,2,3),(12.,1.,12.),((.8,2.,3.),(1.9,2.2,3.1),(3.2,2.3,3.4)),
        ((.1,-.05,.02),(-.2,.04,-.03),(.03,.02,-.04)),cell,types=(1,2,1))
    p=Morse(depth=.4,alpha=1.3,length=1.1,cutoff=1.8)
    write_data(root/'system.data',state,{})
    commands=['units lj','atom_style full','boundary '+' '.join('p' if v else 'f' for v in cell.periodic),
        'read_data system.data','pair_style morse 1.8','pair_coeff * * .4 1.3 1.1',
        'neighbor .3 bin','neigh_modify every 1 delay 0 check yes','reset_timestep 17','timestep .001',
        'fix evolve all nve','thermo 5','thermo_style custom step pe temp pxx pyy pzz pxy pxz pyz',
        'thermo_modify norm no','dump raw all custom 5 raw.dump id type mass x y z vx vy vz fx fy fz',
        'dump_modify raw sort id first yes format float %.17g']
    variants=list(product((False,True),repeat=3))
    for i,(vel,force,mass) in enumerate(variants):
        tag='d'+str(i)
        commands += ['dump '+tag+' all extxyz 5 '+tag+'.xyz',
            'dump_modify '+tag+' element C H first yes vel '+('yes' if vel else 'no')+
            ' forces '+('yes' if force else 'no')+' mass '+('yes' if mass else 'no')]
    commands.append('run 10')
    (root/'in.run').write_text('\n'.join(commands)+'\n')
    completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45)
    if save_screen:(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError(completed.stdout[-5000:]+completed.stderr)
    raw=list(iter_lammps_dump(root/'raw.dump'))
    raw_forces=[]
    lines=(root/'raw.dump').read_text().splitlines()
    for index,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):
            raw_forces.append(np.asarray([list(map(float,row.split()[-3:])) for row in lines[index+1:index+4]]))
    native=list(periodic_md(state.positions,state.velocities,cell,masses=state.masses,types=state.types,
        potentials=[p],dt=.001,steps=10,pressure=True))
    records=[]
    for i,(vel,force,mass) in enumerate(variants):
        tag='d'+str(i);options=dict(type_by_element=(('C',1),('H',2)))
        if not mass:options['mass_by_element']=(('C',12.),('H',1.))
        frames=list(iter_extxyz(root/(tag+'.xyz'),**options))
        maximum=np.zeros(7);physical=np.zeros(5);parser_error=0.
        if len(frames)!=len(raw):raise AssertionError('source extxyz frame count')
        for data,ref,source_force in zip(frames,raw,raw_forces):
            a,b=data.state,ref.state
            expected_v=b.velocities if vel else np.zeros((3,3))
            maximum=np.maximum(maximum,[np.max(abs(np.asarray(a.positions)-b.positions)),
                np.max(abs(np.asarray(a.velocities)-expected_v)),np.max(abs(np.asarray(a.cell.vectors)-cell.vectors)),
                max(abs(x-y) for x,y in zip(a.masses,b.masses)),abs(a.kinetic_energy-(b.kinetic_energy if vel else 0.)),
                np.max(abs(np.asarray(a.positions)-native[a.step-17].positions)),
                np.max(abs(np.asarray(a.velocities)-native[a.step-17].velocities)) if vel else 0.])
            if a.types!=b.types or a.cell.periodic!=cell.periodic or a.step!=b.step:
                raise AssertionError('source extxyz scalar identity')
            rounded=lambda rows:np.asarray([[float(format(value,'.6g')) for value in row] for row in rows])
            parser_error=max(parser_error,float(np.max(abs(np.asarray(a.positions)-rounded(b.positions)))),
                float(np.max(abs(np.asarray(a.velocities)-(rounded(b.velocities) if vel else 0.)))))
            if force:
                parser_error=max(parser_error,float(np.max(abs(np.asarray(data.properties['forces'])-rounded(source_force)))))
            result=evaluate(a,[p],virial=True)
            exact=evaluate(b,[p],virial=True)
            energy,forces=analytic(a)
            physical=np.maximum(physical,[abs(result.energy-float(data.attributes['Potential_energy'])),
                np.max(abs(np.asarray(result.forces)-data.properties['forces'])) if force else 0.,
                max(abs(result.energy-energy),float(np.max(abs(np.asarray(result.forces)-forces)))),
                abs(exact.energy-float(data.attributes['Potential_energy'])),np.max(abs(np.asarray(exact.forces)-source_force))])
        if max(maximum)>2e-5 or max(physical[:2])>2e-5 or max(physical[2:])>2e-12 or parser_error!=0.:
            raise AssertionError(('extxyz source',name,i,maximum,physical))
        a=frames[-1].state
        continued=list(periodic_md(a.positions,a.velocities,a.cell,masses=a.masses,types=a.types,
            potentials=[p],dt=.001,steps=6,pressure=True))
        continuation(args.out/(name+'-'+tag+'.npz'),continued)
        record=dict(case=name+'-'+tag,velocities=vel,forces=force,masses=mass,frames=len(frames),
            exact_restart=True,**dict(zip(('max_position','max_velocity','max_cell','max_mass','max_kinetic',
            'trajectory_position','trajectory_velocity'),map(float,maximum))),source_energy_difference=float(physical[0]),
            source_force_difference=float(physical[1]),analytic_difference=float(physical[2]),
            full_precision_source_energy_difference=float(physical[3]),full_precision_source_force_difference=float(physical[4]),
            parser_difference_from_rounded_source=parser_error)
        print(json.dumps(record),flush=True);records.append(record)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    records=[]
    for name,cell in (('orthogonal',Cell((4.,5.,6.))),
        ('triclinic',Cell((4.,5.,6.),(.6,-.4,.3))),
        ('partial',Cell((4.,5.,6.),(.6,-.4,.3),(True,False,True))),
        ('open',Cell((4.,5.,6.),periodic=(False,)*3))):
        records+=compare(args,name,cell)
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial EXTRA-DUMP',
        comparisons=records,conventions='All eight optional vel/forces/mass combinations, four boundary/cell '
        'controls and three frames per control are exported by unchanged source. Sorted custom dumps independently '
        'supply positions, velocities, masses and types. Native NVE trajectories use matched explicit Morse '
        'parameters. Missing velocities are zero and masses are supplied explicitly when the file omits them. '
        'Source header energies and per-atom forces are compared to parsed-state native and independent direct '
        'analytic Morse evaluation. Source extxyz retains default six-significant-digit output: its inherited '
        'DumpXYZ init_style rejects full optional-column format strings before DumpExtXYZ validation. '
        'Parser results exactly equal independently rounded full-precision custom dump values. Full-precision '
        'source force/energy comparisons separate physical agreement from output rounding. Lattice also uses '
        'six-digit source formatting; fixed cells here have exact short decimal entries. Source file positions '
        'are retained without origin shifts or image inference. '
        'All 32 imported states have exact embedded native continuations.'),indent=2)+'\n')


if __name__=='__main__':
    main()
