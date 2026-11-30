"""Unchanged general-triclinic source dumps and explicit canonical rotation."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,Coulomb,GayBerne,evaluate,read_lammps_dump
from matterweave.array_md import periodic_md
from matterweave.rotation import matrix,multiply,quaternion,to_space
from benchmarks.native_physics import write_data as write_points
from benchmarks.ellipsoids import write_data as write_bodies
from benchmarks.mixed_aspheres import continuation
from tests.test_dump_import import sample


def general_data(path,s,basis,origin):
    extra={}
    if s.semiaxes is not None:
        extra=dict(quaternions=tuple(multiply(basis,q) for q in s.quaternions),
            angular_momenta=tuple(to_space(basis,l) for l in s.angular_momenta))
    general=replace(s,positions=tuple(tuple(a+b for a,b in zip(to_space(basis,x),origin)) for x in s.positions),
        velocities=tuple(to_space(basis,v) for v in s.velocities),**extra)
    if s.semiaxes is not None:write_bodies(path,general)
    else:write_points(path,general,{})
    lines=[];inserted=False
    for line in path.read_text().splitlines():
        if any(line.endswith(suffix) for suffix in ('xlo xhi','ylo yhi','zlo zhi','xy xz yz')):
            if not inserted:
                lines += [' '.join(format(v,'.17g') for v in to_space(basis,vector))+' '+name
                    for vector,name in zip(s.cell.vectors,('avec','bvec','cvec'))]
                lines += [' '.join(format(v,'.17g') for v in origin)+' abc origin']
                inserted=True
            continue
        lines.append(line)
    path.write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    records=[]
    coordinates={'cartesian':'x y z','unwrapped':'xu yu zu','scaled':'xs ys zs','scaled_unwrapped':'xsu ysu zsu'}
    for number,rotation in enumerate(((.72,-.21,.43,.13),(.53,.22,.66,-.31)),1):
        basis=quaternion(rotation);origin=(.3,-.7,1.1)
        for body in ('point','ellipsoid'):
            s=sample(body)
            if body=='ellipsoid':s=replace(s,charges=(0.,0.))
            root=args.out/('basis'+str(number)+'-'+body);root.mkdir(exist_ok=True)
            general_data(root/'system.data',s,basis,origin)
            columns='id type mass {coords} ix iy iz vx vy vz'+(' q' if body=='point' else '')
            commands=['units lj','atom_style '+('full' if body=='point' else 'ellipsoid'),
                'read_data system.data','pair_style zero 1.','pair_coeff * *',f'reset_timestep {s.step}','run 0']
            rename=''
            if body=='ellipsoid':
                # Computed quaternion/shape columns retain restricted values;
                # native angmom attributes are rotated by the dump writer.
                commands.insert(-1,'compute geometry all property/atom shapex shapey shapez quatw quati quatj quatk')
                columns += ' '+' '.join('c_geometry['+str(i)+']' for i in range(1,8))+' angmomx angmomy angmomz'
                rename=' '+' '.join('colname '+str(i)+' '+name for i,name in enumerate(
                    ('shapex','shapey','shapez','quatw','quati','quatj','quatk'),13))
            for name,coords in coordinates.items():
                commands += ['write_dump all custom '+name+'.dump '+columns.format(coords=coords)+
                    ' modify sort id format float %.17g triclinic/general yes'+rename]
            (root/'in.run').write_text('\n'.join(commands)+'\n')
            result=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45)
            if result.returncode:raise RuntimeError(result.stdout[-5000:]+result.stderr)
            p=(Coulomb(1.8) if body=='point' else GayBerne(((1,1,.2,.3,1.8),(2,2,.3,.3,1.8)),
                ((1,.8,1.1,.6),(2,1.2,.7,.9))))
            expected=evaluate(s,[p],virial=True)
            for name in coordinates:
                imported=read_lammps_dump(root/(name+'.dump'))
                state=imported.state
                differences=[float(np.max(abs(np.asarray(state.positions)-s.positions))),
                    float(np.max(abs(np.asarray(state.velocities)-s.velocities))),
                    float(np.max(abs(np.asarray(state.cell.vectors)-s.cell.vectors))),
                    float(np.max(abs(np.asarray(imported.source_to_native)-np.asarray(matrix(basis)).T)))]
                position_bound=(4*np.finfo(float).eps*512*max(np.abs(s.cell.vectors).sum(axis=0))
                    if name=='scaled_unwrapped' else 2e-13)
                if differences[0]>position_bound or max(differences[1:])>2e-13:
                    raise AssertionError(('source general coordinates',number,body,name,differences,position_bound))
                mass_error=max(abs(a-b) for a,b in zip(state.masses,s.masses))
                if state.ids!=s.ids or state.types!=s.types or mass_error>5e-15 or state.charges!=s.charges or imported.origin!=origin:
                    raise AssertionError('source general scalar properties/origin')
                angular=orientation=0.
                if body=='ellipsoid':
                    angular=float(np.max(abs(np.asarray(state.angular_momenta)-s.angular_momenta)))
                    orientation=max(float(np.max(abs(np.asarray(matrix(a))-matrix(b)))) for a,b in zip(state.quaternions,s.quaternions))
                    if max(angular,orientation)>2e-13:raise AssertionError(('source general rotation',angular,orientation))
                actual=evaluate(state,[p],virial=True)
                physical=[abs(actual.energy-expected.energy),float(np.max(abs(np.asarray(actual.forces)-expected.forces))),
                    float(np.max(abs(np.asarray(actual.virial)-expected.virial)))]
                if max(physical)>2e-12:raise AssertionError(('canonical model functional',body,name,physical))
                extra=(dict(semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta)
                    if body=='ellipsoid' else {})
                frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
                    charges=state.charges,potentials=[p],dt=.0001,steps=6,pressure=True,**extra))
                label='basis'+str(number)+'-'+body+'-'+name
                continuation(args.out/(label+'.npz'),frames)
                record=dict(case=label,source_position_roundoff_bound=position_bound,max_position=differences[0],
                    max_velocity=differences[1],max_cell=differences[2],max_basis_rotation=differences[3],
                    max_angular_momentum=angular,max_orientation_matrix=orientation,max_mass=mass_error,
                    canonical_energy_difference=physical[0],canonical_force_difference=physical[1],
                    canonical_work_difference=physical[2],exact_restart=True)
                records.append(record);print(json.dumps(record),flush=True)
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial ASPHERE',
        comparisons=records,conventions='Unchanged source write_dump triclinic/general yes from general '
        'data-file cells. Explicit input rotations and origins give independent expected canonical coordinates. '
        'Native vector attributes are rotated by source, while computed quaternion/shape columns stay restricted. '
        'The reader defaults to that source orientation convention. Input velocity/momentum/quaternion rotations '
        'are supplied consistently. Point and ellipsoid functional differences are native evaluations of '
        'the analytic expected and parsed states, not source force comparisons. Source pack_xsu loses low '
        'fractional bits through its IMGMAX=512 arithmetic; bounds are recorded.'),indent=2)+'\n')


if __name__=='__main__':
    main()
