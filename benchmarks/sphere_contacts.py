"""Native rotating sphere contacts versus LAMMPS and analytic collisions."""

import argparse
from dataclasses import replace
import json
from math import exp, pi, sqrt
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from matterweave import Cell, GranularContact,GranularSDS,LennardJones, State, evaluate, velocity_verlet
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint


def write_data(path,state):
    with path.open('w') as stream:
        stream.write(f'Native spheres\n\n{len(state.ids)} atoms\n{max(state.types)} atom types\n')
        for axis,length in zip('xyz',state.cell.lengths):
            stream.write(f'0 {length:.17g} {axis}lo {axis}hi\n')
        if any(state.cell.tilts):
            stream.write(' '.join(format(v,'.17g') for v in state.cell.tilts)+' xy xz yz\n')
        stream.write('\nAtoms # sphere\n\n')
        for i,(t,r,x) in enumerate(zip(state.types,state.radii,state.positions),1):
            stream.write(f'{i} {t} {2*r:.17g} 1 '+ ' '.join(format(v,'.17g') for v in x)+'\n')
        stream.write('\nVelocities\n\n')
        for i,(v,w) in enumerate(zip(state.velocities,state.angular_velocities),1):
            stream.write(str(i)+' '+' '.join(format(x,'.17g') for x in (*v,*w))+'\n')


def modular_law(term):
    from matterweave import MDRContact
    if isinstance(term,MDRContact):
        law = 'mdr '+' '.join(format(v,'.17g') for v in (term.young,term.poisson,term.yield_stress,
            term.surface_energy,term.bulk_trigger,term.normal_damping))
        law += f' tangential {term.tangential} {term.tangential_stiffness:.17g} {term.tangential_damping:.17g} {term.friction:.17g}'
        law += f' damping mdr {term.damping_type}'
        if term.rolling is not None:law += ' rolling sds '+' '.join(format(v,'.17g') for v in term.rolling)
        if term.twisting is not None:
            law += ' twisting '+('marshall' if term.twisting == 'marshall' else 'sds '+' '.join(format(v,'.17g') for v in term.twisting))
        return law
    # This source requires a named damping model even for zero damping.
    damping = 'velocity' if term.damping == 'none' else term.damping
    normal_damping = 0. if term.damping == 'none' else term.normal_damping
    law = f'{term.method} {term.normal_stiffness:.17g} {normal_damping:.17g} '+\
        f'tangential {term.tangential} {term.tangential_stiffness:.17g} {term.tangential_damping:.17g} {term.friction:.17g} '+\
        f'damping {damping}'
    if hasattr(term,'unloading_stiffness'):
        normal=' '.join(format(v,'.17g') for v in (term.normal_stiffness,normal_damping,
            term.unloading_stiffness,term.adhesive_stiffness,term.plastic_range,term.cohesion_force))
        law='epa/linear '+normal+law[law.index(' tangential'):]
    elif hasattr(term,'plastic_fraction'):
        normal=' '.join(format(v,'.17g') for v in (term.young_modulus,normal_damping,term.poisson_ratio,
            term.plastic_fraction,term.cohesion_force,term.adhesive_stiffness,term.loading_exponent,term.adhesive_exponent))
        law='epa/nonlinear '+normal+law[law.index(' tangential'):]
    elif hasattr(term,'young_modulus'):
        normal = f'{term.young_modulus:.17g} {normal_damping:.17g} {term.poisson_ratio:.17g}'
        material = 'jkr' if getattr(term,'jkr',False) else 'dmt' if term.surface_energy else 'hertz/material'
        if term.surface_energy:
            normal += f' {term.surface_energy:.17g}'
        law = material+' '+normal+law[law.index(' tangential'):]
    if term.rolling is not None:
        law += ' rolling sds '+' '.join(f'{v:.17g}' for v in term.rolling)
    if term.twisting is not None:
        law += ' twisting '+('marshall' if term.twisting == 'marshall' else 'sds '+' '.join(f'{v:.17g}' for v in term.twisting))
    if term.limit_damping:
        law += ' limit_damping'
    return law


def reference(root,lmp,state,term,dt,steps,extra_fixes=(),return_cells=False):
    from matterweave import MDRContact
    mdr = isinstance(term,MDRContact)
    write_data(root/'spheres.data',state)
    if isinstance(term,LennardJones):
        pair = [f'pair_style lj/cut {term.cutoff:.17g}',
                f'pair_coeff * * {term.epsilon:.17g} {term.sigma:.17g}',
                'pair_modify shift '+('yes' if term.cutoff_mode == 'energy_shift' else 'no')]
    elif isinstance(term,GranularSDS) or mdr:
        pair = ['pair_style granular','pair_coeff * * '+modular_law(term)]
    else:
        style = ('gran/hertz/history' if term.method == 'hertz' else
                 'gran/hooke/history' if term.history else 'gran/hooke')
        pair = [f'pair_style {style} {term.normal_stiffness:.17g} {term.tangential_stiffness:.17g} '
            f'{term.normal_damping:.17g} {term.tangential_damping:.17g} {term.friction:.17g} 1'+
            (' limit_damping' if term.limit_damping else ''),'pair_coeff * *']
    lines = ['units lj','atom_style sphere'+(' 1' if mdr else ''),'newton off','boundary '+ ' '.join('p' if p else 'f' for p in state.cell.periodic),
        'atom_modify sort 0 0.0','read_data spheres.data','comm_modify vel yes']
    lines += [f'set atom {i} mass {m:.17g}' for i,m in enumerate(state.masses,1)]
    lines += [*pair,
        'neighbor .2 bin','neigh_modify every 10 delay 0 check no','fix integrate all nve/sphere',*extra_fixes,
        'compute trans all temp','compute_modify trans extra/dof 0','compute rot all erotate/sphere',
        'compute pressure all pressure trans','thermo_style custom step ke c_rot press pxx pyy pzz pxy pxz pyz',
        'thermo_modify temp trans press pressure norm no format float %.17g','thermo 1',
        'dump frames all custom 1 spheres.dump id xu yu zu vx vy vz fx fy fz omegax omegay omegaz tqx tqy tqz radius',
        'dump_modify frames sort id format float %.17g',f'timestep {dt:.17g}',f'run {steps}']
    if mdr:
        from dataclasses import replace
        lines=[line for line in lines if not line.startswith('timestep ')]
        location=next(i for i,line in enumerate(lines) if line.startswith('fix integrate'))
        lines.insert(location,f'timestep {dt:.17g}')
        wall_lines = []
        for w,(axis,position,side,gamma,velocity) in enumerate(term.walls):
            point=[0.,0.,0.];point['xyz'.index(axis)]=position
            normal=[0.,0.,0.];normal['xyz'.index(axis)]=1. if side=='lower' else -1.
            wall_lines += [f'region wall{w} plane '+' '.join(map(str,point+normal)),
                f'fix wall{w} all wall/gran/region granular '+modular_law(replace(term,surface_energy=gamma))+f' region wall{w}']
            if any(velocity):
                raise ValueError('source MDR harness uses stationary walls')
        from benchmarks.region_walls import source_region
        for w,(region,gamma) in enumerate(term.region_walls,len(term.walls)):
            from matterweave import UnionRegion,IntersectionRegion
            if type(region) in (UnionRegion,IntersectionRegion):
                import re
                from benchmarks.boolean_regions import source_regions
                command='\n'.join(source_regions(region,dual=False));command=re.sub(r'\bchild[0-9]+\b',lambda match:'wall'+str(w)+'_'+match[0],command)
            else:command=source_region(region)
            command=command.replace('container','wall'+str(w)).replace('mw_','mw'+str(w)+'_')
            wall_lines += [command,f'fix wall{w} all wall/gran/region granular '+modular_law(replace(term,surface_energy=gamma))+f' region wall{w}']
        location=next(i for i,line in enumerate(lines) if line.startswith('compute trans'))
        lines[location:location]=wall_lines+['run 0']
        lines=[line.replace('neigh_modify every 10','neigh_modify every 1') for line in lines]
        from matterweave.mdr import PROPERTIES
        lines=[line+' '+' '.join('d_'+name for name in PROPERTIES) if line.startswith('dump frames') else line for line in lines]
    (root/'in.run').write_text('\n'.join(lines)+'\n')
    result = subprocess.run([lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=60)
    (root/'screen.txt').write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError(result.stdout[-5000:]+result.stderr)
    thermo = np.array([list(map(float,line.split())) for line in result.stdout.splitlines()
        if len(line.split()) == 10 and line.split()[0].isdigit()])
    np.testing.assert_array_equal(thermo[:,0],np.arange(steps+1))
    lines = iter((root/'spheres.dump').read_text().splitlines())
    frames,cells = [],[]
    for step in range(steps+1):
        assert next(lines) == 'ITEM: TIMESTEP' and int(next(lines)) == step
        assert next(lines) == 'ITEM: NUMBER OF ATOMS' and int(next(lines)) == len(state.ids)
        header = next(lines)
        bounds = [list(map(float,next(lines).split())) for _ in range(3)]
        xy,xz,yz = (row[2] for row in bounds) if 'xy' in header.split() else (0.,0.,0.)
        lengths = (bounds[0][1]-bounds[0][0]-max(0.,xy,xz,xy+xz)+min(0.,xy,xz,xy+xz),
                   bounds[1][1]-bounds[1][0]-max(0.,yz)+min(0.,yz),bounds[2][1]-bounds[2][0])
        cells.append(Cell(lengths,(xy,xz,yz),state.cell.periodic))
        assert next(lines).startswith('ITEM: ATOMS id xu yu zu')
        frames.append(np.array([list(map(float,next(lines).split())) for _ in state.ids]))
    return (thermo,frames,cells) if return_cells else (thermo,frames)


def compare(args,name,state,term,dt,steps):
    with TemporaryDirectory() as tmp:
        thermo,snapshots = reference(Path(tmp),args.lmp,state,term,dt,steps)
    start = perf_counter()
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        radii=state.radii,angular_velocities=state.angular_velocities,potentials=[term],dt=dt,steps=steps,pressure=True))
    elapsed = perf_counter()-start
    errors = np.zeros(7)
    for frame,row,atoms in zip(frames,thermo,snapshots):
        errors = np.maximum(errors,[np.max(abs(frame.positions-atoms[:,1:4])),
            np.max(abs(frame.velocities-atoms[:,4:7])),np.max(abs(frame.forces-atoms[:,7:10])),
            np.max(abs(frame.angular_velocities-atoms[:,10:13])),np.max(abs(frame.torques-atoms[:,13:16])),
            abs(frame.kinetic_energy-(row[1]+row[2])),np.max(abs(np.array(frame.pressure_tensor)-row[4:10]))])
    if np.max(errors) > 1e-8:
        raise AssertionError(f'{name}: {errors}')
    checkpoint = args.out/f'{name}-restart.npz'
    midpoint = steps//2
    save_checkpoint(checkpoint,frames[midpoint])
    for actual,expected in zip(restart(checkpoint,steps=steps-midpoint,pressure=True),frames[midpoint:]):
        for field in ('positions','velocities','forces','angular_velocities','torques'):
            np.testing.assert_array_equal(getattr(actual,field),getattr(expected,field))
        assert actual.contact_history == expected.contact_history
        assert actual.potential_energy == expected.potential_energy
        assert actual.pressure_tensor == expected.pressure_tensor
    result = dict(case=name,particles=len(state.ids),frames=len(frames),max_position=float(errors[0]),
        max_velocity=float(errors[1]),max_force=float(errors[2]),max_angular_velocity=float(errors[3]),
        max_torque=float(errors[4]),max_total_kinetic_energy=float(errors[5]),max_pressure_tensor=float(errors[6]),
        peak_remembered_contacts=max(len(f.contact_history) for f in frames),exact_restart=True,
        native_seconds=elapsed)
    print(json.dumps(result),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    pair = State([0,1],[1.,2.],[[2.,2.,2.],[3.01,2.,2.]],[[.5,.3,.1],[-.25,-.1,0.]],Cell([8.]*3),
        radii=[.5,.5],angular_velocities=[[.1,.2,.3],[-.2,.1,-.3]])
    rng = np.random.default_rng(812)
    sites = np.array([(i,j,k) for i in range(4) for j in range(4) for k in range(4)])
    dense = State(range(len(sites)),rng.uniform(.8,2.,len(sites)),
        (sites+.25)*.96+rng.uniform(-.025,.025,sites.shape),rng.normal(0.,.08,sites.shape),Cell([3.84]*3),
        radii=rng.uniform(.46,.55,len(sites)),angular_velocities=rng.normal(0.,.2,sites.shape))
    results = []
    for method,history in (('hooke',False),('hooke',True),('hertz',True)):
        term = GranularContact(normal_stiffness=1000.,normal_damping=4.,tangential_damping=2.,friction=.4,
                              method=method,history=history,tangential_stiffness=300.)
        name = method+('-history' if history else '')
        results.append(compare(args,name+'-impact',pair,term,.0005,400))
        results.append(compare(args,name+'-dense',dense,term,.0002,80))
    # Closed-form restitution for a Hooke spring and mass-weighted dashpot.
    initial = State([0,1],[1.,2.],[[0.,0.,0.],[1.,0.,0.]],[[.4,0.,0.],[-.2,0.,0.]],radii=[.5,.5])
    term = GranularContact(normal_stiffness=100.,normal_damping=1.)
    frequency = sqrt(100/(2/3)-.25)
    exact = exp(-pi/(2*frequency))
    restitution = []
    for dt in (.0002,.0001,.00005,.000025,.0000125):
        last = list(velocity_verlet(initial,[term],dt,round(.32/dt)))[-1][0]
        value = (last.velocities[1][0]-last.velocities[0][0])/.6
        restitution.append(dict(dt=dt,measured=value,error=abs(value-exact)))
    assert restitution[-1]['error'] < 3e-4
    assert restitution[-1]['error'] < restitution[0]['error']/5
    # Hertz elastic force and energy from their independent closed forms.
    initial = replace(initial,positions=[[0.,0.,0.],[.9,0.,0.]])
    result = evaluate(initial,[GranularContact(normal_stiffness=100.,method='hertz')])
    analytic = dict(restitution_exact=exact,restitution=restitution,
        hertz_force_error=abs(result.forces[1][0]-100*.1*sqrt(.1*.25)),
        hertz_energy_error=abs(result.energy-.4*100*.1**2*sqrt(.1*.25)))
    assert analytic['hertz_force_error'] < 1e-12 and analytic['hertz_energy_error'] < 1e-12
    version = subprocess.run([args.lmp,'-h'],capture_output=True,text=True,check=True,timeout=30).stdout
    version = next(line.strip() for line in version.splitlines() if 'Simulator -' in line)
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        lammps_version=version,comparisons=results,analytic=analytic,
        conventions='LJ reduced units; solid sphere inertia 2/5*m*R^2; radius lever arms; native elastic energy is diagnostic, classic LAMMPS reports zero pair energy.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
