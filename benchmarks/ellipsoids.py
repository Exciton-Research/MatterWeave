"""Native Gay-Berne forces, torques and rigid-rotor dynamics versus LAMMPS."""

import argparse
from dataclasses import replace
import json
from math import pi
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,GayBerne,NoseHoover,State,evaluate,read_lammps_data,velocity_verlet
from matterweave.npt import AnisotropicNPT,StressNPT,TriclinicNPT
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.rotation import multiply,quaternion
from matterweave import RESquared


def system():
    rng = np.random.default_rng(51911)
    sites = np.array([(i,j,k) for i in range(3) for j in range(3) for k in range(3)])
    types = 1+sites.sum(axis=1)%3
    shapes = {1:(.4,.55,.9),2:(.65,.45,.75),3:(.5,.5,.5)}
    state = State(range(len(sites)),np.where(types == 1,1.,np.where(types == 2,2.,1.5)),
        1.+3.*sites+rng.uniform(-.03,.03,sites.shape),rng.normal(0.,.1,sites.shape),
        Cell([12.]*3,[.3,-.2,.1]),types=types,semiaxes=[shapes[t] for t in types],
        quaternions=[quaternion(row) for row in rng.normal(size=(len(sites),4))],
        angular_momenta=rng.normal(0.,.1,sites.shape))
    term = GayBerne([(1,1,.4,1.,4.5),(2,2,.3,1.1,4.5),(3,3,.2,1.,4.5)],
                   [(1,1.,.8,.4),(2,.7,1.2,.5),(3,1.,1.,1.)])
    return state,term


def write_data(path,state,constraints=None):
    with path.open('w') as stream:
        print('Native ellipsoid benchmark\n',file=stream)
        extended = sum(any(row) for row in state.semiaxes)
        print(f'{len(state.ids)} atoms\n{extended} ellipsoids\n{max(state.types)} atom types\n',file=stream)
        if constraints is not None:
            print(f'{len(constraints.bonds)} bonds\n{len(constraints.bonds)} bond types\n',file=stream)
        for name,length in zip('xyz',state.cell.lengths):
            print(f'0 {length:.17g} {name}lo {name}hi',file=stream)
        if any(state.cell.tilts):
            print(*state.cell.tilts,'xy xz yz',file=stream)
        print('\nAtoms # '+('hybrid' if constraints is not None else 'ellipsoid')+'\n',file=stream)
        for i,(mass,label,shape,x) in enumerate(zip(state.masses,state.types,state.semiaxes,state.positions),1):
            flag = int(any(shape))
            density = mass/((4*pi/3)*np.prod(shape)) if flag else mass
            if constraints is None:
                print(i,label,flag,f'{density:.17g}',*(f'{v:.17g}' for v in x),file=stream)
            else:
                print(i,label,*(f'{v:.17g}' for v in x),flag,f'{density:.17g}',1,file=stream)
        if extended:
            print('\nEllipsoids\n',file=stream)
        for i,(shape,q) in enumerate(zip(state.semiaxes,state.quaternions),1):
            if any(shape):
                print(i,*(f'{v:.17g}' for v in (*(2*a for a in shape),*q)),file=stream)
        print('\nVelocities\n',file=stream)
        for i,(v,l) in enumerate(zip(state.velocities,state.angular_momenta),1):
            print(i,*(f'{x:.17g}' for x in (*v,*l)),file=stream)
        if constraints is not None:
            print('\nBonds\n',file=stream)
            index = {pid:i for i,pid in enumerate(state.ids,1)}
            for number,(a,b,_) in enumerate(constraints.bonds,1):
                print(number,number,index[a],index[b],file=stream)


def reference(directory,lmp,state,term,dt,steps,nvt=None,npt=None,return_cells=False,thermostat=None,constraints=None):
    write_data(directory/'system.data',state,constraints)
    style = (f'pair_style resquared {term.cutoff}' if isinstance(term,RESquared) else
             f'pair_style gayberne {term.gamma} {term.nu} {term.mu} {term.cutoff}')
    lines = ['units lj','atom_style '+('hybrid ellipsoid bond' if constraints is not None else 'ellipsoid'),
        'read_data system.data',style]
    if constraints is not None:
        if npt is not None:
            raise ValueError('constrained source asphere controls use a fixed cell')
        lines += ['bond_style harmonic','special_bonds lj/coul 1 1 1']
        lines += [f'bond_coeff {number} 0. {length:.17g}' for number,(_,_,length) in enumerate(constraints.bonds,1)]
    wells = {row[0]:row[1:] for row in term.well_depths}
    for a,b,epsilon,sigma,cutoff in term.coefficients:
        lines.append(f'pair_coeff {a} {b} '+' '.join(f'{v:.17g}' for v in (epsilon,sigma,*wells[a],*wells[b],cutoff)))
    if npt is not None:
        target,pf = npt.targets(npt.ramp_steps or 0)
        pressure = f'iso {npt.pressure} {pf} {npt.pdamp}'
        if isinstance(npt,AnisotropicNPT):
            pressure = f'aniso {npt.pressure} {pf} {npt.pdamp}'
        if isinstance(npt,TriclinicNPT):
            pressure = f'tri {npt.pressure} {pf} {npt.pdamp}'
        if isinstance(npt,StressNPT):
            pressure = ' '.join(f'{name} {(npt.pressure if a < 3 else 0)+dev:.17g} '
                f'{(pf if a < 3 else 0)+dev:.17g} {npt.pdamp}' for a,(name,dev) in
                enumerate(zip(('x','y','z','xy','xz','yz'),npt.deviatoric)))
        integration = [f'fix integrate all npt/asphere temp {npt.temperature} {target} {npt.tdamp} '
            f'{pressure} tchain {npt.tchain} pchain {npt.pchain} tloop {npt.tloop} ploop {npt.ploop} '
            f'mtk '+('yes' if npt.mtk else 'no')+' fixedpoint 0 0 0 flip no'+
            (f' nreset {npt.reference_reset_steps}' if isinstance(npt,StressNPT) else ''),
            'compute_modify integrate_temp extra/dof 0',
            'compute center_temperature all temp','compute_modify center_temperature extra/dof 0',
            'compute center_pressure all pressure center_temperature','fix_modify integrate press center_pressure']
    elif nvt is None:
        integration = ['fix integrate all nve/asphere']
    else:
        target = nvt.final_temperature if nvt.final_temperature is not None else nvt.temperature
        integration = [f'fix integrate all nvt/asphere temp {nvt.temperature} {target} {nvt.tdamp} '
                       f'tchain {nvt.tchain} tloop {nvt.tloop}','compute_modify integrate_temp extra/dof 0']
    if thermostat is not None:
        target = thermostat.final_temperature if thermostat.final_temperature is not None else thermostat.temperature
        integration.append(f'fix bath all langevin {thermostat.temperature} {target} {thermostat.damp} {thermostat.seed}'+
            (f' angmom {thermostat.angmom}' if thermostat.angmom is not None else '')+
            (' zero yes' if thermostat.zero else ''))
    rotation_group = 'all'
    if any(not any(row) for row in state.semiaxes):
        rotation_group = 'bodies'
        if nvt is not None or npt is not None:
            raise ValueError('mixed point/asphere source controls require separate source ensemble groups')
        body_ids = [str(i+1) for i,axes in enumerate(state.semiaxes) if any(axes)]
        integration[:1] = [('group bodies id '+' '.join(body_ids)) if body_ids else 'group bodies empty',
            'group points subtract all bodies','fix integrate bodies nve/asphere','fix integrate_points points nve']
    if constraints is not None:
        integration += [f'fix distances all rattle {constraints.tolerance:.17g} {constraints.max_iterations} 0 b '+
            ' '.join(str(number) for number in range(1,len(constraints.bonds)+1))]
    lines += [f'pair_modify mix {term.mix} shift '+('yes' if term.cutoff_mode == 'energy_shift' else 'no'),
        'neighbor .3 bin','neigh_modify every 1 delay 0 check yes',*integration,
        'compute trans all ke',f'compute rot {rotation_group} erotate/asphere',f'compute temperature {rotation_group} temp/asphere',
        'compute_modify temperature extra/dof 0','compute translation_temperature all temp',
        'compute_modify translation_temperature extra/dof 0','compute tensor all pressure translation_temperature',
        'compute orient all property/atom quatw quati quatj quatk',
        'thermo_style custom step pe c_trans c_rot press pxx pyy pzz pxy pxz pyz',
        'thermo_modify press tensor norm no format float %.17g','thermo 1',
        'dump frames all custom 1 dump id xu yu zu vx vy vz fx fy fz c_orient[1] c_orient[2] c_orient[3] c_orient[4] angmomx angmomy angmomz tqx tqy tqz',
        'dump_modify frames sort id format float %.17g',f'timestep {dt}',f'run {steps}']
    (directory/'in.run').write_text('\n'.join(lines)+'\n')
    result = subprocess.run([lmp,'-in','in.run','-log','none'],cwd=directory,capture_output=True,text=True,timeout=45)
    if result.returncode:
        raise RuntimeError(result.stdout[-5000:]+result.stderr)
    thermo = [list(map(float,line.split())) for line in result.stdout.splitlines()
              if len(line.split()) == 11 and line.split()[0].isdigit()]
    assert len(thermo) == steps+1
    lines = iter((directory/'dump').read_text().splitlines())
    frames,cells = [],[]
    for step in range(steps+1):
        assert next(lines) == 'ITEM: TIMESTEP' and int(next(lines)) == step
        assert next(lines) == 'ITEM: NUMBER OF ATOMS' and int(next(lines)) == len(state.ids)
        header = next(lines)
        bounds = [list(map(float,next(lines).split())) for _ in range(3)]
        tilted = 'xy' in header.split()
        xy,xz,yz = (row[2] for row in bounds) if tilted else (0.,0.,0.)
        lengths = [bounds[0][1]-bounds[0][0]-max(0.,xy,xz,xy+xz)+min(0.,xy,xz,xy+xz),
                   bounds[1][1]-bounds[1][0]-max(0.,yz)+min(0.,yz),bounds[2][1]-bounds[2][0]]
        cells.append(Cell(lengths,(xy,xz,yz)))
        assert next(lines).startswith('ITEM: ATOMS')
        frames.append(np.array([list(map(float,next(lines).split())) for _ in state.ids]))
    return (np.array(thermo),frames,cells) if return_cells else (np.array(thermo),frames)


def compare(args,name,state,term,dt,steps,nvt=None):
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        thermo,atoms = reference(directory,args.lmp,state,term,dt,steps,nvt=nvt)
        imported = read_lammps_data(directory/'system.data')
        np.testing.assert_allclose(imported.state.masses,state.masses,rtol=0,atol=5e-15)
        np.testing.assert_array_equal(imported.state.angular_momenta,state.angular_momenta)
        np.testing.assert_array_equal(imported.state.semiaxes,state.semiaxes)
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,
        potentials=[term],dt=dt,steps=steps,pressure=True,nvt=nvt))
    errors = np.zeros(9)
    for frame,row,snapshot in zip(frames,thermo,atoms):
        errors = np.maximum(errors,[np.max(abs(frame.positions-snapshot[:,1:4])),
            np.max(abs(frame.velocities-snapshot[:,4:7])),np.max(abs(frame.forces-snapshot[:,7:10])),
            np.max(abs(frame.quaternions-snapshot[:,10:14])),np.max(abs(frame.angular_momenta-snapshot[:,14:17])),
            np.max(abs(frame.torques-snapshot[:,17:20])),abs(frame.potential_energy-row[1]),
            abs(frame.rotational_kinetic_energy-row[3]),np.max(abs(np.array(frame.pressure_tensor)-row[5:11]))])
    if np.max(errors) > 1e-5:
        raise AssertionError(f'{name}: {errors}')
    # Compare forces on identical states separately from the different rotor
    # integration algorithms (native symmetric splitting versus Richardson).
    same = np.zeros(4)
    for index in (0,steps):
        snapshot = atoms[index]
        current = replace(state,positions=snapshot[:,1:4],velocities=snapshot[:,4:7],
            quaternions=snapshot[:,10:14],angular_momenta=snapshot[:,14:17])
        result = evaluate(current,[term],virial=True)
        same = np.maximum(same,[np.max(abs(np.array(result.forces)-snapshot[:,7:10])),
            np.max(abs(np.array(result.torques)-snapshot[:,17:20])),abs(result.energy-thermo[index,1]),
            abs(current.rotational_kinetic_energy-thermo[index,3])])
    if np.max(same) > 1e-10:
        raise AssertionError(f'{name}, same-state force/torque/energy: {same}')
    checkpoint = args.out/f'{name}.npz'
    midpoint = steps//2
    save_checkpoint(checkpoint,frames[midpoint])
    actual = list(restart(checkpoint,steps=steps-midpoint,pressure=True))
    assert len(actual) == len(frames[midpoint:])
    for a,b in zip(actual,frames[midpoint:]):
        for key in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        assert a.kinetic_energy == b.kinetic_energy and a.pressure_tensor == b.pressure_tensor
        assert a.extended_energy == b.extended_energy and a.chain_state == b.chain_state
    initial = frames[0].potential_energy+frames[0].kinetic_energy
    row = dict(case=name,particles=len(state.ids),frames=len(frames),dt=dt,
        max_position=float(errors[0]),max_velocity=float(errors[1]),max_force=float(errors[2]),
        max_quaternion=float(errors[3]),max_angular_momentum=float(errors[4]),max_torque=float(errors[5]),
        max_potential_energy=float(errors[6]),max_rotational_energy=float(errors[7]),max_pressure=float(errors[8]),
        same_state_force=float(same[0]),same_state_torque=float(same[1]),same_state_potential_energy=float(same[2]),
        same_state_rotational_energy=float(same[3]),exact_restart=True)
    if nvt is None:
        row['max_energy_drift_per_particle'] = max(abs(f.potential_energy+f.kinetic_energy-initial) for f in frames)/len(state.ids)
    elif frames[0].extended_energy is not None:
        row['max_extended_energy_drift_per_particle'] = max(abs(f.extended_energy-frames[0].extended_energy) for f in frames)/len(state.ids)
    print(json.dumps(row),flush=True)
    return row


def mixed_reference_defect(args,state=None,term=None):
    from math import cos,sin
    if state is None:
        state = State([0,1],[1.,2.],[[1.,1.,1.],[3.8,1.6,1.4]],[[0.,0.,0.]]*2,Cell([16.]*3),types=[1,2],
            semiaxes=[(.5,.8,1.1),(.5,.5,.5)],quaternions=[(.9,.2,.3,.1),(.8,-.1,.2,.3)])
    if term is None:
        term = GayBerne([(1,1,.4,1.,6.),(2,2,.5,1.2,6.)],[(1,.8,1.2,.5),(2,1.,1.,1.)],mu=2.)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        _,atoms = reference(folder,args.lmp,state,term,.001,0)
        derivative = []
        h = 1e-5
        for axis in range(3):
            energies = []
            for sign in (-1,1):
                turn = [cos(h/2),0.,0.,0.]
                turn[axis+1] = sign*sin(h/2)
                q = list(state.quaternions)
                q[0] = multiply(turn,q[0])
                thermo,_ = reference(folder,args.lmp,replace(state,quaternions=q),term,.001,0)
                energies.append(thermo[0,1])
            derivative.append(-(energies[1]-energies[0])/(2*h))
    actual = evaluate(state,[term])
    native_error = float(np.max(abs(np.array(actual.torques[0])-derivative)))
    reference_error = float(np.max(abs(atoms[0][0,17:20]-derivative)))
    if native_error > 2e-9:
        raise AssertionError(f'mixed-shape torque energy derivative: native={native_error}, reference={reference_error}')
    return dict(mu=2.,reference_energy_derivative_torque=derivative,native_torque=actual.torques[0],
        reference_torque=atoms[0][0,17:20].tolist(),native_max_error=native_error,reference_max_error=reference_error,
        reference_discrepancy=reference_error > 2e-9,
        source='PairGayBerne::gayberne_lj dchi omits mu*chi^((mu-1)/mu); native uses the analytic energy derivative.')


def analytic_checks():
    from math import cos,sin
    term = GayBerne([(1,1,.4,1.,6.)],[(1,1.,1.,.2)])
    state = State([0,1],[1.,1.],[[0.,0.,0.],[2.,0.,0.]],[[0.,0.,0.]]*2,semiaxes=[(.5,.5,1.)]*2)
    expected = 4*.4*((1/2)**12-(1/2)**6)*1.25
    side = evaluate(state,[term])
    end = evaluate(replace(state,positions=[[0.,0.,0.],[0.,0.,3.]]),[term])
    rotor = State([0],[2.],[[0.,0.,0.]],[[0.,0.,0.]],semiaxes=[(.5,.8,1.1)],angular_momenta=[(0.,0.,.3)])
    angle = .3/rotor.principal_moments_of_inertia[0][2]
    final,_ = list(velocity_verlet(rotor,[],.002,500))[-1]
    expected_q = (cos(angle/2),0.,0.,sin(angle/2))
    errors = dict(side_energy=abs(side.energy-expected),end_energy=abs(end.energy-.2*expected),
        principal_axis_quaternion=float(np.max(abs(np.array(final.quaternions[0])-expected_q))),
        principal_axis_energy=abs(final.kinetic_energy-rotor.kinetic_energy))
    if max(errors.values()) > 2e-13:
        raise AssertionError(f'analytic ellipsoid checks: {errors}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state,term = system()
    # The reference's mixed ellipsoid/LJ-sphere torque omits a mu-dependent
    # derivative factor. Use fully anisotropic particles for the mu=2
    # trajectory gate and exercise mixed shapes with the correct mu=1 control.
    axes = [(.6,.7,.9) if label == 3 else a for label,a in zip(state.types,state.semiaxes)]
    ellipsoids = replace(state,semiaxes=axes)
    anisotropic = replace(term,well_depths=[(1,1.,.8,.4),(2,.7,1.2,.5),(3,.8,1.1,.6)])
    rows = [compare(args,'ellipsoids',ellipsoids,anisotropic,.002,50),
            compare(args,'ellipsoids-refined',ellipsoids,anisotropic,.001,100)]
    rows.append(compare(args,'mixed-mu1',state,replace(term,mu=1.),.002,50))
    rows.append(compare(args,'arithmetic',ellipsoids,replace(anisotropic,mix='arithmetic'),.002,50))
    sphere = replace(state,semiaxes=[(.5,.5,.5)]*len(state.ids))
    spherical = replace(term,well_depths=[(1,1.,1.,1.),(2,1.,1.,1.),(3,1.,1.,1.)],cutoff_mode='energy_shift')
    rows.append(compare(args,'spherical-limit',sphere,spherical,.002,50))
    rows.append(compare(args,'nvt-single',ellipsoids,anisotropic,.002,50,nvt=NoseHoover(.06,.2,tchain=1)))
    rows.append(compare(args,'nvt-chains',ellipsoids,anisotropic,.002,50,nvt=NoseHoover(.06,.2,tchain=3,tloop=2)))
    rows.append(compare(args,'nvt-ramp',ellipsoids,anisotropic,.002,50,
                        nvt=NoseHoover(.04,.2,tchain=3,tloop=2,final_temperature=.08,ramp_steps=50)))
    if rows[1]['max_quaternion'] > .3*rows[0]['max_quaternion']:
        raise AssertionError('rotor algorithm difference must converge with timestep')
    if rows[1]['max_energy_drift_per_particle'] > .3*rows[0]['max_energy_drift_per_particle']:
        raise AssertionError('native energy error must converge at second order')
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=rows,analytic_errors=analytic_checks(),mixed_reference_defect=mixed_reference_defect(args),
        conventions='Semiaxes; wxyz body-to-space quaternions; space angular momentum; native symmetric principal-axis splitting; LAMMPS Richardson rotor; center translational pressure; NVT thermostat on all 6N kinetic degrees of freedom.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
