"""Native body-fixed dipoles, uniform fields and matched LAMMPS controls."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,Coulomb,DipoleCut,DipoleField,NoseHoover,State,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.npt import IsotropicNPT
from matterweave.rotation import multiply,quaternion


def system():
    rng = np.random.default_rng(71219)
    sites = np.array([(i,j,k) for i in range(3) for j in range(3) for k in range(3)])
    types = 1+sites.sum(axis=1)%2
    state = State(range(27),np.where(types == 1,1.,2.),1.+3.*sites,rng.normal(0.,.1,(27,3)),
        Cell([12.]*3,(.3,-.2,.1)),types=types,charges=np.where(types == 1,.1,-.1),
        semiaxes=[(.5,.5,.5) if t == 1 else (.7,.7,.7) for t in types],
        quaternions=[quaternion(row) for row in rng.normal(size=(27,4))],angular_momenta=rng.normal(0.,.04,(27,3)))
    pair = DipoleCut(4.5,[(1,0.,0.,.3),(2,.2,.1,.1)])
    return state,pair


def write_data(path,state,pair):
    moments = pair.space_dipoles(state)
    edges = pair.special_bonds.bonds if pair.special_bonds is not None else ()
    with path.open('w') as stream:
        print(f'Native dipole benchmark\n\n{len(state.ids)} atoms\n{max(state.types)} atom types\n',file=stream)
        if edges:
            print(f'{len(edges)} bonds\n1 bond types\n',file=stream)
        for axis,length in zip('xyz',state.cell.lengths):
            print(f'0 {length:.17g} {axis}lo {axis}hi',file=stream)
        if any(state.cell.tilts): print(*state.cell.tilts,'xy xz yz',file=stream)
        print('\nAtoms # hybrid\n',file=stream)
        for i,(label,x,shape,q,mu) in enumerate(zip(state.types,state.positions,state.semiaxes,state.charges,moments),1):
            values = [i,label]+[f'{v:.17g}' for v in (*x,2*shape[0],1.,q,*mu)]
            if edges:
                values.append(1)
            print(*values,file=stream)
        print('\nVelocities\n',file=stream)
        for i,(v,omega) in enumerate(zip(state.velocities,state.spin_angular_velocities),1):
            print(i,*(f'{a:.17g}' for a in (*v,*omega)),file=stream)
        if edges:
            indices = {pid:i+1 for i,pid in enumerate(state.ids)}
            print('\nBonds\n',file=stream)
            for i,(a,b) in enumerate(edges,1):
                print(i,1,indices[a],indices[b],file=stream)


def reference(directory,lmp,state,pair,dt,steps,field=None,nvt=None,npt=None,ewald=False,shifted=False,lj=None):
    if field is not None and field.dipoles != pair.dipoles:
        raise ValueError('reference helper needs consistent pair and field moments')
    write_data(directory/'system.data',state,pair)
    molecular = pair.special_bonds is not None and bool(pair.special_bonds.bonds)
    lines = ['units lj','atom_style hybrid sphere dipole'+(' molecular' if molecular else ''),
             'boundary '+' '.join('p' if p else 'f' for p in state.cell.periodic),'read_data system.data']
    if molecular:
        lines += ['mass * 1']
    lines += [f'set atom {i} mass {m:.17g}' for i,m in enumerate(state.masses,1)]
    if molecular:
        special = pair.special_bonds
        lines += ['bond_style harmonic','bond_coeff * 0 1',
                  'special_bonds lj '+' '.join(map(str,special.lj))+' coul '+' '.join(map(str,special.coul))]
    if shifted:
        if ewald or not pair.include_charge_charge:
            raise ValueError('the shifted-force reference helper includes all charge terms without Ewald')
        lines += [f'pair_style lj/sf/dipole/sf {lj.cutoff if lj else pair.cutoff} {pair.cutoff}']
        if lj is not None and hasattr(lj,'coefficients'):
            lines += [f'pair_coeff {a} {b} {e:.17g} {s:.17g} {rc:.17g} {pair.cutoff:.17g}'
                      for a,b,e,s,rc in lj.coefficients]
            lines += [f'pair_modify mix {lj.mix}']
        else:
            lines += [f'pair_coeff * * {lj.epsilon if lj else 0.} {lj.sigma if lj else 1.}']
        if any(rc != pair.cutoff or scale != 1. for _,_,rc,scale in getattr(pair,'coefficients',())):
            for a,b,rc,scale in pair.coefficients:
                if lj is None:
                    epsilon,sigma,lj_cutoff = 0.,1.,pair.cutoff
                elif hasattr(lj,'coefficients'):
                    record = lj._parameters[a,b]
                    epsilon,sigma,lj_cutoff = record.epsilon,np.sqrt(record.sigma_squared),np.sqrt(record.cutoff_squared)
                else:
                    epsilon,sigma,lj_cutoff = lj.epsilon,lj.sigma,lj.cutoff
                lines += [f'pair_coeff {a} {b} {epsilon:.17g} {sigma:.17g} {lj_cutoff:.17g} {rc:.17g} scale {scale:.17g}']
    elif ewald:
        if not pair.include_charge_charge:
            raise ValueError('the reference Ewald helper includes all charge terms')
        lines += [f'pair_style lj/cut/dipole/long {pair.cutoff}','pair_coeff * * 0 1',
                  'kspace_style ewald/disp/dipole 1e-13',f'kspace_modify gewald {pair.alpha}']
        if getattr(pair,'slab_factor',None) is not None:
            lines.append(f'kspace_modify slab {pair.slab_factor}')
    elif pair.include_charge_charge:
        lines += [f'pair_style lj/cut/dipole/cut {pair.cutoff}','pair_coeff * * 0 1']
    else:
        lines += [f'pair_style hybrid/scaled 1.0 lj/cut/dipole/cut {pair.cutoff} -1.0 coul/cut {pair.cutoff}',
                  'pair_coeff * * lj/cut/dipole/cut 0 1','pair_coeff * * coul/cut']
    lines += [f'dielectric {pair.dielectric}','neighbor .3 bin','neigh_modify every 1 delay 0 check yes',
        'compute trans all ke','compute rot all erotate/sphere','compute center_temperature all temp',
        'compute_modify center_temperature extra/dof 0','compute tensor all pressure center_temperature']
    if field is not None:
        group = 'all'
        if field.particles is not None:
            ids = [i+1 for i,pid in enumerate(state.ids) if pid in field.particles]
            lines.append('group selected id '+' '.join(map(str,ids)))
            group = 'selected'
        lines += [f'fix external {group} efield '+' '.join(map(str,field.field)),
                  'fix_modify external energy yes virial '+('yes' if field.virial_mode == 'position' else 'no')]
    if npt is not None:
        tf,pf = npt.targets(npt.ramp_steps or 0)
        lines += [f'fix integrate all npt/sphere temp {npt.temperature} {tf} {npt.tdamp} '
            f'iso {npt.pressure} {pf} {npt.pdamp} tchain {npt.tchain} pchain {npt.pchain} '
            f'tloop {npt.tloop} ploop {npt.ploop} mtk '+('yes' if npt.mtk else 'no')+
            ' fixedpoint 0 0 0 update dipole/dlm','compute_modify integrate_temp extra/dof 0',
            'fix_modify integrate press tensor']
    elif nvt is not None:
        final = nvt.final_temperature if nvt.final_temperature is not None else nvt.temperature
        lines += [f'fix integrate all nvt/sphere temp {nvt.temperature} {final} {nvt.tdamp} '
            f'tchain {nvt.tchain} tloop {nvt.tloop} update dipole/dlm','compute_modify integrate_temp extra/dof 0']
    else:
        lines.append('fix integrate all nve/sphere update dipole/dlm')
    lines += ['thermo_style custom step pe c_trans c_rot press pxx pyy pzz pxy pxz pyz',
        'thermo_modify press tensor norm no format float %.17g','thermo 1',
        'dump frames all custom 1 dump id xu yu zu vx vy vz fx fy fz mux muy muz omegax omegay omegaz tqx tqy tqz',
        'dump_modify frames sort id format float %.17g',f'timestep {dt}',f'run {steps}']
    (directory/'in.run').write_text('\n'.join(lines)+'\n')
    result = subprocess.run([lmp,'-in','in.run','-log','none'],cwd=directory,capture_output=True,text=True,timeout=60)
    if result.returncode: raise RuntimeError(result.stdout[-5000:]+result.stderr)
    thermo = np.array([list(map(float,line.split())) for line in result.stdout.splitlines()
                      if len(line.split()) == 11 and line.split()[0].isdigit()])
    assert len(thermo) == steps+1
    lines = iter((directory/'dump').read_text().splitlines())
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
        assert next(lines).startswith('ITEM: ATOMS')
        frames.append(np.array([list(map(float,next(lines).split())) for _ in state.ids]))
    return thermo,frames,cells


def snapshot(frame,initial):
    return replace(initial,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),
        quaternions=frame.quaternions,angular_momenta=frame.angular_momenta)


def aligned_state(initial,pair,atoms,cell):
    moments = pair.space_dipoles(initial)
    orientations = []
    for before,after,q in zip(moments,atoms[:,10:13],initial.quaternions):
        if not np.any(before) and not np.any(after):
            orientations.append(q)
            continue
        turn = (np.linalg.norm(before)*np.linalg.norm(after)+np.dot(before,after),*np.cross(before,after))
        orientations.append(multiply(quaternion(turn),q))
    inertia = np.array(initial.principal_moments_of_inertia)
    return replace(initial,positions=atoms[:,1:4],velocities=atoms[:,4:7],cell=cell,
                   quaternions=orientations,angular_momenta=inertia*atoms[:,13:16])


def compare(args,name,state,pair,dt,steps,field=None,nvt=None,npt=None,charge_solver=None):
    with TemporaryDirectory() as tmp:
        reference_pair = replace(pair,include_charge_charge=True) if charge_solver is not None else pair
        thermo,atoms,cells = reference(Path(tmp),args.lmp,state,reference_pair,dt,steps,field=field,nvt=nvt,npt=npt)
    terms = [pair]+([charge_solver] if charge_solver is not None else [])+([field] if field is not None else [])
    frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,
        semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,
        potentials=terms,dt=dt,steps=steps,pressure=True,nvt=nvt,npt=npt))
    errors = np.zeros(10)
    raw_pressure_error = 0.
    for frame,row,atoms_row,cell in zip(frames,thermo,atoms,cells):
        current = snapshot(frame,state)
        reference_pressure = row[5:11].copy()
        raw_pressure_error = max(raw_pressure_error,float(np.max(abs(np.array(frame.pressure_tensor)-reference_pressure))))
        if field is not None and field.virial_mode == 'position':
            # FixEfield reports F_a*x_b for shear; pair ev_tally_xyz reports
            # x_a*F_b. Compare one consistent tensor without hiding the raw
            # difference. This does not change diagonal/isotropic dynamics.
            selected = np.array([field.particles is None or pid in field.particles for pid in state.ids])
            forces = np.array(state.charges)[:,None]*np.array(field.field)*selected[:,None]
            moment = atoms_row[:,1:4].T@forces
            reference_pressure[3:] += np.array([moment[a,b]-moment[b,a] for a,b in ((0,1),(0,2),(1,2))])/cell.volume
        errors = np.maximum(errors,[np.max(abs(frame.positions-atoms_row[:,1:4])),
            np.max(abs(frame.velocities-atoms_row[:,4:7])),np.max(abs(frame.forces-atoms_row[:,7:10])),
            np.max(abs(np.array(pair.space_dipoles(current))-atoms_row[:,10:13])),
            np.max(abs(np.array(current.spin_angular_velocities)-atoms_row[:,13:16])),
            np.max(abs(frame.torques-atoms_row[:,16:19])),abs(frame.potential_energy-row[1]),
            abs(frame.rotational_kinetic_energy-row[3]),np.max(abs(np.array(frame.pressure_tensor)-reference_pressure)),
            np.max(abs(np.array(current.cell.vectors)-cell.vectors))])
    same = np.zeros(3)
    for index in (0,steps):
        actual = evaluate(aligned_state(state,pair,atoms[index],cells[index]),terms,virial=True)
        same = np.maximum(same,[np.max(abs(np.array(actual.forces)-atoms[index][:,7:10])),
            np.max(abs(np.array(actual.torques)-atoms[index][:,16:19])),abs(actual.energy-thermo[index,1])])
    if max(errors) > 2e-5 or errors[8] > 2e-9 or max(same) > 2e-12:
        raise AssertionError(f'{name}: trajectories={errors}, same-state={same}')
    path = args.out/f'{name}.npz'
    middle = steps//2
    save_checkpoint(path,frames[middle])
    for a,b in zip(restart(path,steps=steps-middle,pressure=True),frames[middle:]):
        for key in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        assert a.extended_energy == b.extended_energy and a.chain_state == b.chain_state
    row = dict(case=name,particles=len(state.ids),frames=len(frames),dt=dt,exact_restart=True,
        **dict(zip(('max_position','max_velocity','max_force','max_dipole','max_angular_velocity','max_torque',
                    'max_potential_energy','max_rotational_energy','max_pressure','max_cell'),map(float,errors))),
        same_state_force=float(same[0]),same_state_torque=float(same[1]),same_state_energy=float(same[2]),
        raw_reference_pressure_difference=raw_pressure_error)
    if npt is None and nvt is None:
        initial = frames[0].potential_energy+frames[0].kinetic_energy
        row['energy_error_per_particle'] = max(abs(f.potential_energy+f.kinetic_energy-initial) for f in frames)/len(state.ids)
    print(json.dumps(row),flush=True)
    return row


def analytic_checks():
    state = State([0,1],[1.,1.],[[0.,0.,0.],[2.,0.,0.]],[[0.,0.,0.]]*2,semiaxes=[(.5,.5,.5)]*2)
    pair = DipoleCut(6.,[(1,0.,0.,1.)])
    side = evaluate(state,[pair])
    end = evaluate(replace(state,positions=[[0.,0.,0.],[0.,0.,2.]]),[pair])
    field = evaluate(state,[DipoleField((.1,0.,0.),pair.dipoles,particles=(0,))])
    errors = dict(side_energy=abs(side.energy-.125),side_force=abs(side.forces[1][0]-.1875),
                  end_energy=abs(end.energy+.25),end_force=abs(end.forces[1][2]+.375),
                  field_torque=abs(field.torques[0][1]-.1))
    if max(errors.values()) > 1e-15:
        raise AssertionError(f'closed-form dipolar checks: {errors}')
    return errors


def static_triaxial(args,state,pair,field):
    state = replace(state,semiaxes=[(.4,.6,.8) if label == 1 else (.6,.7,.9) for label in state.types])
    with TemporaryDirectory() as tmp:
        thermo,atoms,_ = reference(Path(tmp),args.lmp,state,pair,.001,0,field=field)
    result = evaluate(state,[pair,field],virial=True)
    errors = dict(energy=abs(result.energy-thermo[0,1]),
        force=float(np.max(abs(np.array(result.forces)-atoms[0][:,7:10]))),
        torque=float(np.max(abs(np.array(result.torques)-atoms[0][:,16:19]))))
    if max(errors.values()) > 2e-12:
        raise AssertionError(f'triaxial same-state dipolar checks: {errors}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    state,pair = system()
    field = DipoleField((.03,-.02,.01),pair.dipoles,virial_mode='position')
    rows = [compare(args,'charged-dipoles',state,pair,.002,50),
            compare(args,'charged-dipoles-refined',state,pair,.001,100),
            compare(args,'pure-dipoles',replace(state,charges=np.zeros(27)),pair,.002,50),
            compare(args,'dielectric',state,replace(pair,dielectric=2.3),.002,50),
            compare(args,'charge-charge-omitted',state,replace(pair,include_charge_charge=False),.002,50),
            compare(args,'separate-charge-solver',state,replace(pair,include_charge_charge=False),.002,50,
                    charge_solver=Coulomb(pair.cutoff)),
            compare(args,'uniform-field',state,pair,.002,50,field=field),
            compare(args,'selected-field',state,pair,.002,50,field=replace(field,particles=(0,2,4))),
            compare(args,'nvt',state,pair,.002,50,field=field,nvt=NoseHoover(.06,.2,tchain=3,tloop=2))]
    orthogonal = replace(state,cell=Cell(state.cell.lengths))
    rows.append(compare(args,'npt',orthogonal,pair,.002,50,field=field,
        npt=IsotropicNPT(.06,.0005,.2,1.,mtk=False,tchain=3,pchain=3,tloop=2,ploop=2)))
    if rows[1]['max_dipole'] > .3*rows[0]['max_dipole'] or rows[1]['energy_error_per_particle'] > .3*rows[0]['energy_error_per_particle']:
        raise AssertionError('orientation and energy errors must converge at second order')
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=rows,analytic_errors=analytic_checks(),static_triaxial_errors=static_triaxial(args,state,pair,field),
        conventions='Body-fixed per-type moments, quaternions and space angular momentum; bare charge/charge, charge/dipole and dipole/dipole cutoff interactions; analytic forces and torques; full nonsymmetric virial; native principal-axis splitting versus LAMMPS sphere dipole/dlm orientation integration; translational pressure and full 6N thermostat. NPT reference control disables MTK to match center-pressure convention. FixEfield shear components use F_a*x_b; native uses x_a*F_b. Raw pressure differences are retained and comparisons also report a consistently ordered tensor.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
