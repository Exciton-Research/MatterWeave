"""Native sphere NPT: four cell modes, frictional memory and reference controls."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,GranularContact,LennardJones,State
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.npt import AnisotropicNPT,IsotropicNPT,StressNPT,TriclinicNPT
from benchmarks.sphere_contacts import reference


def native(state,term,settings,dt,steps):
    interactions = dict(model=term) if isinstance(term,LennardJones) else dict(potentials=[term])
    return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        radii=state.radii,angular_velocities=state.angular_velocities,npt=settings,dt=dt,steps=steps,
        pressure=True,**interactions))


def continuation(path,frames):
    split = len(frames)//2
    save_checkpoint(path,frames[split])
    actual = list(restart(path,steps=len(frames)-split-1,pressure=True))
    assert len(actual) == len(frames[split:])
    for a,b in zip(actual,frames[split:]):
        for key in ('positions','velocities','forces','angular_velocities','torques'):
            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        for key in ('npt_rates','chain_state','extended_energy','integration_virial_lower','pressure_tensor','contact_history'):
            assert getattr(a,key) == getattr(b,key),key
        assert a.settings.cell == b.settings.cell


def compare(args,name,state,term,settings,dt,steps,*,error_limit=2e-5):
    tf,pf = settings.targets(settings.ramp_steps or 0)
    mode = 'tri' if isinstance(settings,TriclinicNPT) else 'aniso' if isinstance(settings,AnisotropicNPT) else 'iso'
    pressure = f'{mode} {settings.pressure} {pf} {settings.pdamp}'
    if isinstance(settings,StressNPT):
        pressure = ' '.join(f'{name} {(settings.pressure if a < 3 else 0)+dev:.17g} '
            f'{(pf if a < 3 else 0)+dev:.17g} {settings.pdamp}' for a,(name,dev) in
            enumerate(zip(('x','y','z','xy','xz','yz'),settings.deviatoric)))
    fixes = ['unfix integrate',f'fix integrate all npt/sphere temp {settings.temperature} {tf} {settings.tdamp} '
        f'{pressure} tchain {settings.tchain} pchain {settings.pchain} tloop {settings.tloop} ploop {settings.ploop} '
        'mtk '+('yes' if settings.mtk else 'no')+' fixedpoint 0 0 0 flip no'+
        (f' nreset {settings.reference_reset_steps}' if isinstance(settings,StressNPT) else ''),
        'compute_modify integrate_temp extra/dof 0','compute center_temperature all temp',
        'compute_modify center_temperature extra/dof 0','compute center_pressure all pressure center_temperature',
        'fix_modify integrate press center_pressure']
    with TemporaryDirectory() as tmp:
        thermo,atoms,cells = reference(Path(tmp),args.lmp,state,term,dt,steps,extra_fixes=fixes,return_cells=True)
    frames = native(state,term,settings,dt,steps)
    errors = np.zeros(8)
    for frame,row,snapshot,cell in zip(frames,thermo,atoms,cells):
        errors = np.maximum(errors,[np.max(abs(frame.positions-snapshot[:,1:4])),
            np.max(abs(frame.velocities-snapshot[:,4:7])),np.max(abs(frame.forces-snapshot[:,7:10])),
            np.max(abs(frame.angular_velocities-snapshot[:,10:13])),np.max(abs(frame.torques-snapshot[:,13:16])),
            abs(frame.kinetic_energy-row[1]-row[2]),np.max(abs(np.array(frame.pressure_tensor)-row[4:10])),
            np.max(abs(np.array(frame.settings.cell.vectors)-cell.vectors))])
    if max(errors) > error_limit:
        raise AssertionError(f'{name}: {errors}')
    continuation(args.out/f'{name}.npz',frames)
    row = dict(case=name,particles=len(state.ids),frames=len(frames),dt=dt,mtk=settings.mtk,exact_restart=True,
        absolute_error_limit=error_limit,
        max_contact_records=max(len(f.contact_history) for f in frames),
        **dict(zip(('max_position','max_velocity','max_force','max_angular_velocity','max_torque',
                    'max_kinetic_energy','max_pressure','max_cell'),map(float,errors))))
    print(json.dumps(row),flush=True)
    return row


def energy_checks(args,initial,pair):
    rows = []
    for mode in (IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT):
        state = replace(initial,cell=Cell(initial.cell.lengths,(.3,-.2,.1))) if issubclass(mode,TriclinicNPT) else initial
        for chain in (1,3):
            extra = dict(deviatoric=(.0001,-.0001,0.,.00005,-.00003,.00004)) if mode is StressNPT else {}
            settings = mode(.06,.0005,.2,1.,tchain=chain,pchain=chain,**extra)
            errors = []
            for dt in (.004,.002):
                frames = native(state,pair,settings,dt,round(.2/dt))
                errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames)/len(state.ids))
            if errors[1] > .3*errors[0]:
                raise AssertionError(f'{mode.__name__} energy convergence: {errors}')
            continuation(args.out/f'energy-{mode.__name__}-{chain}.npz',frames)
            rows.append(dict(mode=mode.__name__,chain=chain,mtk=True,
                energy_errors_per_particle=errors,refined_ratio=errors[1]/errors[0],exact_restart=True))
    return rows


def ideal_spin_check(state):
    from matterweave import evaluate
    from matterweave.finite_npt import _FiniteParticleNPT
    settings = IsotropicNPT(.06,.0005,.2,1.)
    ensemble = _FiniteParticleNPT(settings,state,1e-6)
    kinetic = 2*state.translational_kinetic_energy
    expected = 1e-6/2*((kinetic+kinetic/len(state.ids))/3-settings.pressure*state.cell.volume)/ensemble.mechanics.piston_mass
    actual = ensemble._kick(0.,np.array(state.velocities),np.array(state.masses)[:,None],
                            evaluate(state,[],virial=True),state.cell.lengths)
    error = abs(actual-expected)
    if error > 1e-20: raise AssertionError(f'ideal spinning-gas pressure: {error}')
    return float(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(98221)
    sites = np.array([(i,j,k) for i in range(3) for j in range(3) for k in range(3)])
    fluid = State(range(27),rng.uniform(1.,2.,27),1.+3.*sites,rng.normal(0.,.2,(27,3)),Cell([12.]*3),
        radii=rng.uniform(.4,.6,27),angular_velocities=rng.normal(0.,.3,(27,3)))
    pair = LennardJones(.2,1.,4.5)
    rows = []
    for mode,name in ((IsotropicNPT,'iso'),(AnisotropicNPT,'aniso'),(TriclinicNPT,'tri'),(StressNPT,'stress')):
        state = replace(fluid,cell=Cell(fluid.cell.lengths,(.3,-.2,.1))) if issubclass(mode,TriclinicNPT) else fluid
        extra = dict(deviatoric=(.0001,-.0001,0.,.00005,-.00003,.00004)) if mode is StressNPT else {}
        for dt in (.002,.001):
            rows.append(compare(args,f'{name}-spin-{dt}',state,pair,
                mode(.06,.0005,.2,1.,mtk=False,tchain=3,pchain=3,tloop=2,ploop=2,**extra),dt,round(.1/dt)))
    ramp = IsotropicNPT(.04,.0004,.2,1.,mtk=False,tchain=3,pchain=3,
        final_temperature=.08,final_pressure=.0006,ramp_steps=50)
    rows.append(compare(args,'iso-spin-ramp',fluid,pair,ramp,.002,50))
    zero_spin = replace(fluid,angular_velocities=np.zeros((27,3)))
    rows.append(compare(args,'iso-zero-spin-mtk',zero_spin,pair,IsotropicNPT(.06,.0005,.2,1.,tchain=3,pchain=3),.002,50))
    impact = State([0,1],[1.,2.],[[1.,1.,1.],[1.9,1.,1.]],[[.2,.1,0.],[-.1,0.,0.]],
        Cell([8.]*3),radii=[.5,.5],angular_velocities=[(0.,0.,1.),(0.,0.,-.2)])
    for method in ('hooke','hertz'):
        contacts = GranularContact(100.,normal_damping=1.,tangential_damping=2.,friction=.5,method=method,history=True)
        for mode,name in ((IsotropicNPT,'iso'),(AnisotropicNPT,'aniso')):
            settings = mode(.1,.001,.2,1.,mtk=False,tchain=3,pchain=3)
            # Stiff contacts amplify the finite-step pressure difference.
            # Gate both absolute error and convergence at fixed duration.
            coarse = compare(args,f'{method}-history-{name}-coarse',impact,contacts,settings,
                             .0005,80,error_limit=2e-4)
            refined = compare(args,f'{method}-history-{name}-refined',impact,contacts,settings,
                              .0000625,640)
            if (refined['max_force'] > .15*coarse['max_force'] or
                    refined['max_cell'] > .15*coarse['max_cell']):
                raise AssertionError('stiff contact pressure differences must converge with timestep')
            rows.extend((coarse,refined))
    for a,b in ((0,1),(2,3),(4,5),(6,7)):
        if rows[b]['max_cell'] > .6*rows[a]['max_cell']+1e-13:
            raise AssertionError('reference cell differences must converge with timestep')
    data = dict(python=platform.python_version(),numpy=np.__version__,comparisons=rows,
        energy_convergence=energy_checks(args,fluid,pair),ideal_spin_piston_error=ideal_spin_check(fluid),
        conventions='3D rigid spheres with fixed radii and full 6N thermostat; center translational pressure and MTK correction; all four cell modes; full lower contact virial for shear work. Spinning reference controls use explicit translational pressure and mtk no; a zero-spin control retains MTK. Frictional/history energy is diagnostic, without a conserved extended-energy claim.')
    (args.out/'results.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__ == '__main__':
    main()
