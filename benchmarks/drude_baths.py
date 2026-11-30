"""Source hot/cold Drude drag, kinetic transforms and thermal statistics."""

import argparse
from collections import deque
from dataclasses import replace
import json
from math import exp
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,DrudeLangevin,HarmonicBonds,State,drude_kinetics,evaluate
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference,write_data
from benchmarks.neural_network import continuation
from tests.test_drude_thermostat import system


def drag(args,group,zero,spring):
    s = replace(system(),ids=(0,1,2),types=(1,2,3))
    selected = dict(all=None,core=(0,),drude=(1,),nonpolar=(2,))[group]
    bath = DrudeLangevin(0.,.3,7001,pairs=((0,1),),drude_temperature=0.,drude_damp=.02,
        drude_seed=7002,particles=selected,zero=zero)
    bonds = HarmonicBonds(((0,1),),4. if spring else 0.,0.)
    commands = ['comm_modify vel yes','fix roles all drude C D N','bond_style harmonic',
        f'bond_coeff 1 {bonds.stiffness/2} 0.','pair_style zero .1','pair_coeff * *']
    if selected is not None:
        commands.append('group selected id '+' '.join(str(i+1) for i in selected))
    fixes = ['fix bath '+('all' if selected is None else 'selected')+
        ' langevin/drude 0. .3 7001 0. .02 7002 zero '+('yes' if zero else 'no')]
    dt,steps = .0001,20
    with TemporaryDirectory() as tmp:
        rows,atoms,cells = reference(Path(tmp),args.lmp,s,{'bonds':((0,1,1),)},commands,dt,steps,fixes=fixes,
            special='special_bonds lj/coul 0 0 0',record_cells=True,read_data_options=('extra/special/per/atom','4'))
    # Source setup computes no initial drag. Native ordinary runs do, so
    # align this source startup explicitly through the saved-force interface.
    initial = evaluate(s,[bonds]).forces
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,bonds=bonds,
        thermostat=bath,dt=dt,steps=steps,pressure=True,_restart_forces=initial))
    errors = np.zeros(6)
    for f,row,a in zip(frames,rows,atoms):
        errors = np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]))])
    if max(errors) > 3e-12:
        raise AssertionError(('Drude drag',group,zero,spring,errors))
    name = group+('-zero' if zero else '')+('-spring' if spring else '-free')
    continuation(args.out/(name+'.npz'),frames)
    record = dict(case=name,frames=len(frames),source_setup_alignment='initial conservative force',exact_restart=True,
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_kinetic','max_pressure'),map(float,errors))))
    print(json.dumps(record),flush=True)
    return record


def cooling():
    s = replace(system(),ids=(0,1,2))
    bath = DrudeLangevin(0.,.3,1,pairs=((0,1),),drude_temperature=0.,drude_damp=.02)
    initial = bath.kinetics(s)
    duration = .04
    exact = (initial.com_kinetic*exp(-2*duration/bath.damp),
             initial.internal_kinetic*exp(-2*duration/bath.drude_damp))
    errors = []
    for dt in (.0002,.0001,.00005):
        for f in periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,thermostat=bath,dt=dt,steps=round(duration/dt)):
            pass
        k = bath.kinetics(f)
        errors.append([abs(k.com_kinetic-exact[0]),abs(k.internal_kinetic-exact[1])])
    # The force formulation's explicit velocity drag is first order in time.
    if any(errors[i][a]/errors[i+1][a] < 1.85 for i in range(2) for a in range(2)):
        raise AssertionError(('free COM/internal analytic cooling',errors))
    return dict(duration=duration,timesteps=[.0002,.0001,.00005],exact_kinetic=list(exact),kinetic_errors=errors)


def thermal(args):
    n,nonpolar = 512,256
    positions,types,masses = [],[],[]
    for i in range(n):
        x = (2.+(i%16)*3.,2.+((i//16)%8)*3.,2.+(i//128)*3.)
        positions += [x,(x[0]+.03,x[1],x[2])]
        types += [1,2];masses += [2.,.1]
    for i in range(nonpolar):
        positions.append((2.+(i%16)*3.,30.+((i//16)%8)*3.,2.+(i//128)*3.))
        types.append(3);masses.append(3.)
    pairs = tuple((2*i,2*i+1) for i in range(n))
    s = State(range(len(positions)),masses,positions,((0.,)*3,)*len(positions),Cell((60.,)*3),types=types)
    bath = DrudeLangevin(.3,.05,7101,pairs=pairs,drude_temperature=.01,drude_damp=.01,drude_seed=7102)
    dt,steps = .0005,1000
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_data(root/'system.data',s,{'bonds':tuple((*row,1) for row in pairs)})
        commands = ['units lj','atom_style full','boundary p p p',
            'read_data system.data extra/special/per/atom 4','comm_modify vel yes','fix roles all drude C D N',
            'special_bonds lj/coul 0 0 0','bond_style harmonic','bond_coeff 1 0. 0.',
            'pair_style zero .1','pair_coeff * *','neighbor .3 bin','neigh_modify every 1 delay 0 check yes',
            'fix integrate all nve','fix bath all langevin/drude .3 .05 7101 .01 .01 7102',
            'compute kin all temp/drude',f'timestep {dt}','thermo 100',
            'thermo_style custom step c_kin[1] c_kin[2] c_kin[3] c_kin[4] c_kin[5] c_kin[6]',f'run {steps}',
            'write_dump all custom final.dump id xu yu zu vx vy vz modify sort id format float %.17g',
            'print "DRUDE_KINETICS $(c_kin[1]:%.17g) $(c_kin[2]:%.17g) $(c_kin[3]:%.17g) '
            '$(c_kin[4]:%.17g) $(c_kin[5]:%.17g) $(c_kin[6]:%.17g)"']
        (root/'in.run').write_text('\n'.join(commands)+'\n')
        result = subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=60)
        if result.returncode:
            raise RuntimeError(result.stdout[-5000:]+result.stderr)
        row = [line for line in result.stdout.splitlines() if line.startswith('DRUDE_KINETICS ')][-1]
        source_kin = np.asarray(list(map(float,row.split()[1:])))
        a = np.loadtxt(root/'final.dump',skiprows=9)
    source = replace(s,positions=a[:,1:4],velocities=a[:,4:7])
    k = bath.kinetics(source)
    kinetic_error = float(np.max(abs(np.asarray(k)-source_kin)))
    if kinetic_error > 3e-12:
        raise AssertionError(('source kinetic transform',kinetic_error,k,source_kin))
    tail = deque(maxlen=9)
    for f in periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,thermostat=bath,
        dt=dt,steps=steps,pressure=True):
        tail.append(f)
    continuation(args.out/'thermal-final.npz',list(tail))
    records = []
    for label,state in (('native',tail[-1]),('source',source)):
        velocity = np.asarray(state.velocities)
        vc = (2*velocity[:2*n:2]+.1*velocity[1:2*n:2])/2.1
        vc = np.concatenate((vc*np.sqrt(2.1/.3),velocity[2*n:]*np.sqrt(3./.3)))
        vi = (velocity[1:2*n:2]-velocity[:2*n:2])*np.sqrt((2*.1/2.1)/.01)
        moments = []
        for values in (vc,vi):
            var = float(np.mean(values**2))
            kurtosis = float(np.mean(values**4)/var**2)
            if abs(var-1) > 5*np.sqrt(2/values.size) or abs(kurtosis-3) > 5*np.sqrt(24/values.size):
                raise AssertionError(('Drude equilibrium statistics',label,var,kurtosis,values.size))
            moments.append(dict(components=int(values.size),normalized_temperature=var,kurtosis=kurtosis))
        records.append(dict(engine=label,kinetics=list(bath.kinetics(state)),com=moments[0],internal=moments[1]))
    return dict(pairs=n,nonpolar=nonpolar,steps=steps,dt=dt,com_target=.3,internal_target=.01,
        source_kinetic_transform_error=kinetic_error,measurements=records,exact_restart=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records = [drag(args,group,zero,spring) for spring in (False,True)
        for group,zero in (('all',False),('core',False),('drude',False),('nonpolar',False),('all',True),('core',True))]
    result = dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial DRUDE',
        deterministic=records,analytic_cooling=cooling(),thermal=thermal(args),
        conventions='Source Gaussian force baths act on COM and reduced internal velocity. '
        'Native random streams are independent and keyed by absolute timestep, so thermal source comparison is statistical. '
        'Source setup skips initial drag; deterministic source controls explicitly align that initial conservative force. '
        'Native normal runs apply their bath at the initial frame. Source zero=yes removes total COM bath force, including drag. '
        'Kinetic partitions use explicit 3N COM/3N internal counts, with no hidden translational subtraction.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
