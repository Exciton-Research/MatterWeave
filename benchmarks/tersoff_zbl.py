"""Source Tersoff/ZBL comparisons with explicit metal-unit conversions."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import AxisNPT,Cell,NoseHoover,State,TersoffZBL,TersoffZBLMixture
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.neural_network import continuation


MVV2E,BOLTZ,PRESSURE = 1.0364269e-4,8.617343e-5,1.6021765e6


def compare(args,name,s,p,mapping,bath,*,source_style='tersoff/zbl'):
    source = replace(s,masses=tuple(m/MVV2E for m in s.masses))
    symbols = ' '.join('NULL' if e is None else e for e in mapping)
    if None in mapping:
        commands = ['pair_style hybrid/overlay '+source_style+f' zero {p.cutoff:.17g}',
            f'pair_coeff * * {source_style.split()[0]} "{args.potential}" '+symbols,'pair_coeff * * zero']
    else:
        commands = ['pair_style '+source_style,f'pair_coeff * * "{args.potential}" '+symbols]
    kwargs,fixes = {},[]
    temperature,pressure = .01,.00001
    t,press = temperature/BOLTZ,pressure*PRESSURE
    if bath == 'nvt':
        kwargs['nvt'] = NoseHoover(temperature,.03,tchain=3)
        fixes = ['unfix integrate',f'fix bath all nvt temp {t:.17g} {t:.17g} .03 tchain 3',
                 'fix_modify bath temp full']
    elif bath == 'npt':
        kwargs['npt'] = AxisNPT(temperature,pressure,.03,.1,axes=('x','y'),couple='xy',mtk=False,tchain=3,pchain=3)
        fixes = ['unfix integrate',f'fix bath all npt temp {t:.17g} {t:.17g} .03 '
                 f'x {press:.17g} {press:.17g} .1 y {press:.17g} {press:.17g} .1 '
                 'couple xy mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    dt,steps = .000001,0 if bath == 'static' else 6
    with TemporaryDirectory() as tmp:
        rows,atoms,cells = reference(Path(tmp),args.lmp,source,{},commands,dt,steps,fixes=fixes,
            units='metal',record_cells=True,independent_thermo=True)
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=[p],dt=dt,steps=steps,pressure=True,**kwargs))
    errors = np.zeros(6)
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        current = f.settings.cell or Cell(f.settings.box)
        errors = np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11]/PRESSURE)),
            np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors) > 2e-8:
        raise AssertionError((name,bath,errors))
    continuation(args.out/(name+'-'+bath+'.npz'),frames)
    record = dict(case=name+'-'+bath,particles=len(s.ids),frames=len(frames),exact_restart=True,
        continuation_steps=steps-steps//2,checkpoint_only=steps == 0,
        **dict(zip(('max_position','max_force','max_energy','max_kinetic','max_pressure','max_cell'),map(float,errors))))
    print(json.dumps(record),flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--potential',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.potential = args.potential.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    records = []
    models = [('Si-Si',TersoffZBL.from_file(args.potential,element='Si'),(1,1),('Si',),28.0855),
              ('C-C',TersoffZBL.from_file(args.potential,element='C'),(1,1),('C',),12.011),
              ('Si-C',TersoffZBLMixture.from_file(args.potential,type_elements=((1,'Si'),(2,'C'))),
               (1,2),('Si','C'),None)]
    for label,p,types,mapping,mass in models:
        masses = (mass,mass) if mass else (28.0855,12.011)
        for r in (.45,.95,1.6,2.3):
            s = State((0,1),tuple(m*MVV2E for m in masses),((3.,3.,3.),(3.+r,3.,3.)),
                ((.01,.02,.03),(-.02,.01,.01)),Cell((8.,)*3),types=types)
            for bath in (('static','nve','nvt','npt') if r == .95 else ('static',)):
                records.append(compare(args,label+'-'+str(r),s,p,mapping,bath))
    p = TersoffZBLMixture.from_file(args.potential,type_elements=((1,'Si'),(2,'C'),(3,'Si')))
    types = (1,2,3,2)
    s = State(range(4),tuple((12.011 if t == 2 else 28.0855)*MVV2E for t in types),
        ((2.,2.,2.),(3.3,2.2,2.1),(2.4,3.4,2.3),(3.5,3.5,2.7)),
        ((.01,.02,.03),(-.02,.01,.01),(.02,-.01,0.),(-.01,.03,.01)),Cell((8.,)*3),types=types)
    for bath in ('static','nve','nvt','npt'):
        records.append(compare(args,'Si-C-cluster',s,p,('Si','C','Si'),bath))
    refinement = []
    for mode,extra in (('nve',{}),('npt',dict(npt=AxisNPT(.01,.00001,.03,.1,axes=('x','y'),mtk=False)))):
        drifts = []
        for dt in (.000002,.000001,.0000005):
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[p],dt=dt,steps=round(.00008/dt),pressure=True,**extra))
            energies = [f.extended_energy if extra else f.potential_energy+f.kinetic_energy for f in frames]
            drifts.append(max(abs(e-energies[0]) for e in energies))
        if min(drifts[i]/drifts[i+1] for i in range(2)) < 3.7:
            raise AssertionError(('energy convergence',mode,drifts))
        refinement.append(dict(mode=mode,timesteps=[.000002,.000001,.0000005],duration=.00008,energy_drift=drifts))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,energy_refinement=refinement,
        potential=dict(name=args.potential.name,sha256=hashlib.sha256(args.potential.read_bytes()).hexdigest()),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, MANYBODY, serial',
        conventions='Source metal units are converted explicitly: native mass = source mass * mvv2e, '
          'native temperature = source Kelvin * boltz, native pressure = source bars / nktv2p. '
          'Energy is eV, length Angstrom, time ps; numerical constants follow source update.cpp. '
          'Full 3N temperatures; MTK disabled for selected pressure; origin fixed. '
          'Source and native truncate the small remaining ZBL tail at Tersoff R+D. '
          'Optional source bond-length shift and NULL mappings are outside this feature.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
