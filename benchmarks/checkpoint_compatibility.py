"""Write checkpoints with an older checkout, then check exact continuation.

Invoke this script by path with PYTHONPATH selecting the desired checkout.
"""

import argparse
from pathlib import Path

import numpy as np

from matterweave import CustomIntegrator
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart, save_checkpoint
from matterweave.protocol import _models, run_protocol
from matterweave.runfile import _parse


def integrator():
    def initial(ctx, state):
        v = ctx.velocities+.5*ctx.dt*ctx.forces/ctx.masses
        return ctx.positions+ctx.dt*v, v, state

    def final(ctx, state):
        state['steps'] += 1
        return ctx.velocities+.5*ctx.dt*ctx.forces/ctx.masses, state

    return CustomIntegrator('compat-verlet-v1', initial, final, dict(steps=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('write', 'check'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base = dict(version=1, positions=[[0,1,0], [0,0,0], [1,0,0], [1,1,1]],
                velocities=[[.1,0,0]]*4, box=[8.,8.,8.], potentials={'lennard_jones': {}})
    cases = {
        'v1': {},
        'v2': {'potentials': {'lennard_jones': {}, 'angles': dict(angles=[[0,1,2]], stiffness=3, theta0=1.5)}},
        'v3': {'potentials': {'lennard_jones': {}, 'dihedrals': dict(dihedrals=[[0,1,2,3]], terms=[[1,2,.3]])}},
        'v4': {'potentials': {}},
        'v5': {'thermostat': dict(style='langevin', temperature=.4, damp=.2, seed=31)},
        'v6': {'types': [1,2,1,2]},
        'v7': {'special_bonds': dict(lj=[0.,0.,.5], bonds=[[0,1], [1,2], [2,3]])},
        'v8': {'npt': dict(temperature=1., pressure=.1, tdamp=.2, pdamp=1.)},
        'v9': {},
        'v10': {'nvt': dict(temperature=1., tdamp=.2)},
        'v11': {'stages': [dict(name='heat', steps=4, nvt=dict(temperature=1., tdamp=.2)),
                          dict(name='production', steps=4)]},
    }
    for name, change in cases.items():
        options = dict(integrator=integrator()) if name == 'v9' else {}
        path, target = args.out/(name+'.npz'), args.out/(name+'-expected.npz')
        if args.mode == 'write':
            run = _parse(dict(base, **change))
            if run.protocol:
                frames = list(run_protocol(run, steps=5))
            else:
                frames = list(periodic_md(run.state.positions, run.state.velocities, run.state.cell.lengths,
                    types=run.state.types, thermostat=run.thermostat, npt=run.npt, nvt=run.nvt,
                    steps=5, **_models(run), **options))
            save_checkpoint(path, frames[3])
            final = frames[-1]
            np.savez(target, positions=final.positions, velocities=final.velocities, forces=final.forces,
                     integrator_state=final.integrator_state or '')
        else:
            actual = list(restart(path, steps=2, **options))[-1]
            with np.load(target, allow_pickle=False) as expected:
                for field in ('positions', 'velocities', 'forces'):
                    np.testing.assert_array_equal(getattr(actual, field), expected[field])
                assert (actual.integrator_state or '') == expected['integrator_state'].item()
    print(f'{args.mode}: exact continuation checks for {len(cases)} checkpoint cases')


if __name__ == '__main__':
    main()
