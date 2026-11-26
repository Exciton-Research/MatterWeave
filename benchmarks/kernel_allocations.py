"""Compare pair kernels against a trusted baseline source checkout."""

import argparse
import ast
import json
from pathlib import Path
import platform
from statistics import median

import numpy as np

from matterweave import IsotropicNPT, LennardJones, LennardJonesMixture
import matterweave.array_md as md
from .profile_md import consume


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True, help='trusted baseline array_md.py')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source = args.baseline.read_text()
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_pair_forces')
    namespace = dict(md.__dict__)
    exec(ast.get_source_segment(source, node), namespace)
    reference = namespace['_pair_forces']
    current = md._pair_forces
    try:
        checked = 0
        x = np.indices((6,)*3).reshape(3, -1).T*1.3
        v = np.random.default_rng(42).normal(0, .4, x.shape)
        for model in (LennardJones(skin=.3), LennardJonesMixture([(1, 1, 1., 1., 2.5)], skin=.3)):
            for workers in (1, 2, 4):
                for npt in (None, IsotropicNPT(1., .2, .2, 1.)):
                    options = dict(model=model, workers=workers, npt=npt, steps=80, pressure=True)
                    md._pair_forces = reference
                    old = list(md.periodic_md(x, v, (7.8,)*3, **options))
                    md._pair_forces = current
                    new = list(md.periodic_md(x, v, (7.8,)*3, **options))
                    for a, b in zip(old, new):
                        for field in ('positions', 'velocities', 'forces'):
                            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
                        assert a.potential_energy == b.potential_energy
                        assert a.kinetic_energy == b.kinetic_energy
                        assert a.pressure_tensor == b.pressure_tensor
                        checked += 1
        timings = {'baseline': [], 'current': []}
        for trial in range(7):
            variants = [('baseline', reference), ('current', current)]
            for name, fn in variants[::(-1 if trial % 2 else 1)]:
                md._pair_forces = fn
                timings[name].append(consume(16, 160, 1)[0])
        report = dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                      particles=4096, steps=160, workers=1, repeats=7, bit_identical_frames=checked,
                      seconds=timings, median_seconds={k: median(v) for k, v in timings.items()},
                      speedup=median(timings['baseline'])/median(timings['current']),
                      baseline=str(args.baseline), notes='Alternating timing order; initialization excluded. Only pair-kernel allocation differs.')
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out/'allocation-comparison.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2))
    finally:
        md._pair_forces = current


if __name__ == '__main__':
    main()
