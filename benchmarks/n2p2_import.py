"""Direct HDNNP comparisons for imported trained and synthetic n2p2 models."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import AxisNPT,Cell,NeuralNetworkPotential,NoseHoover,State,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.n2p2 import _ATOMIC_NUMBER
from benchmarks.native_physics import reference
from tests.test_n2p2 import fixture,state as synthetic_state,MAPPING


def source_types(state,mapping):
    # n2p2 v2.2.0's interface rejects multiple type aliases for one element.
    # Canonical types retain the same physical species, masses and coordinates.
    symbols = sorted({s for _,s in mapping if s is not None},key=_ATOMIC_NUMBER.__getitem__)
    numbers = {s:i for i,s in enumerate(symbols,1)}
    types = {}
    for label,symbol in mapping:
        if symbol is None:
            symbols.append('NULL')
            types[label] = len(symbols)
        else:
            types[label] = numbers[symbol]
    return replace(state,types=tuple(types[t] for t in state.types)),symbols


def compare(args,name,folder,s,mapping,*,length=1.,energy=1.,bath='static',synthetic=False):
    p = NeuralNetworkPotential.from_n2p2(folder,type_elements=mapping,cflength=length,cfenergy=energy)
    source,symbols = source_types(s,mapping)
    # Dataset normalization can round-trip the source maximum cutoff upward.
    # Only the neighbor search radius receives this guard; descriptor support
    # and every energy/force function retain the original trained radii.
    settings = f'{p.cutoff*(1+1e-12):.17g} dir "{folder}" showew no maxew 1000000 cflength {length:.17g} cfenergy {energy:.17g}'
    if 'NULL' in symbols:
        commands = [f'pair_style hybrid/overlay hdnnp {settings} zero {p.cutoff:.17g}',
                    'pair_coeff * * hdnnp '+' '.join(symbols),'pair_coeff * * zero']
    else:
        commands = [f'pair_style hdnnp {settings}','pair_coeff * * '+' '.join(symbols)]
    kwargs,fixes = {},[]
    steps = 0 if bath == 'static' else 4
    if bath == 'nvt':
        kwargs['nvt'] = NoseHoover(.01,.3,tchain=3)
        fixes = ['unfix integrate','fix bath all nvt temp .01 .01 .3 tchain 3','fix_modify bath temp full']
    elif bath == 'npt':
        kwargs['npt'] = AxisNPT(.01,.000001,.3,1.,axes=('x','y'),couple='xy',mtk=False,tchain=3,pchain=3)
        fixes = ['unfix integrate','fix bath all npt temp .01 .01 .3 x .000001 .000001 1 y .000001 .000001 1 '
                 'couple xy mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    with TemporaryDirectory() as tmp:
        rows,atoms,cells = reference(Path(tmp),args.lmp,source,{},commands,.0001,steps,fixes=fixes,
                                     record_cells=True,independent_thermo=True)
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=[p],dt=.0001,steps=steps,pressure=True,**kwargs))
    errors = np.zeros(6)
    for f,row,a,cell in zip(frames,rows,atoms,cells):
        current = f.settings.cell or Cell(f.settings.box)
        errors = np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if max(errors) > 2e-9:
        raise AssertionError((name,bath,errors))
    checkpoint = args.out/(name+'-'+bath+'.npz')
    middle = steps//2
    save_checkpoint(checkpoint,frames[middle])
    actual = list(restart(checkpoint,steps=steps-middle,pressure=True))
    if len(actual) != len(frames)-middle:
        raise AssertionError('continuation count')
    for a,b in zip(actual,frames[middle:]):
        for field in ('positions','velocities','forces'):
            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor != b.pressure_tensor or a.settings.cell != b.settings.cell:
            raise AssertionError('restart cell/pressure')
    record = dict(case=name+'-'+bath,synthetic=synthetic,particles=len(s.ids),frames=len(frames),exact_restart=True,
        continuation_steps=steps-middle,checkpoint_only=steps == 0,
        features=len(p.symmetry_functions),cutoff_function=p.cutoff_function,cflength=length,cfenergy=energy,
        native_type_mapping=mapping,canonical_source_types=source.types,
        **dict(zip(('max_position','max_force','max_energy','max_kinetic','max_pressure','max_cell'),map(float,errors))))
    print(json.dumps(record),flush=True)
    return record


def water(length=1.,aliases=False):
    center = np.array((20.,20.,20.))
    positions = [center,center+np.array((1.8,0.,0.))/length,center+np.array((-.45,1.75,0.))/length]
    types,masses = [2,1,3 if aliases else 1],[16.,1.,1.]
    velocities = [(.001,.002,.003),(-.002,.001,.001),(.002,-.001,0.)]
    if aliases:
        positions.append(center)
        types.append(4)
        masses.append(40.)
        velocities.append((0.,)*3)
    return State(range(len(types)),masses,positions,velocities,Cell((40.,)*3),types=types)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--n2p2',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records,provenance = [],{}
    data = args.n2p2/'examples/potentials'
    for name in ('H2O_RPBE','H2O_RPBE-D3','H2O_BLYP','H2O_BLYP-D3','Cu2S_PBE'):
        folder = (data/name).resolve()
        provenance[name] = {f.name:dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),bytes=f.stat().st_size)
                            for f in folder.iterdir() if f.name in ('input.nn','scaling.data') or f.name.startswith('weights.')}
        mapping = ((1,'S'),(2,'Cu')) if name == 'Cu2S_PBE' else ((1,'H'),(2,'O'))
        s = (State(range(4),(32.,63.5,63.5,32.),
            ((15.,15.,15.),(17.2,15.2,15.1),(14.2,17.1,15.2),(16.4,17.8,17.1)),
            ((.001,.002,.003),(-.002,.001,.001),(.002,-.001,0.),(0.,.001,-.001)),Cell((40.,)*3),types=(1,2,2,1))
            if name == 'Cu2S_PBE' else water())
        for bath in ('static','nve','nvt','npt'):
            records.append(compare(args,'published-'+name,folder,s,mapping,bath=bath))
    folder = (data/'H2O_RPBE-D3').resolve()
    for bath in ('static','nve','nvt','npt'):
        records.append(compare(args,'published-alias-null-units',folder,water(.8,True),MAPPING,
                               length=.8,energy=2.3,bath=bath))
    # Own small models isolate every supported cutoff and activation plus
    # scaling variants, per-element nodes, aliases, NULL and neuron normalization.
    synthetic = args.out/'synthetic-models'
    variants = [(f'cutoff-{i}',dict(cutoff=i)) for i in range(9)]
    variants += [('activation-'+a,dict(activation=a)) for a in ('l','t','s','p','r','g','c','S','e','h')]
    variants += [('scaling-'+a,dict(scaling=a,normalize_nodes=True)) for a in ('none','center','range','range_center','sigma')]
    variants += [('inner-plateau',dict(cutoff=6,alpha=.6))]
    for name,options in variants:
        directory = (synthetic/name).resolve()
        fixture(directory,**options)
        records.append(compare(args,'synthetic-'+name,directory,synthetic_state(),MAPPING,length=.8,energy=1.6,synthetic=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,published_model_files=provenance,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, ML-HDNNP, serial n2p2 v2.2.0',
        n2p2_archive_sha256='4acaa255632a7b9811d7530fd52ac7dd0bb3a8e3a3cf8512beadd29b62c1bfef',
        conventions='Direct source HDNNP comparison using identical input.nn/scaling.data/weights files. '
          'Published water and Cu2S controls validate numerical agreement, not transferability or predictive accuracy '
          'of isolated test configurations. n2p2 v2.2.0 rejects multiple type aliases per element, so source atom '
          'types are canonically merged while retaining physical species, masses and coordinates. '
          'NULL source types use a zero overlay to complete source pair coefficients. '
          'MTK is disabled for selected-axis pressure controls; full 3N temperatures and fixed origin.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
