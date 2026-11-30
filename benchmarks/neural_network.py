"""Neural atomic energies: exact source radial controls and many-body work."""

import argparse
from dataclasses import replace
import json
from math import cos,exp,pi,sqrt,tanh
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import AxisNPT,Cell,NeuralNetworkPotential,NoseHoover,State,TriclinicNPT,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.native import potential_spec
from benchmarks.axis_pressure import system as fluid
from benchmarks.native_physics import reference
from tests.test_neural_network import radial,system,model


def continuation(path,frames):
    middle = (len(frames)-1)//2
    save_checkpoint(path,frames[middle])
    actual = list(restart(path,steps=len(frames)-1-middle,pressure=True))
    if len(actual) != len(frames)-middle:
        raise AssertionError('continuation count')
    for a,b in zip(actual,frames[middle:]):
        for name in ('positions','velocities','forces'):
            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if a.pressure_tensor != b.pressure_tensor or a.settings.cell != b.settings.cell:
            raise AssertionError('restart cell/pressure')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cases = [('linear-fluid',fluid(),radial(),False)]
    for r in (.7,1.3,2.4):
        state = State((0,1),(1.,1.),((3.,3.,3.),(3.+r,3.,3.)),((.01,.02,.03),(-.02,.01,.01)),Cell((8.,)*3))
        cases.append((f'nonlinear-dimer-{r}',state,radial(True),True))
    records = []
    for label,state,p,nonlinear in cases:
        g = f'exp(-0.5*(r-0.1)^2)*0.5*(1+cos({pi:.17g}*r/2.5))'
        z = f'(0.7*({g})+0.2)'
        expression = (f'0.8*((exp(2*{z})-1)/(exp(2*{z})+1)-{tanh(.2):.17g})'
                      if nonlinear else f'0.6*({g})')
        for bath in ('nve','nvt','npt'):
            kwargs,fixes = {},[]
            if bath == 'nvt':
                kwargs['nvt'] = NoseHoover(.2,.3,tchain=3,tloop=2)
                fixes = ['unfix integrate','fix bath all nvt temp .2 .2 .3 tchain 3 tloop 2',
                         'fix_modify bath temp full']
            elif bath == 'npt':
                kwargs['npt'] = AxisNPT(.2,.001,.3,1.,axes=('x','y'),couple='xy',mtk=False,tchain=3,pchain=3)
                fixes = ['unfix integrate','fix bath all npt temp .2 .2 .3 x .001 .001 1 y .001 .001 1 '
                         'couple xy mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
                         'fix_modify bath temp full press tensor']
            commands = ['pair_style lepton 2.5',f'pair_coeff * * "{expression}"']
            with TemporaryDirectory() as tmp:
                rows,atoms,cells = reference(Path(tmp),args.lmp,state,{},commands,.0005,10,fixes=fixes,
                                             record_cells=True,independent_thermo=True)
            frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
                types=state.types,potentials=[p],dt=.0005,steps=10,pressure=True,**kwargs))
            errors = np.zeros(6)
            for f,row,a,cell in zip(frames,rows,atoms,cells):
                actual_cell = f.settings.cell or Cell(f.settings.box)
                errors = np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.forces-a[:,7:10])),
                    abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),
                    np.max(abs(np.array(f.pressure_tensor)-row[5:11])),
                    np.max(abs(np.array(actual_cell.vectors)-cell.vectors))])
            if max(errors) > 2e-10:
                raise AssertionError((label,bath,errors))
            continuation(args.out/(label+'-'+bath+'.npz'),frames)
            record = dict(case=label+'-'+bath,particles=len(state.ids),frames=len(frames),exact_restart=True,
                **dict(zip(('max_position','max_force','max_energy','max_kinetic','max_pressure','max_cell'),map(float,errors))))
            records.append(record)
            print(json.dumps(record),flush=True)
    # Two species, angular descriptors, normalization and nonlinear hidden
    # layers are checked independently of the pair-equivalent source cases.
    s,p = system(),model()
    refinements = []
    for mode,extra in (('nve',{}),('npt',dict(npt=TriclinicNPT(.2,.001,.3,1.)))):
        drift = []
        for dt in (.004,.002,.001):
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[p],dt=dt,steps=round(.08/dt),pressure=True,**extra))
            energy = (lambda f:f.extended_energy) if extra else (lambda f:f.potential_energy+f.kinetic_energy)
            initial = energy(frames[0])
            drift.append(max(abs(energy(f)-initial) for f in frames))
        if min(drift[i]/drift[i+1] for i in range(2)) < 3.7:
            raise AssertionError(('many-body neural energy convergence',mode,drift))
        continuation(args.out/('angular-'+mode+'.npz'),frames)
        refinements.append(dict(mode=mode,timesteps=[.004,.002,.001],energy_drift=drift,exact_restart=True))
    # Independent angular descriptor formulas for one center and two neighbors.
    triangle = State((0,1,2),(1.,)*3,((0.,0.,0.),(1.,0.,0.),(.3,1.1,.2)),((0.,)*3,)*3,types=(1,2,2))
    analytic = []
    for kind in (3,9):
        descriptor = (kind,2,2,.3,-1.,2.,2.8,.1)
        network = NeuralNetworkPotential((descriptor,),((1,((((1.,),),(0.,)),)),(2,((((0.,),),(0.,)),))))
        r,slen,t = 1.,sqrt(1.34),sqrt(1.74)
        fc = lambda x:.5*(1+cos(pi*x/2.8))
        exponent = (r-.1)**2+(slen-.1)**2+((t-.1)**2 if kind == 3 else 0.)
        expected = .5*(1-.3/slen)**2*exp(-.3*exponent)*fc(r)*fc(slen)*(fc(t) if kind == 3 else 1.)
        actual = evaluate(triangle,[network]).energy
        if abs(actual-expected) > 3e-17:
            raise AssertionError(('analytic angular descriptor',kind,actual,expected))
        analytic.append(dict(type=kind,expected=expected,actual=actual,error=abs(actual-expected)))
    spec = potential_spec(p)
    spec.pop('style')
    (args.out/'angular-model.json').write_text(json.dumps(dict(version=1,**spec),indent=2)+'\n')
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=records,many_body_energy_refinement=refinements,analytic_angular=analytic,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, LEPTON',
        conventions='Synthetic weights validate implementation, not predictive accuracy for a material. '
          'Linear radial atomic networks are exactly pair additive; nonlinear tanh networks have an exact '
          'two-site pair expression. Unchanged source Lepton evaluates those identical functions under '
          'NVE/NVT/selected-axis NPT. This does not claim n2p2 file compatibility or direct source HDNNP validation. '
          'Angular two-species networks separately check analytic descriptors, Cartesian/cell derivatives, '
          'symmetries, energy refinement and file-independent exact continuation.'),indent=2)+'\n')


if __name__ == '__main__':
    main()
