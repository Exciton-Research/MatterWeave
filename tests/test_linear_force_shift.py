"""Source linear-force-shift imports select the existing native force law."""

from dataclasses import replace
import json
from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import (LennardJonesMixture, Morse, RadialMixture, State, evaluate, read_lammps_data)
from tests.test_mie import system

try:
    import numpy as np
except ImportError:
    np = None


def model(kind, rule='geometric', override=False):
    if kind == 'lj':
        rows = ((1,1,.4,.9,2.8),(2,2,.7,1.1,3.2))
        return LennardJonesMixture((*rows,(1,2,.3,1.,3.)) if override else rows,
                                  mix=rule,cutoff_mode='force_shift')
    return RadialMixture(tuple((a,b,Morse(e,alpha,r0,cutoff,cutoff_mode='force_shift'))
        for a,b,e,alpha,r0,cutoff in ((1,1,.4,1.2,1.1,2.7),(1,2,.6,1.4,1.2,3.2),(2,2,.5,1.1,1.3,3.))))


def source_style(kind):
    return ('lj' if kind=='lj' else 'morse')+'/smooth/linear'


def coefficients(kind, rule='geometric', override=False):
    p = model(kind,rule,override)
    return p.coefficients if kind=='lj' else tuple((a,b,child.depth,child.alpha,child.length,child.cutoff) for a,b,child in p.pairs)


def write_data(path, kind, *, override=False, omit_cutoffs=False):
    s = system(); diagonal = kind=='lj' and not override
    rows = []
    for a,b,*params in coefficients(kind,override=override):
        if omit_cutoffs:params=params[:-1]
        rows.append(' '.join(map(str,(a,*params) if diagonal else (a,b,*params))))
    atoms = [' '.join(map(str,(i+1,1,t,0.,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions))]
    velocities = [' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities)]
    path.write_text('Linear-force-shift import\n\n4 atoms\n2 atom types\n'
        '0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\nMasses\n\n1 1\n2 2\n\n'+
        ('Pair Coeffs' if diagonal else 'PairIJ Coeffs')+' # '+source_style(kind)+'\n\n'+'\n'.join(rows)+
        '\n\nAtoms # full\n\n'+'\n'.join(atoms)+'\n\nVelocities\n\n'+'\n'.join(velocities)+'\n')


def run_spec(kind):
    return dict(style='lennard_jones_mixture' if kind=='lj' else 'radial_mixture',lammps_coefficients=source_style(kind))


class LinearForceShiftImport(TestCase):
    def test_import_selects_force_shift_in_both_native_families(self):
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            root = Path(tmp); data,source = root/'input.data',root/'run.json'
            for kind in ('lj','morse'):
                write_data(data,kind)
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=[run_spec(kind)])))
                run = read_run(source)
                self.assertEqual(run.potentials,(model(kind),))
                self.assertEqual(evaluate(run.state,run.potentials,virial=True),evaluate(run.state,(model(kind),),virial=True))
                imported = read_lammps_data(data)
                if kind=='lj':self.assertEqual(imported.pair_coefficients(source_style(kind)),model(kind).coefficients)
                else:
                    self.assertEqual(RadialMixture(imported.radial_pairs(source_style(kind))),model(kind))
                    ordinary = RadialMixture(imported.radial_pairs('morse'))
                    self.assertTrue(all(child.cutoff_mode=='none' for _,_,child in ordinary.pairs))

    def test_analytic_force_subtraction_and_conservative_energy(self):
        for kind in ('lj','morse'):
            p = model(kind)
            cutoff = 2.8 if kind=='lj' else 2.7
            def raw(r):
                if kind=='lj':
                    x=(.9/r)**6
                    return 1.6*x*(x-1),9.6*x*(2*x-1)/r
                t=exp(-1.2*(r-1.1))
                return .4*(t*t-2*t),.96*t*(t-1)
            for r in (.9,1.2,2.,cutoff-1e-4,cutoff):
                state = State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2,types=(1,1))
                a = evaluate(state,(p,),virial=True)
                if r==cutoff:
                    self.assertEqual(a.energy,0.);self.assertEqual(a.forces,((0.,)*3,)*2)
                    continue
                energy,force=raw(r);edge,edge_force=raw(cutoff)
                self.assertAlmostEqual(a.energy,energy-edge+(r-cutoff)*edge_force,delta=3e-14*max(1.,abs(energy)))
                self.assertAlmostEqual(a.forces[0][0],force-edge_force,delta=3e-13*max(1.,abs(force)))
                h=1e-6
                energies=[evaluate(replace(state,positions=((r+sign*h,0.,0.),(0.,)*3)),(p,)).energy for sign in (-1,1)]
                self.assertAlmostEqual(a.forces[0][0],-(energies[1]-energies[0])/(2*h),delta=2e-8)

    def test_global_cutoff_fallback_and_conflicting_modes_fail(self):
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data,source=root/'input.data',root/'run.json'
            for kind in ('lj','morse'):
                write_data(data,kind,omit_cutoffs=True)
                imported=read_lammps_data(data)
                if kind=='lj':
                    rows=imported.pair_coefficients(source_style(kind),3.4)
                    self.assertTrue(all(row[-1]==3.4 for row in rows))
                else:
                    rows=imported.radial_pairs(source_style(kind),3.4)
                    self.assertTrue(all(row[2]['cutoff']==3.4 and row[2]['cutoff_mode']=='force_shift' for row in rows))
                params=dict(run_spec(kind),cutoff=3.4)
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=[params])))
                self.assertEqual(read_run(source).potentials[0].cutoff,3.4)
                for mode in ('none','energy_shift'):
                    source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=[dict(params,cutoff_mode=mode)])))
                    with self.assertRaisesRegex(ValueError,'requires force_shift'):read_run(source)


@skipUnless(np is not None,'requires arrays extra')
class LinearForceShiftContinuation(TestCase):
    def test_both_imports_embedded_in_both_protocol_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for kind in ('lj','morse'):
            for dictionary in (False,True):
                with TemporaryDirectory() as tmp:
                    root=Path(tmp);data,source=root/'input.data',root/'run.json';write_data(data,kind)
                    params=run_spec(kind)
                    entries={params['style']:{k:v for k,v in params.items() if k!='style'}} if dictionary else [params]
                    source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0005,
                        stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                    run=read_run(source);data.unlink();source.unlink()
                    frames=list(run_protocol(run,pressure=True));checkpoint=root/'state.npz';save_checkpoint(checkpoint,frames[2])
                    for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                        np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.extended_energy,b.extended_energy)
