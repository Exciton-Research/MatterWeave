"""Adaptive REBO: intermolecular switching, path screening, torsion and BC forces."""

from dataclasses import replace
from itertools import product
import json
from math import exp,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import AIREBO,AIREBOMorse,AIREBOBC,Cell,State,evaluate
from matterweave.differentiation import value
from matterweave.native import potential_from_spec,potential_spec
from matterweave.runfile import read_run

try:
    import numpy as np
except ImportError:
    np = None


FIXTURES = Path(__file__).with_name('fixtures')


def model(kind='airebo',**options):
    spec = json.loads((FIXTURES/(kind+'-coefficients.json')).read_text())
    spec.update(options)
    return potential_from_spec(spec)


def state(kind='torsion'):
    if kind == 'path':
        x,labels = [(0,0,0),(1.8,0,0),(3.3,.3,0),(5.1,.3,.2)],[1]*4
    elif kind == 'bond-order':
        x,labels = [(0,0,0),(3.5,0,0),(0,1.4,0),(0,-1.4,0),(3.5,0,1.4),(3.5,0,-1.4)],[1]*6
    elif kind == 'fractional':
        x,labels = [(0,0,0),(1.85,.1,0),(-.7,1.7,0),(2.6,1.2,.3),(.5,-1.4,.2)],[1,1,1,2,2]
    else:
        x,labels = [(0,0,0),(1.4,0,0),(-.7,1.2,0),(-.7,-1.2,0),(2.1,.8,1.),(2.1,-.8,-1.)],[1]*6
    return State(range(len(x)),[1.]*len(x),[tuple(v+6. for v in row) for row in x],
                 [(0.,0.,0.)]*len(x),Cell([26.]*3),types=labels)


def write_file(path,term):
    c,g1,g2,h,gh = term.angular
    lines = ['# test potential',term._header+'test coefficients']+[str(v) for v in term.parameters]
    lines += ['5']+list(map(str,c))+[str(v) for table in (g1,g2) for row in table for v in row]
    lines += ['4']+list(map(str,h))+[str(v) for row in gh for v in row]
    for dimension in (2,2,3,3,3,3):
        lines += [str(2*dimension)]+['0\n1']*dimension+['0']*(4**dimension)
    if isinstance(term,AIREBOBC):
        knots = [(i,j,f) for i in range(7) for j in range(7) if (f := term.bond_knots[7*i+j]) != 0.]
        lines += [str(len(knots))]+[' '.join(map(str,row)) for row in knots]
    path.write_text('\n'.join(lines)+'\n')


class AdaptivePhysics(TestCase):
    def test_independent_outer_lj_and_morse_pairs(self):
        for kind in ('airebo','airebo-morse','airebo-bc'):
            term = model(kind)
            for r in (4.,8.2,10.3):
                s = State([0,1],[1.,1.],[(0.,0.,0.),(r,0.,0.)],[(0.,0.,0.)]*2)
                result = evaluate(s,[term])
                if r >= 10.2:
                    self.assertEqual(result.energy,0.)
                    continue
                c = term.parameters
                if kind == 'airebo-morse':
                    epsilon,alpha,re = c[65],c[68],c[71]
                    x = exp(-alpha*(r-re))
                    radial = epsilon*x*(x-2.)
                    derivative = 2.*epsilon*alpha*x*(1.-x)
                else:
                    epsilon,sigma = c[56],c[59]
                    sixth = (sigma/r)**6
                    radial = 4.*epsilon*sixth*(sixth-1.)
                    derivative = 24.*epsilon*sixth*(1.-2.*sixth)/r
                lo,hi = term.cutoff_min*c[59],term.cutoff_scale*c[59]
                t = max(0.,(r-lo)/(hi-lo))
                fc = 1.-t*t*(3.-2.*t)
                df = 6.*(t*t-t)/(hi-lo) if r > lo else 0.
                self.assertAlmostEqual(result.energy,radial*fc,places=14)
                self.assertAlmostEqual(result.forces[0][0],derivative*fc+radial*df,places=13)

    def test_one_two_and_three_bond_connection_products(self):
        term,s = model(),state('path')
        env = term._environment(s,[0]*4,term._parameters,term.cutoff)
        self.assertAlmostEqual(value(env.connection(0,1)),value(env.weights[0,1]),places=14)
        self.assertAlmostEqual(value(env.connection(0,2)),value(env.weights[0,1]*env.weights[1,2]),places=14)
        self.assertAlmostEqual(value(env.connection(0,3)),value(env.weights[0,1]*env.weights[1,2]*env.weights[2,3]),places=14)
        self.assertTrue(0. < value(env.connection(0,3)) < 1.)

    def test_forces_and_six_virials_inside_switches(self):
        for kind in ('airebo','airebo-morse','airebo-bc'):
            term = model(kind)
            for name in ('path','bond-order','fractional','torsion'):
                s = state(name)
                actual = evaluate(s,[term],virial=True)
                for i,axis in product(range(len(s.ids)),range(3)):
                    energies = []
                    for sign in (-1,1):
                        x = [list(row) for row in s.positions]
                        x[i][axis] += sign*1e-6
                        energies.append(evaluate(replace(s,positions=x),[term]).energy)
                    self.assertAlmostEqual(actual.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=2e-7)
                for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                    energies = []
                    for sign in (-1,1):
                        x = [list(row) for row in s.positions]
                        for row in x:
                            row[b] += sign*1e-6*row[a]
                        energies.append(evaluate(replace(s,positions=x,cell=None),[term]).energy)
                    self.assertAlmostEqual(actual.virial[index],-(energies[1]-energies[0])/2e-6,delta=1e-6)

    def test_flags_bond_order_switch_and_bond_centered_cross_forces(self):
        first,second = state('torsion'),state('bond-order')
        positions = first.positions+tuple((x+30.,y,z) for x,y,z in second.positions)
        s = State(range(12),[1.]*12,positions,[(0.,0.,0.)]*12)
        energies = {(lj,tor):evaluate(s,[model(lj=lj,torsion=tor)]).energy for lj,tor in product((False,True),repeat=2)}
        self.assertGreater(abs(energies[False,True]-energies[False,False]),.001)
        self.assertGreater(abs(energies[True,False]-energies[False,False]),1e-6)
        self.assertAlmostEqual(energies[True,True],energies[False,False]+energies[False,True]-energies[False,False]
            +energies[True,False]-energies[False,False],places=12)
        term,s = model(),state('bond-order')
        env = term._environment(s,[0]*6,term._parameters,term.cutoff)
        order = value(env.bond_order(0,1,modified_length=1.7))
        self.assertTrue(.77 < order < .81)
        actual = evaluate(state('fractional'),[model('airebo-bc')])
        standard = evaluate(state('fractional'),[model()])
        self.assertGreater(abs(actual.energy-standard.energy),.001)
        self.assertGreater(max(abs(a-b) for x,y in zip(actual.forces,standard.forces) for a,b in zip(x,y)),.001)

    def test_cutoff_min_defaults_and_smooth_endpoint(self):
        term = model(cutoff_scale=2.5,cutoff_min=None)
        self.assertAlmostEqual(term.cutoff_min,1.66,places=14)
        cutoff = 2.5*3.4
        for r in (cutoff-1e-5,cutoff,cutoff+1e-5):
            s = State([0,1],[1.,1.],[(0.,0.,0.),(r,0.,0.)],[(0.,0.,0.)]*2)
            result = evaluate(s,[term])
            self.assertLess(abs(result.energy),1e-12)
            self.assertLess(abs(result.forces[0][0]),1e-8)

    def test_periodic_path_images_must_match_the_interacting_image(self):
        # A three-bond chain connects two different images of the same
        # end atom. It must not suppress the short-image LJ interaction.
        term = model(cutoff_scale=.8,cutoff_min=.5)
        s = State(range(3),[1.]*3,[(.1,1.,1.),(1.9,1.,1.),(3.7,1.,1.)],
                  [(0.,0.,0.)]*3,Cell([6.]*3))
        env = term._environment(s,[0]*3,term._parameters,term.cutoff)
        # Pair 0-2 has separation 2.4 via the short image and 3.6 via the
        # two-bond chain; the latter must not count as its connection.
        self.assertIn((0,2),env.long_pairs)
        self.assertEqual(value(env.connection(0,2)),0.)


class AdaptiveValidation(TestCase):
    def test_file_variants_and_missing_bond_centered_knots(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind,cls in (('airebo',AIREBO),('airebo-morse',AIREBOMorse),('airebo-bc',AIREBOBC)):
                term = model(kind)
                path = root/(kind+'.potential')
                write_file(path,term)
                loaded = cls.from_file(path)
                self.assertEqual(loaded.parameters,term.parameters)
                self.assertEqual(loaded.angular,term.angular)
                if isinstance(term,AIREBOBC):
                    self.assertEqual(loaded.bond_knots,term.bond_knots)
                with self.assertRaises(ValueError):
                    AIREBOMorse.from_file(path) if kind != 'airebo-morse' else AIREBO.from_file(path)
            with self.assertRaises(ValueError):
                AIREBOBC.from_file(root/'airebo.potential')

    def test_serialization_and_invalid_options(self):
        for kind,cls in (('airebo',AIREBO),('airebo-morse',AIREBOMorse),('airebo-bc',AIREBOBC)):
            term = model(kind)
            restored = potential_from_spec(json.loads(json.dumps(potential_spec(term))))
            self.assertIsInstance(restored,cls)
            self.assertEqual(evaluate(state('fractional'),[term]),evaluate(state('fractional'),[restored]))
            for options in (dict(cutoff_scale=0.),dict(cutoff_min=3.),dict(cutoff_min=-1.),dict(lj=1),dict(torsion=0)):
                with self.assertRaises(ValueError):
                    replace(term,**options)
        with self.assertRaises(ValueError):
            replace(model('airebo-bc'),bond_knots=(0.,))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'run.json'
            s = state('fractional')
            spec = potential_spec(model(lj=False))
            path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,
                box=[26.]*3,types=s.types,potentials=[spec],steps=0)))
            self.assertEqual(read_run(path).potentials[0],model(lj=False))


@skipUnless(np is not None,'requires arrays extra')
class AdaptiveRuns(TestCase):
    def test_protocol_restart_after_deleting_potential_files(self):
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import restart,save_checkpoint
        for kind in ('airebo','airebo-morse','airebo-bc'):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                potential,source,checkpoint = root/'potential.txt',root/'run.json',root/'restart.npz'
                term,s = model(kind),state('fractional')
                write_file(potential,term)
                style = potential_spec(term)['style']
                source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,
                    box=[26.]*3,types=s.types,dt=.0001,potentials=[dict(style=style,file=potential.name,
                        lj=True,torsion=True)],stages=[dict(name='first',steps=3),dict(name='second',steps=3)])))
                frames = list(run_protocol(read_run(source)))
                save_checkpoint(checkpoint,frames[2])
                potential.unlink()
                for a,b in zip(restart(checkpoint,steps=4),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)

    def test_all_variants_array_restart_and_scalar_agreement(self):
        from matterweave import velocity_verlet
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        for kind in ('airebo','airebo-morse','airebo-bc'):
            term,s = model(kind),state('fractional')
            full = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[term],steps=6,dt=.0001,pressure=True))
            scalar = list(velocity_verlet(s,[term],.0001,6,virial=True))
            np.testing.assert_allclose(full[-1].forces,scalar[-1][1].forces,atol=2e-12,rtol=0.)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'airebo.npz'
                save_checkpoint(path,full[2])
                for a,b in zip(restart(path,steps=4,pressure=True),full[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)
