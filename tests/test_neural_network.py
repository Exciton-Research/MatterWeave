"""Atomic descriptors, dense energy derivatives, symmetries and persistence."""

from dataclasses import replace
import json
from math import cos,exp,fsum,pi,sin,sqrt,tanh
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,NeuralNetworkPotential,State,evaluate,minimize
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


def radial(nonlinear=False):
    layers = ((((.3,),),(0.,)),)
    if nonlinear:
        layers = ((((.7,),),(.2,)),(((.4,),),(-.4*tanh(.2),)))
    return NeuralNetworkPotential(((2,1,.5,.1,2.5),),((1,layers),))


def system():
    return State((0,1,2,3),(1.,2.,1.,2.),((1.,1.,1.),(2.1,1.2,1.1),(1.4,2.1,1.3),(2.2,2.2,1.7)),
        ((.01,.02,.03),(-.02,.01,.01),(.02,-.01,0.),(-.01,.03,.01)),
        Cell((8.,)*3,(.3,-.2,.1)),types=(1,2,1,2))


def model():
    functions = ((2,1,.4,.1,2.8),(2,2,.6,.3,2.8),
                 (3,1,2,.2,1.,2.,2.8,.1),(9,1,2,.3,-1.,2.,2.8,.2))
    first = ((((.2,-.1,.3,.15),(-.15,.25,.1,-.2)),(.05,-.03)),(((.4,-.3),),(.02,)))
    second = ((((.1,.2,-.1,.25),(-.2,.15,.2,.1)),(-.01,.04)),(((.3,.2),),(-.01,)))
    return NeuralNetworkPotential(functions,((1,first),(2,second)),centers=(.1,.2,.05,.1),
        scales=(1.2,.8,.6,1.1),energy_scale=.7,energy_offsets=((1,-.02),(2,.03)))


class AtomicNetwork(TestCase):
    def test_radial_linear_and_nonlinear_dimer_analytic_energy_force(self):
        for nonlinear in (False,True):
            p = radial(nonlinear)
            for r in (.7,1.3,2.4):
                state = State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2)
                actual = evaluate(state,[p],virial=True)
                gaussian = exp(-.5*(r-.1)**2)
                cut = .5*(1+cos(pi*r/2.5))
                g = gaussian*cut
                derivative = gaussian*(-(r-.1)*cut-.5*pi/2.5*sin(pi*r/2.5))
                if nonlinear:
                    t = tanh(.7*g+.2)
                    energy = .8*(t-tanh(.2))
                    d = .8*.7*(1-t*t)*derivative
                else:
                    energy,d = .6*g,.6*derivative
                self.assertAlmostEqual(actual.energy,energy,delta=2e-16)
                self.assertAlmostEqual(actual.forces[0][0],d,delta=3e-16)
                self.assertAlmostEqual(actual.virial[0],-r*d,delta=3e-16)
                self.assertEqual(fsum(p.atomic_energies(state)),actual.energy)
        state = State((0,1),(1.,1.),((0.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2)
        minimum = minimize(state,[radial()])
        self.assertTrue(minimum.converged,minimum.reason)
        self.assertLess(minimum.evaluation.energy,1e-8)

    def test_angular_descriptors_independent_closed_formula(self):
        # Only center type 1 has an energetic output. Its two type-2 neighbors
        # select one unordered pair in both angular definitions.
        s = State((0,1,2),(1.,)*3,((0.,0.,0.),(1.,0.,0.),(.3,1.1,.2)),((0.,)*3,)*3,types=(1,2,2))
        for kind in (3,9):
            descriptor = (kind,2,2,.3,-1.,2.,2.8,.1)
            p = NeuralNetworkPotential((descriptor,),((1,((((1.,),),(0.,)),)),(2,((((0.,),),(0.,)),))))
            r,slen,t = 1.,sqrt(.3**2+1.1**2+.2**2),sqrt(.7**2+1.1**2+.2**2)
            cosine = .3/slen
            fc = lambda x:.5*(1+cos(pi*x/2.8))
            radial_part = (r-.1)**2+(slen-.1)**2+((t-.1)**2 if kind == 3 else 0.)
            expected = .5*(1-cosine)**2*exp(-.3*radial_part)*fc(r)*fc(slen)*(fc(t) if kind == 3 else 1.)
            self.assertAlmostEqual(evaluate(s,[p]).energy,expected,delta=2e-17)
            self.assertAlmostEqual(p.symmetry_values(s)[0][0],expected,delta=2e-17)

    def test_all_cartesian_cell_derivatives_and_invariances(self):
        s,p = system(),model()
        result = evaluate(s,[p],virial=True)
        for i in range(4):
            for a in range(3):
                energies = []
                for sign in (-1,1):
                    x = [list(row) for row in s.positions]
                    x[i][a] += sign*1e-6
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=8e-10)
        for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            energies = []
            for sign in (-1,1):
                h = sign*1e-6
                x = [tuple(v+h*row[b] if c == a else v for c,v in enumerate(row)) for row in s.positions]
                v = [tuple(z+h*row[b] if c == a else z for c,z in enumerate(row)) for row in s.cell.vectors]
                cell = Cell((v[0][0],v[1][1],v[2][2]),(v[1][0],v[2][0],v[2][1]))
                energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
            self.assertAlmostEqual(result.virial[k],-(energies[1]-energies[0])/2e-6,delta=8e-10)
        moved = evaluate(replace(s,positions=tuple(tuple(v+t for v,t in zip(x,(1.2,-.7,2.3))) for x in s.positions)),[p])
        self.assertAlmostEqual(moved.energy,result.energy,delta=2e-15)
        rotation = lambda x:(-x[1],x[0],x[2])
        rotated = evaluate(replace(s,positions=tuple(map(rotation,s.positions)),cell=None),[p])
        self.assertAlmostEqual(rotated.energy,result.energy,delta=1e-15)
        for a,b in zip(rotated.forces,map(rotation,result.forces)):
            for x,y in zip(a,b):
                self.assertAlmostEqual(x,y,delta=2e-15)
        permutation = (2,0,3,1)
        shuffled = replace(s,**{name:tuple(getattr(s,name)[i] for i in permutation)
                               for name in ('ids','masses','positions','velocities','types','charges')})
        actual = evaluate(shuffled,[p])
        self.assertAlmostEqual(actual.energy,result.energy,delta=1e-15)
        for i,row in zip(permutation,actual.forces):
            for a,b in zip(row,result.forces[i]):
                self.assertAlmostEqual(a,b,delta=2e-15)

    def test_validation_model_file_and_specification(self):
        p = model()
        self.assertEqual(potential_from_spec(potential_spec(p)),p)
        for kwargs in (dict(scales=(1.,)),dict(scales=(0.,)*4),dict(networks=((1,((((1.,),),(0.,)),)),)),
                       dict(symmetry_functions=((9,1,2,.3,.5,2.,2.8),)),dict(energy_scale=-1.)):
            with self.assertRaises(ValueError):
                replace(p,**kwargs)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.json'
            spec = potential_spec(p)
            spec.pop('style')
            path.write_text(json.dumps(dict(version=1,**spec)))
            self.assertEqual(NeuralNetworkPotential.from_file(path),p)
            path.write_text(json.dumps(dict(version=True,**spec)))
            with self.assertRaises(ValueError):
                NeuralNetworkPotential.from_file(path)
        with self.assertRaisesRegex(ValueError,'overlap'):
            evaluate(replace(system(),positions=((0.,)*3,)*4),[p])


@skipUnless(np is not None,'requires arrays extra')
class ModelPersistence(TestCase):
    def test_deleted_weight_file_protocol_and_conservative_energy(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s,p = system(),model()
        drift = []
        for dt in (.002,.001):
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                                     potentials=[p],dt=dt,steps=round(.05/dt)))
            initial = frames[0].potential_energy+frames[0].kinetic_energy
            drift.append(max(abs(f.potential_energy+f.kinetic_energy-initial) for f in frames))
        self.assertLess(drift[1],.27*drift[0])
        with TemporaryDirectory() as tmp:
            weights,source,saved = (Path(tmp)/name for name in ('weights.json','run.json','saved.npz'))
            spec = potential_spec(p)
            spec.pop('style')
            weights.write_text(json.dumps(dict(version=1,**spec)))
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,box=s.cell.lengths,tilts=s.cell.tilts,potentials=dict(neural_network=dict(file=weights.name)),
                dt=.0005,stages=[dict(name='nve',steps=3),dict(name='nvt',steps=4,nvt=dict(temperature=.1,tdamp=.3)),
                    dict(name='npt',steps=4,npt=dict(mode='tri',temperature=.1,pressure=.001,tdamp=.3,pdamp=1.))])))
            frames = list(run_protocol(read_run(source),pressure=True))
            weights.unlink()
            source.unlink()
            for split in (0,3,8):
                save_checkpoint(saved,frames[split])
                actual = list(restart(saved,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames[split:]))
                for a,b in zip(actual,frames[split:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.settings.cell,b.settings.cell)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()
