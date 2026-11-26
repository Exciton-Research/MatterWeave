"""MS-MEAM subtractive density channels, analytic limits and embedded files."""

from dataclasses import replace
from itertools import product
import json
from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import MEAM,MSMEAM,Cell,State,evaluate
from matterweave.native import potential_from_spec,potential_spec
from matterweave.runfile import read_run

try:
    import numpy as np
except ImportError:
    np = None


H = ('H','dim',1.,1,1.0079,2.960,2.960,3.,1.,1.,1.,3.,1.,.741,2.235,2.50,
     1.,.44721,0.,0.,0.,.31623,0.,6.70,0)
GA = ('Ga4','fcc',12.,31,69.723,4.42,4.80,3.10,6.,0.,0.,0.,.5,4.247,2.897,.97,
      1.,1.649,1.435,0.,0.,0.,2.,.70,0)
CU = ('Cu','fcc',12,29,63.54,5.10570729,3.634,2.20,6.,2.20,3.62,3.54,1.07,
      1.,3.13803254,2.49438711,2.95269237,1.,0)


def system(alloy=False):
    return State(range(4),[1.,2.,1.,1.5],
        [(1.,1.,1.),(3.6,1.,1.),(2.3,2.94,1.1),(4.8,3.1,1.8)],
        [(.1,0.,0.),(0.,.1,0.),(0.,0.,.1),(-.1,0.,0.)],
        Cell([12.]*3),types=[1,2,1,2] if alloy else [1]*4)


def model(records=()):
    return MSMEAM((H,GA),(('augt1',(),0),)+tuple(records))


def write_library(path,rows=(H,GA)):
    path.write_text('# MS-MEAM library\n'+'\n'.join(' '.join(map(str,row)) for row in rows)+'\n')


class MultistatePhysics(TestCase):
    def test_analytic_hydrogen_dimer_rose_energy(self):
        term = MSMEAM((H,),(('augt1',(),0),))
        r = 170*(1.1*4./1000.)
        reduced = H[5]*(r/H[13]-1.)
        expected = -2.*H[14]*(1.+reduced)*exp(-reduced)
        state = State([0,1],[1.,1.],[(0.,0.,0.),(r,0.,0.)],[(0.,0.,0.)]*2)
        self.assertAlmostEqual(evaluate(state,[term]).energy,expected,places=12)

    def test_zero_secondary_channels_reduce_to_conventional_squared_weights(self):
        weights = (.5,.8,.3)
        conventional = CU[:14]+tuple(t*t for t in weights)+CU[17:]
        multi = CU[:10]+(1.,2.,3.)+CU[10:14]+weights+(0.,0.,0.)+CU[17:]
        first = MEAM((conventional,),(('augt1',(),0),('ialloy',(),2)))
        second = MSMEAM((multi,),(('augt1',(),0),))
        a,b = [evaluate(system(),[term],virial=True) for term in (first,second)]
        self.assertAlmostEqual(a.energy,b.energy,places=13)
        for x,y in zip(a.forces,b.forces):
            for v,w in zip(x,y):
                self.assertAlmostEqual(v,w,places=12)
        for x,y in zip(a.virial,b.virial):
            self.assertAlmostEqual(x,y,places=12)

    def test_all_cartesian_and_six_strain_derivatives(self):
        # These distances keep both H and Ga radial density channels active
        # and include a partially screened bond.
        state = replace(system(True),cell=Cell([16.]*3))
        term = model((('lattce',(1,2),'l12'),('re',(1,2),3.19),('alpha',(1,2),6.6),
                      ('nn2',(1,2),1),('emb_lin_neg',(),1),('bkgd_dyn',(),1)))
        result = evaluate(state,[term],virial=True)
        for i,axis in product(range(4),range(3)):
            values = []
            for sign in (-1,1):
                x = [list(row) for row in state.positions]
                x[i][axis] += sign*1e-6
                values.append(evaluate(replace(state,positions=x),[term]).energy)
            self.assertAlmostEqual(result.forces[i][axis],-(values[1]-values[0])/2e-6,delta=2e-8)
        for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            values = []
            for sign in (-1,1):
                x = [list(row) for row in state.positions]
                for row in x:
                    row[b] += sign*1e-6*row[a]
                values.append(evaluate(replace(state,positions=x,cell=None),[term]).energy)
            self.assertAlmostEqual(result.virial[k],-(values[1]-values[0])/2e-6,delta=5e-8)
        for axis in range(3):
            self.assertAlmostEqual(sum(row[axis] for row in result.forces),0.,places=13)

    def test_secondary_channels_change_observable_energy_and_force(self):
        state = replace(system(True),cell=Cell([16.]*3))
        original = model()
        zeroed = tuple(row[:20]+(0.,0.,0.)+row[23:] for row in (H,GA))
        without = MSMEAM(zeroed,(('augt1',(),0),))
        a,b = [evaluate(state,[term]) for term in (original,without)]
        self.assertGreater(abs(a.energy-b.energy),.001)
        self.assertGreater(max(abs(x-y) for u,v in zip(a.forces,b.forces) for x,y in zip(u,v)),.001)

    def test_legacy_mixed_reference_normalization_remains_conservative(self):
        row = H[:-1]+(1,)
        term = MSMEAM((row,GA),(('augt1',(),0),('mixture_ref_t',(),1)))
        state = replace(system(True),cell=Cell([16.]*3))
        actual = evaluate(state,[term])
        for i,axis in ((0,0),(1,0),(2,1)):
            energies = []
            for sign in (-1,1):
                x = [list(row) for row in state.positions]
                x[i][axis] += sign*1e-6
                energies.append(evaluate(replace(state,positions=x),[term]).energy)
            self.assertAlmostEqual(actual.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=3e-8)

    def test_files_format_selection_validation_and_null_types(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            library,parameters,source = [root/name for name in ('library.msmeam','HGa.msmeam','run.json')]
            write_library(library)
            parameters.write_text('augt1=0\nrc=4\n')
            term = MSMEAM.from_files(library,parameters,elements=['H','Ga4'],type_elements=((7,'Ga4'),(3,'NULL')))
            restored = potential_from_spec(json.loads(json.dumps(potential_spec(term))))
            self.assertEqual(restored,term)
            spec = dict(style='meam_ms',file=library.name,parameter_file=parameters.name,elements=['H','Ga4'])
            state = replace(system(True),cell=Cell([16.]*3))
            source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,
                box=[16.]*3,types=state.types,potentials=[spec],steps=0)))
            self.assertIsInstance(read_run(source).potentials[0],MSMEAM)
            with self.assertRaises(ValueError):
                MEAM.from_files(library,elements=['H'])
            write_library(library,(CU,))
            with self.assertRaises(ValueError):
                MSMEAM.from_files(library,elements=['Cu'])
        state = State([0,1],[1.,1.],[(0.,0.,0.),(1.,0.,0.)],[(0.,0.,0.)]*2,types=[7,3])
        self.assertEqual(evaluate(state,[term]).energy,0.)
        for records in ((('ialloy',(),0),),(('ialloy',(),2),)):
            with self.assertRaises(ValueError):
                model(records)
        with self.assertRaises(ValueError):
            MSMEAM((H[:10]+(-1.,)+H[11:],))


@skipUnless(np is not None,'requires arrays extra')
class MultistateRuns(TestCase):
    def test_deleted_files_minimization_and_restart(self):
        from matterweave import minimize,MinimizationSettings
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import restart,save_checkpoint
        state = replace(system(True),cell=Cell([16.]*3))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            library,parameters,source,checkpoint = [root/name for name in ('library.msmeam','HGa.msmeam','run.json','run.npz')]
            write_library(library)
            parameters.write_text('augt1=0\nrc=4\n')
            source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,
                box=[16.]*3,types=state.types,potentials=[dict(style='meam_ms',file=library.name,
                    parameter_file=parameters.name,elements=['H','Ga4'])],dt=.00001,
                stages=[dict(name='first',steps=3),dict(name='second',steps=3)])))
            run = read_run(source)
            frames = list(run_protocol(run))
            relaxed = minimize(state,run.potentials,MinimizationSettings(maxiter=5))
            self.assertLess(relaxed.evaluation.energy,frames[0].potential_energy)
            save_checkpoint(checkpoint,frames[2])
            library.unlink()
            parameters.unlink()
            for a,b in zip(restart(checkpoint,steps=4),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.potential_energy,b.potential_energy)
