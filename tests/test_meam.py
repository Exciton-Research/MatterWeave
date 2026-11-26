"""Conventional MEAM: analytic limits, screening forces, files and native runs."""

from dataclasses import replace
from itertools import product
import json
from math import exp,log,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,MEAM,MinimizationSettings,State,evaluate,minimize,velocity_verlet
from matterweave.meam_density import screening
from matterweave.native import potential_from_spec,potential_spec
from matterweave.runfile import read_run

try:
    import numpy as np
except ImportError:
    np = None


CU = ('Cu','fcc',12,29,63.54,5.10570729,3.634,2.20,6.,2.20,3.62,3.54,1.07,
      1.,3.13803254,2.49438711,2.95269237,1.,0)
NI = ('Ni','fcc',12,28,58.71,4.99,2.64,1.5,4.5,1.5,3.52,4.45,1.1,
      1.,1.692,4.987,3.683,1.,1)


def model(records=(),alloy=False):
    return MEAM((CU,NI) if alloy else (CU,),records)


def system(alloy=False):
    return State(range(4),[1.,2.,1.,1.5],
        [(1.,1.,1.),(3.6,1.,1.),(2.3,2.94,1.1),(4.8,3.1,1.8)],
        [(.1,0.,0.),(0.,.1,0.),(0.,0.,.1),(-.1,0.,0.)],
        Cell([12.]*3),types=[1,2,1,2] if alloy else [1]*4)


def write_library(path,rows=(CU,NI)):
    path.write_text('# conventional 19-column library\n'+'\n'.join(
        ' '.join(str(x) if isinstance(x,(int,float)) else repr(x) for x in row) for row in rows)+'\n')


class ReferencePhysics(TestCase):
    def test_perfect_fcc_cohesive_energy(self):
        x = [tuple(3.62*(a+b)+.1 for a,b in zip((i,j,k),basis))
             for i,j,k in product(range(3),repeat=3)
             for basis in ((0,0,0),(.5,.5,0),(.5,0,.5),(0,.5,.5))]
        s = State(range(108),[1.]*108,x,[(0.,0.,0.)]*108,Cell([10.86]*3))
        result = evaluate(s,[model()],virial=True)
        self.assertAlmostEqual(result.energy/108.,-3.54,delta=3e-10)
        self.assertLess(max(abs(v) for row in result.forces for v in row),1e-10)
        self.assertLess(max(abs(v)/s.cell.volume for v in result.virial),2e-8)

    def test_independent_dimer_density_and_pair_energy(self):
        # r is an exact pair-table knot, outside the ZBL transition.
        r,re = 600*(1.1*4./1000.),3.62/sqrt(2.)
        scaled = r/re-1.
        rho = [exp(-b*scaled) for b in CU[6:10]]
        t = (CU[14]+.6*CU[16],CU[15],CU[16])
        gamma = (t[0]*rho[1]**2+2./3.*t[1]*rho[2]**2+.4*t[2]*rho[3]**2)/rho[0]**2
        density = rho[0]*sqrt(1.+gamma)/12.
        dim_embedding = CU[12]*CU[11]*density*log(density)
        ref_embedding = CU[12]*CU[11]*rho[0]*log(rho[0])
        rose = -CU[11]*(1.+CU[5]*scaled)*exp(-CU[5]*scaled)
        expected = (2.*rose-2.*ref_embedding)/12.+2.*dim_embedding
        s = State([0,1],[1.,1.],[(0.,0.,0.),(r,0.,0.)],[(0.,0.,0.)]*2)
        self.assertAlmostEqual(evaluate(s,[model()]).energy,expected,places=12)
        self.assertEqual(evaluate(replace(s,positions=((0.,0.,0.),(5.,0.,0.))),[model()]).energy,0.)

    def test_screening_force_includes_third_atom(self):
        p = model()._parameters
        v = (2.6,0.,0.)
        w = (1.3,1.94,.1)
        neighbors = [[(1,v,6.76),(2,w,sum(x*x for x in w))],[],[]]
        s,gradients = screening(p,0,0,0,1,v,6.76,neighbors,[0,0,0])
        self.assertTrue(0. < s < 1.)
        third = next(g for k,_,g in gradients if k == 2)
        self.assertGreater(abs(third[1]),.1)
        values = []
        for sign in (-1,1):
            shifted = (w[0],w[1]+sign*1e-6,w[2])
            near = [[(1,v,6.76),(2,shifted,sum(x*x for x in shifted))],[],[]]
            values.append(screening(p,0,0,0,1,v,6.76,near,[0,0,0])[0])
        self.assertAlmostEqual(third[1],(values[1]-values[0])/2e-6,delta=1e-8)

    def test_alloy_flags_coordinate_gradients_and_six_virials(self):
        state = system(True)
        variants = [(),(('ialloy',(),1),),(('ialloy',(),2),),
            (('mixture_ref_t',(),1),),(('bkgd_dyn',(),1),),
            (('augt1',(),0),('erose_form',(),1),('attrac',(1,2),.03),('repuls',(1,2),.08)),
            (('nn2',(1,1),1),('Cmin',(1,1,1),.8),('nn2',(1,2),1),('lattce',(1,2),'b2'))]
        for records in variants:
            with self.subTest(records=records):
                term = model(records,True)
                result = evaluate(state,[term],virial=True)
                for i,axis in product(range(4),range(3)):
                    energies = []
                    for sign in (-1,1):
                        x = [list(row) for row in state.positions]
                        x[i][axis] += sign*1e-6
                        energies.append(evaluate(replace(state,positions=x),[term]).energy)
                    self.assertAlmostEqual(result.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=3e-8)
                for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                    energies = []
                    # The cluster is away from all periodic faces, so a free
                    # cluster strain isolates the same configurational virial.
                    for sign in (-1,1):
                        x = [list(row) for row in state.positions]
                        for row in x:
                            row[b] += sign*1e-6*row[a]
                        energies.append(evaluate(replace(state,positions=x,cell=None),[term]).energy)
                    self.assertAlmostEqual(result.virial[k],-(energies[1]-energies[0])/2e-6,delta=1e-7)
                for axis in range(3):
                    self.assertAlmostEqual(sum(row[axis] for row in result.forces),0.,places=12)

    def test_cutoff_transition_and_null_mapping(self):
        term = model()
        s = replace(system(),positions=((1.,1.,1.),(4.95,1.,1.),(10.,10.,10.),(8.,8.,8.)))
        actual = evaluate(s,[term])
        energies = []
        for sign in (-1,1):
            x = [list(row) for row in s.positions]
            x[1][0] += sign*1e-6
            energies.append(evaluate(replace(s,positions=x),[term]).energy)
        self.assertAlmostEqual(actual.forces[1][0],-(energies[1]-energies[0])/2e-6,delta=1e-7)
        excluded = MEAM((CU,),type_elements=((7,'Cu'),(3,'NULL')))
        s = State([0,1,2],[1.]*3,[(0.,0.,0.),(2.5,0.,0.),(1.2,0.,0.)],[(0.,0.,0.)]*3,types=[7,7,3])
        pair = State([0,1],[1.]*2,s.positions[:2],s.velocities[:2],types=[7,7])
        self.assertEqual(evaluate(s,[excluded]).energy,evaluate(pair,[excluded]).energy)
        self.assertEqual(evaluate(s,[excluded]).forces[2],(0.,0.,0.))

    def test_screener_outside_force_cutoff(self):
        # A = 0 removes embedding so the two surviving pair terms can be
        # evaluated independently. Atom 2 lies outside atom 0's force cutoff
        # but inside the screening ellipse of bond 0-1.
        from matterweave.meam_reference import cutoff
        term = MEAM((CU[:12]+(0.,)+CU[13:],))
        r,c,t = 3.98,2.6,.8125
        v = (r,0.,0.)
        w = (t*r,r*sqrt(c*t*(1.-t)),0.)
        self.assertGreater(sqrt(sum(x*x for x in w)),4.)
        d = sqrt(sum((a-b)**2 for a,b in zip(v,w)))
        table = term._parameters.tables[0,0]
        expected = cutoff((4.-r)/.1)[0]*cutoff((c-2.)/.8)[0]*table.at(r)[0]+table.at(d)[0]
        state = State([0,1,2],[1.]*3,[(0.,0.,0.),v,w],[(0.,0.,0.)]*3)
        self.assertAlmostEqual(evaluate(state,[term]).energy,expected,places=13)

    def test_angular_density_branches_and_mixed_non_cubic_background(self):
        state = system(True)
        variants = []
        for ibar in (-5,0,1,3,4):
            row = CU[:14]+(-8.,-3.,-4.)+CU[17:18]+(ibar,)
            variants.append(MEAM((row,NI),(('gsmooth_factor',(),4.),('emb_lin_neg',(),1))))
        hcp = ('Cu','hcp',12)+CU[3:18]+(1,)
        variants.append(MEAM((hcp,NI),(('mixture_ref_t',(),1),)))
        for term in variants:
            actual = evaluate(state,[term])
            energies = []
            for sign in (-2,-1,1,2):
                x = [list(row) for row in state.positions]
                x[2][1] += sign*1e-5
                energies.append(evaluate(replace(state,positions=x),[term]).energy)
            derivative = (energies[0]-8*energies[1]+8*energies[2]-energies[3])/12e-5
            self.assertAlmostEqual(actual.forces[2][1],-derivative,delta=5e-7)


class FilesAndValidation(TestCase):
    def test_multiline_parameters_first_duplicate_and_embedded_round_trip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            library,params = root/'library.meam',root/'alloy.meam'
            write_library(library,(CU,NI,('Cu',)+NI[1:]))
            params.write_text("# alloy\nrc = 4.d0 delr = 1.d-1\nialloy = 1\nlattce(1,\n2) = 'b2'\nCmax(1,2,1) = 1.0\nCmin(1,2,1) = 0.5\n")
            term = MEAM.from_files(library,params,elements=['Cu','Ni'])
            self.assertEqual(term.library,(CU,NI))
            restored = potential_from_spec(json.loads(json.dumps(potential_spec(term))))
            self.assertEqual(restored,term)
            spec = dict(style='meam',file=library.name,parameter_file=params.name,elements=['Cu','Ni'])
            self.assertEqual(potential_from_spec(spec,base_directory=root),term)
            state = system(True)
            source = root/'run.json'
            source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,
                box=[12.]*3,types=state.types,potentials=[spec],steps=0)))
            run = read_run(source)
            self.assertEqual(run.source_paths,(source.resolve(),library.resolve(),params.resolve()))
            self.assertEqual(run.potentials[0],term)

    def test_bad_coefficients_and_files(self):
        invalid = [(('rc',(),0),),(('delr',(),0),),(('ialloy',(),3),),(('nn2',(1,1),.5),),
            (('Cmax',(1,1,1),2.),),(('rho0',(1,),0.),),(('beta',(1,),3.),),
            (('Ec',(2,2),1.),),(('augt1',(),float('nan')),),(('lattce',(1,1),'c11'),)]
        for records in invalid:
            with self.subTest(records=records),self.assertRaises(ValueError):
                model(records)
        for row in ((CU[:13]+(2.,)+CU[14:]),(CU[:18]+(2,)),CU[:-1]):
            with self.assertRaises(ValueError):
                MEAM((row,))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'library.meam'
            write_library(path)
            with self.assertRaises(ValueError):
                MEAM.from_files(path,elements=['missing'])
            params = Path(tmp)/'bad.meam'
            for text in ('rc','rc =','rho0(1 = 2','rho0(1 2) = 2','rho0() = 1','rc = nan'):
                params.write_text(text)
                with self.subTest(text=text),self.assertRaises(ValueError):
                    MEAM.from_files(path,params,elements=['Cu'])
        with self.assertRaises(ValueError):
            evaluate(replace(system(),types=[9]*4),[model()])
        with self.assertRaises(ValueError):
            evaluate(replace(system(),positions=[(0.,0.,0.)]*4),[model()])


@skipUnless(np is not None,'requires arrays extra')
class NativeRuns(TestCase):
    def test_scalar_array_minimization_and_embedded_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        state,term = system(True),model(alloy=True)
        full = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
            potentials=[term],dt=.0001,steps=6,pressure=True))
        scalar = list(velocity_verlet(state,[term],.0001,6,virial=True))
        np.testing.assert_allclose(full[-1].forces,scalar[-1][1].forces,atol=2e-13,rtol=0.)
        relaxed = minimize(state,[term],MinimizationSettings(maxiter=5))
        self.assertLess(relaxed.evaluation.energy,full[0].potential_energy)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'meam.npz'
            save_checkpoint(path,full[2])
            for a,b in zip(restart(path,steps=4,pressure=True),full[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_protocol_restart_after_removing_both_potential_files(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        state = system(True)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            library,params,source,path = [root/name for name in ('library.meam','alloy.meam','run.json','run.npz')]
            write_library(library)
            params.write_text('rc = 4\nialloy = 2\n')
            source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,
                box=[12.]*3,types=state.types,potentials=[dict(style='meam',file=library.name,
                    parameter_file=params.name,elements=['Cu','Ni'])],dt=.0001,
                stages=[dict(name='first',steps=3),dict(name='second',steps=3)])))
            full = list(run_protocol(read_run(source)))
            save_checkpoint(path,full[2])
            library.unlink()
            params.unlink()
            for a,b in zip(restart(path,steps=4),full[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
