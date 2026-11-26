"""ACKS2 quadratic minima, dissociation, response forces and reactive runs."""

from dataclasses import replace
from itertools import product
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ACKS2,Cell,ChargeEquilibration,Coulomb,State,evaluate,velocity_verlet,minimize,MinimizationSettings
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def model(**options):
    return ACKS2(((1,3.,25.,1.,4.),(2,7.,28.,1.2,4.)),500.,cutoff=8.,**options)


def cluster():
    return State([11,23,37,53],[1.,2.,1.,2.],[(5.,5.,5.),(6.2,5.2,5.1),(5.3,6.5,5.7),(6.8,6.7,5.4)],
                 [(0.,.01,0.),(.01,0.,0.),(0.,0.,.01),(-.01,0.,0.)],Cell([26.]*3),types=[1,2,1,2])


def water():
    return State([17,23,41],[16.,1.,1.],[(6.,6.,6.),(6.96,6.,6.),(5.76,6.93,6.)],
                 [(0.,0.,0.)]*3,Cell([26.]*3),types=[1,2,2])


def reactive(**options):
    data = json.loads((Path(__file__).with_name('fixtures')/'reaxff-acks2-water.json').read_text())
    data.update(options)
    return potential_from_spec(data)


class VariationalACKS2(TestCase):
    def test_weak_links_preserve_stability_and_solver_conditioning(self):
        def kernel(a,b,r):
            if r >= 8.:
                return 0.
            t = r/8.
            taper = (1.-t)**4*(1.+4.*t+10.*t*t+20.*t**3)
            return 14.4*taper/(r**3+(a*b)**-1.5)**(1./3.)
        for hardness,softness in ((25.,500.),(1.,.01)):
            p = ACKS2(((1,3.,hardness,1.,4.),(2,7.,hardness+3.,1.2,4.)),softness,cutoff=8.)
            for gap in (.001,1e-5,1e-7,0.):
                distance = 6.-gap
                s = State(range(4),[1.]*4,[(0.,0.,0.),(2.,0.,0.),(distance,0.,0.),(distance+2.,0.,0.)],
                          [(0.,0.,0.)]*4,types=[1,2,1,2])
                coupling = kernel(1.,1.,distance)+kernel(1.2,1.2,distance)-kernel(1.,1.2,distance+2.)-kernel(1.,1.2,distance-2.)
                w = softness*.5**3*.5**6
                expected = 4./(2.*hardness+3.-2.*kernel(1.,1.2,2.)+1./w+coupling)
                solution = p.solve(s)
                self.assertLessEqual(solution.residual,p.tolerance)
                for actual,target in zip(solution.charges,(expected,-expected,expected,-expected)):
                    self.assertAlmostEqual(actual,target,delta=3e-13)
        # More than 64 sites exercises the matrix-free large-system path.
        x = [(i*(6.-1e-5)+shift,0.,0.) for i in range(33) for shift in (0.,2.)]
        s = State(range(66),[1.]*66,x,[(0.,0.,0.)]*66,types=[1,2]*33)
        p = model(max_iterations=100)
        solution = p.solve(s)
        self.assertLess(solution.iterations,100)
        self.assertLessEqual(solution.residual,p.tolerance)
        self.assertEqual(p.solve(replace(s,charges=solution.charges)).iterations,0)

    def test_independent_dimer_minimum_energy_force_and_dissociation(self):
        p = model()
        first,second = p.coefficients
        for r in (1.5,2.,3.,3.9,3.99,3.999,3.999999,4.,5.):
            s = State([13,71],[1.,1.],[(0.,0.,0.),(r,0.,0.)],[(0.,0.,0.)]*2,types=[1,2])
            t = r/p.cutoff
            taper = (1.-t)**4*(1.+4.*t+10.*t*t+20.*t**3)
            dtaper = -140.*t**3*(1.-t)**3/p.cutoff
            shield = (r**3+(first[3]*second[3])**-1.5)**(1./3.)
            j = p.coupling*taper/shield
            dj = p.coupling*(dtaper/shield-taper*r*r/shield**4)
            t = min(1.,r/4.)
            weight = 500.*t**3*(1.-t)**6
            derivative = 3.*500./4.*t*t*(1.-t)**5*(1.-3.*t)
            d = first[2]+second[2]-2.*j
            difference = first[1]-second[1]
            q = -difference*weight/(1.+d*weight)
            energy = -.5*difference*difference*weight/(1.+d*weight)
            force = .5*difference*difference*(derivative+2.*dj*weight*weight)/(1.+d*weight)**2
            solution = p.solve(s)
            actual = evaluate(s,[p],virial=True)
            self.assertAlmostEqual(solution.charges[0],q,delta=max(2e-15,abs(q)*2e-14))
            self.assertAlmostEqual(solution.charges[1],-q,delta=max(2e-15,abs(q)*2e-14))
            if abs(energy) > 0.:
                self.assertAlmostEqual(actual.energy/energy,1.,delta=3e-14)
            else:
                self.assertEqual(actual.energy,0.)
            self.assertAlmostEqual(actual.forces[1][0],force,delta=max(2e-15,abs(force)*2e-14))
            self.assertLessEqual(solution.residual,p.tolerance)
        separated = replace(s,positions=[(0.,0.,0.),(5.,0.,0.)])
        qeq = ChargeEquilibration(tuple(row[:4] for row in p.coefficients),cutoff=8.,method='shielded',coupling=14.4)
        self.assertGreater(abs(qeq.equilibrate(separated)[0]),.01)
        self.assertEqual(p.equilibrate(separated),(0.,0.))

    def test_all_cartesian_and_six_cell_derivatives_including_fixed_charges(self):
        s,p,h = cluster(),model(),1e-5
        actual = evaluate(s,[p],virial=True)
        for i,axis in product(range(4),range(3)):
            energies = []
            for sign in (-2,-1,1,2):
                x = [list(row) for row in s.positions]
                x[i][axis] += sign*h
                energies.append(evaluate(replace(s,positions=x),[p]).energy)
            derivative = (energies[0]-8.*energies[1]+8.*energies[2]-energies[3])/(12.*h)
            self.assertAlmostEqual(-derivative,actual.forces[i][axis],delta=3e-9)
        for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            energies = []
            for sign in (-2,-1,1,2):
                x = [list(row) for row in s.positions]
                for row in x:
                    row[b] += sign*h*row[a]
                energies.append(evaluate(replace(s,positions=x),[p]).energy)
            derivative = (energies[0]-8.*energies[1]+8.*energies[2]-energies[3])/(12.*h)
            self.assertAlmostEqual(-derivative,actual.virial[index],delta=3e-9)
        fixed = replace(s,charges=[.1,-.2,.2,-.1])
        actual = p.evaluate_equilibrated(fixed)
        values = []
        for sign in (-1,1):
            x = [list(row) for row in fixed.positions]
            x[0][0] += sign*h
            values.append(p.evaluate_equilibrated(replace(fixed,positions=x)).energy)
        self.assertAlmostEqual(-(values[1]-values[0])/(2.*h),actual.forces[0][0],delta=3e-9)

    def test_disconnected_components_scaling_and_exact_saved_solution(self):
        p = model()
        s = State([17,31,41,53],[1.]*4,[(0.,0.,0.),(1.5,0.,0.),(7.,0.,0.),(8.5,0.,0.)],[(0.,0.,0.)]*4,types=[1,2,1,2])
        solution = p.solve(s)
        self.assertAlmostEqual(sum(solution.charges[:2]),0.,places=15)
        self.assertAlmostEqual(sum(solution.charges[2:]),0.,places=15)
        saved = replace(s,charges=solution.charges)
        self.assertEqual(p.solve(saved).iterations,0)
        self.assertEqual(p.solve(saved).charges,solution.charges)
        actual = evaluate(s,[p],virial=True)
        scaled = evaluate(s,[replace(p,energy_scale=.2)],virial=True)
        self.assertEqual(scaled.charges,actual.charges)
        self.assertAlmostEqual(scaled.energy,.2*actual.energy,places=15)
        for a,b in zip(scaled.forces,actual.forces):
            for x,y in zip(a,b):
                self.assertAlmostEqual(x,.2*y,places=15)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)

    def test_stability_failures_companions_and_readable_errors(self):
        for options in (dict(bond_softness=-1.),dict(coupling=-1.),dict(tolerance=0.),dict(max_iterations=True),
                        dict(taper_start=8.),dict(taper_start=-1.),dict(coefficients=()),
                        dict(coefficients=((1,1.,0.,1.,4.),)),dict(coefficients=((1,1.,2.,0.,4.),))):
            with self.assertRaises(ValueError):
                replace(model(),**options)
        s = State([1,7],[1.,1.],[(0.,0.,0.),(1.5,0.,0.)],[(0.,0.,0.)]*2,types=[1,2])
        unstable = ACKS2(((1,0.,.01,1.,4.),(2,0.,.01,1.,4.)),500.,cutoff=8.)
        with self.assertRaisesRegex(ValueError,'stable'):
            unstable.solve(s)
        with self.assertRaisesRegex(ValueError,'converge'):
            model(max_iterations=1).solve(cluster())
        with self.assertRaisesRegex(ValueError,'zero'):
            model().evaluate_equilibrated(replace(s,charges=[.1,.2]))
        with self.assertRaisesRegex(ValueError,'missing'):
            model().solve(replace(s,types=[1,99]))
        with self.assertRaisesRegex(ValueError,'charge-dependent'):
            evaluate(s,[model(),Coulomb()])
        self.assertEqual(replace(model(),bond_softness=0.).equilibrate(s),(0.,0.))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'acks2'
            for text in ('','500\n1 2 3\n','bad\n1 2 3 4 5\n'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    ACKS2.from_file(path)
            p = model()
            path.write_text('500 ! bond softness\n1 3D0 25 1 4\n2 7 28 1.2 4\n')
            self.assertEqual(ACKS2.from_file(path,cutoff=8.),p)


class ReactiveACKS2(TestCase):
    def test_complete_reactive_energy_and_force_derivatives(self):
        p,s,h = reactive(),water(),1e-5
        actual = evaluate(s,[p],virial=True)
        for i,axis in product(range(3),range(3)):
            energies = []
            for sign in (-2,-1,1,2):
                x = [list(row) for row in s.positions]
                x[i][axis] += sign*h
                energies.append(evaluate(replace(s,positions=x),[p]).energy)
            derivative = (energies[0]-8.*energies[1]+8.*energies[2]-energies[3])/(12.*h)
            self.assertAlmostEqual(-derivative,actual.forces[i][axis],delta=2e-7)
        for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            energies = []
            for sign in (-2,-1,1,2):
                x = [list(row) for row in s.positions]
                for row in x:
                    row[b] += sign*h*row[a]
                energies.append(evaluate(replace(s,positions=x),[p]).energy)
            derivative = (energies[0]-8.*energies[1]+8.*energies[2]-energies[3])/(12.*h)
            self.assertAlmostEqual(-derivative,actual.virial[index],delta=5e-7)
        components = p.energy_components(s)
        self.assertLess(components['acks2_kinetic'],0.)
        self.assertGreater(components['acks2_coupling'],0.)
        self.assertAlmostEqual(components['acks2_coupling'],-2.*components['acks2_kinetic'],places=11)
        self.assertAlmostEqual(sum(components.values()),actual.energy,places=11)
        saved = replace(s,charges=actual.charges)
        self.assertEqual(p.solve(saved).iterations,0)
        self.assertEqual(evaluate(saved,[replace(p,equilibrate_charges=False)],virial=True),actual)
        relaxed = minimize(s,[p],MinimizationSettings(maxiter=5))
        self.assertLess(relaxed.evaluation.energy,actual.energy)

    def test_neutral_components_null_types_and_force_field_validation(self):
        p,s = reactive(),water()
        for options in (dict(charge_method='bad'),dict(total_charge=1.),dict(parameters=tuple(-1. if i == 34 else x for i,x in enumerate(p.parameters)))):
            with self.assertRaises(ValueError):
                replace(p,**options)
        excluded = replace(p,type_elements=((1,'O'),(2,'H'),(3,None)))
        extended = State([17,23,41,79],[16.,1.,1.,1.],list(s.positions)+[s.positions[0]],[(0.,0.,0.)]*4,s.cell,
                         types=[1,2,2,3],charges=[0.,0.,0.,2.3])
        actual,expected = evaluate(extended,[excluded]),evaluate(s,[p])
        self.assertEqual(actual.charges[-1],2.3)
        self.assertEqual(actual.energy,expected.energy)
        self.assertEqual(actual.forces[:3],expected.forces)
        self.assertEqual(actual.forces[-1],(0.,0.,0.))


@skipUnless(np is not None,'requires arrays extra')
class MatrixAndRuns(TestCase):
    def test_independent_augmented_charge_and_potential_solve(self):
        p,s = model(),cluster()
        n = len(s.ids)
        matrix = np.zeros((2*n+2,2*n+2))
        rhs = np.zeros(2*n+2)
        rows = {row[0]:row[1:] for row in p.coefficients}
        for i,label in enumerate(s.types):
            chi,eta,_,_ = rows[label]
            matrix[i,i],rhs[i] = eta,-chi
            matrix[i,n+i] = matrix[n+i,i] = 1.
            matrix[n+i,2*n] = matrix[2*n,n+i] = 1.
            matrix[i,2*n+1] = matrix[2*n+1,i] = 1.
        for i in range(n):
            for j in range(i):
                r = sqrt(sum((a-b)**2 for a,b in zip(s.positions[i],s.positions[j])))
                a,b = rows[s.types[i]],rows[s.types[j]]
                t = r/p.cutoff
                taper = 1.-35.*t**4+84.*t**5-70.*t**6+20.*t**7
                kernel = 14.4*taper/(r**3+(a[2]*b[2])**-1.5)**(1./3.)
                matrix[i,j] = matrix[j,i] = kernel
                t = r/(.5*(a[3]+b[3]))
                weight = 500.*t**3*(1.-t)**6 if t < 1. else 0.
                matrix[n+i,n+j] = matrix[n+j,n+i] = weight
                matrix[n+i,n+i] -= weight
                matrix[n+j,n+j] -= weight
        expected = np.linalg.solve(matrix,rhs)
        actual = p.solve(s)
        np.testing.assert_allclose(actual.charges,expected[:n],rtol=0.,atol=2e-13)
        np.testing.assert_allclose(actual.potentials,expected[n:2*n],rtol=0.,atol=2e-13)

    def test_scalar_arrays_every_ensemble_and_checkpoint(self):
        from matterweave import NoseHoover
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.npt import IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
        controls = [{},dict(nvt=NoseHoover(.1,.3))]+[dict(npt=cls(.1,.00002,.3,2.)) for cls in
                   (IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)]
        for s,p in ((cluster(),model()),(water(),reactive())):
            for options in controls:
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    potentials=[p],dt=.00001,steps=6,pressure=True,**options))
                if not options:
                    for (current,result),frame in zip(velocity_verlet(s,[p],.00001,6,virial=True),frames):
                        np.testing.assert_allclose(current.positions,frame.positions,rtol=0.,atol=2e-15)
                        np.testing.assert_allclose(result.forces,frame.forces,rtol=0.,atol=2e-12)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'restart.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                        for name in ('positions','velocities','charges','forces'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_parameter_file_and_embedded_protocol(self):
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s,p = cluster(),model()
        data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,
                    box=s.cell.lengths,potentials=[dict(style='acks2',file='params',cutoff=8.)],dt=.00001,
                    stages=[dict(name='heat',steps=3,nvt=dict(temperature=.1,tdamp=.3)),dict(name='free',steps=4)])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parameters = root/'params'
            parameters.write_text('500\n1 3 25 1 4\n2 7 28 1.2 4\n')
            source,path = root/'run.json',root/'restart.npz'
            source.write_text(json.dumps(data))
            run = read_run(source)
            self.assertEqual(run.source_paths,(source.resolve(),parameters.resolve()))
            self.assertEqual(run.potentials[0],p)
            frames = list(run_protocol(run,pressure=True))
            save_checkpoint(path,frames[4])
            parameters.unlink()
            source.unlink()
            for a,b in zip(restart(path,steps=3,pressure=True),frames[4:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                np.testing.assert_array_equal(a.charges,b.charges)


if __name__ == '__main__':
    import unittest
    unittest.main()
