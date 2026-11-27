"""CTIP soft charge bounds, exact quadratic minima and conservative forces."""

from dataclasses import replace
from itertools import product
from math import erf,erfc,exp,fsum,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
import json

from matterweave import CTIP,State,Cell,Coulomb,evaluate,velocity_verlet,minimize,MinimizationSettings
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


COEFFICIENTS = ((1,-5.84,14.15739,.54929,0.,2.,100.),(2,0.,15.655862,1.428571,-2.,0.,100.))


def model(**options):
    return CTIP(COEFFICIENTS,cutoff=8.,**options)


def cluster():
    return State([7,19,41,79],[59.,16.,59.,16.],[(5.,5.,5.),(6.9,5.2,5.1),(5.3,7.2,5.7),(7.6,7.3,5.4)],
        [(0.,.01,0.),(.01,0.,0.),(0.,0.,.01),(-.01,0.,0.)],Cell([26.]*3),types=[1,2,1,2])


def independent_radial(gamma,alpha,r):
    radius = (r**3+gamma**-3)**(1./3.)
    value = erfc(alpha*r)/r+1./radius-1./r
    derivative = -erfc(alpha*r)/r**2-2*alpha/sqrt(pi)*exp(-(alpha*r)**2)/r-r*r/radius**4+1/r**2
    second = 2*erfc(alpha*r)/r**3+4*alpha/sqrt(pi)*exp(-(alpha*r)**2)/r**2+4*alpha**3/sqrt(pi)*exp(-(alpha*r)**2)-2/r**3-2*r/radius**4+4*r**4/radius**7
    return value,derivative,second


def independent_matrix(state,p):
    rows = {row[0]:row[1:] for row in p.coefficients}
    matrix = [[0.]*len(state.ids) for _ in state.ids]
    for i,label in enumerate(state.types):
        chi,eta,gamma,*_ = rows[label]
        g,dg,ddg = independent_radial(gamma,p.alpha,p.cutoff)
        matrix[i][i] = eta-p.coupling*(g-p.cutoff*dg+.5*p.cutoff**2*ddg+2*p.alpha/sqrt(pi))
        for j in range(i):
            r = sqrt(fsum(x*x for x in state.displacement(i,j)))
            gamma = sqrt(gamma*rows[state.types[j]][2])
            g,dg,ddg = independent_radial(gamma,p.alpha,p.cutoff)
            raw = independent_radial(gamma,p.alpha,r)[0]
            dr = r-p.cutoff
            matrix[i][j] = matrix[j][i] = p.coupling*(raw-g-dr*dg-.5*dr*dr*ddg) if r < p.cutoff else 0.
            gamma = rows[label][2]
    return matrix


class CTIPPhysics(TestCase):
    def test_analytic_dimer_soft_penalty_minimum(self):
        p = CTIP(((1,-10.,20.,.7,0.,.1,30.),(2,0.,22.,1.1,-.05,0.,40.)),cutoff=8.)
        s = State([7,19],[1.,1.],[(0.,0.,0.),(1.8,0.,0.)],[(0.,0.,0.)]*2,types=[1,2])
        h = independent_matrix(s,p)
        d = h[0][0]+h[1][1]-2*h[0][1]
        q = (10.+2*30*.1+2*40*.05)/(d+2*30+2*40)
        self.assertGreater(q,.1)
        expected_energy = -10*q+.5*d*q*q+30*(q-.1)**2+40*(-q+.05)**2
        for initial in ((0.,0.),(20.,-20.),(-3.,3.),(.1,-.1)):
            actual = evaluate(replace(s,charges=initial),[p])
            self.assertAlmostEqual(actual.charges[0],q,delta=3e-14)
            self.assertAlmostEqual(actual.charges[1],-q,delta=3e-14)
            self.assertAlmostEqual(actual.energy,expected_energy,delta=4e-14)
            self.assertLessEqual(p.solve(replace(s,charges=initial)).residual,p.tolerance)
        saved = replace(s,charges=actual.charges)
        self.assertEqual(p.solve(saved).iterations,0)
        self.assertEqual(p.solve(saved).cycles,0)

    def test_cartesian_and_six_strain_derivatives(self):
        s,h = cluster(),1e-5
        for p in (model(),replace(model(),coefficients=tuple(row[:4]+(low,high,15.) for row,low,high in
                    zip(COEFFICIENTS,(0.,-.08),(.1,0.))))):
            actual = evaluate(s,[p],virial=True)
            for i,a in product(range(4),range(3)):
                energies = []
                for sign in (-2,-1,1,2):
                    x = [list(row) for row in s.positions]
                    x[i][a] += sign*h
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                derivative = (energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
                self.assertAlmostEqual(-derivative,actual.forces[i][a],delta=3e-9)
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-2,-1,1,2):
                    x = [list(row) for row in s.positions]
                    for row in x:
                        row[b] += sign*h*row[a]
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                derivative = (energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
                self.assertAlmostEqual(-derivative,actual.virial[k],delta=1e-8)
            for a in range(3):
                self.assertAlmostEqual(fsum(row[a] for row in actual.forces),0.,places=14)

    def test_fixed_selected_charges_scaling_minimization_and_smooth_cutoff(self):
        s = replace(cluster(),charges=(0.,0.,.3,-.1))
        p = model(particles=(7,19),total_charge=.2)
        result = evaluate(s,[p],virial=True)
        self.assertEqual(result.charges[2:],(.3,-.1))
        self.assertAlmostEqual(fsum(result.charges[:2]),.2,places=15)
        self.assertLess(minimize(s,[p],MinimizationSettings(maxiter=3)).evaluation.energy,result.energy)
        scaled = evaluate(s,[replace(p,energy_scale=2.3)])
        self.assertEqual(scaled.charges,result.charges)
        self.assertAlmostEqual(scaled.energy,2.3*result.energy,places=13)
        self.assertEqual(evaluate(replace(s,charges=result.charges),[replace(p,equilibrate_charges=False)],virial=True),result)
        for gap in (1e-3,1e-5,1e-7):
            a,b = 7.999999999-gap,7.999999999+gap
            first = State([1,2],[1.,1.],[(0.,0.,0.),(a,0.,0.)],[(0.,0.,0.)]*2,types=[1,2],charges=[.3,-.3])
            last = replace(first,positions=[(0.,0.,0.),(b,0.,0.)])
            fixed = model(equilibrate_charges=False)
            self.assertLess(abs(evaluate(first,[fixed]).energy-evaluate(last,[fixed]).energy),max(1e-13,gap**3))
            self.assertLess(abs(evaluate(first,[fixed]).forces[0][0]),max(1e-13,gap**2))

    def test_errors_stability_and_convergence(self):
        p,s = model(),cluster()
        for options in (dict(coefficients=()),dict(alpha=-1.),dict(max_cycles=0),dict(max_iterations=0),
                        dict(coefficients=((1,0.,10.,1.,1.,0.,10.),)),dict(coefficients=((1,0.,10.,1.,0.,1.,-1.),))):
            with self.assertRaises(ValueError):
                replace(p,**options)
        with self.assertRaises(ValueError):
            evaluate(s,[replace(p,particles=(7,999))])
        with self.assertRaises(ValueError):
            evaluate(s,[p,Coulomb(8.)])
        with self.assertRaisesRegex(ValueError,'converge'):
            evaluate(s,[replace(p,max_iterations=1)])
        unstable = CTIP(((1,0.,10.,10.,-2.,2.,100.),),cutoff=8.)
        dimer = State([1,2],[1.,1.],[(0.,0.,0.),(.1,0.,0.)],[(0.,0.,0.)]*2,types=[1,1])
        with self.assertRaisesRegex(ValueError,'stable'):
            evaluate(dimer,[unstable])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'NiO'
            path.write_text('Ni -5.84 14.15739 .54929 0 0 0 2 100\nO 0 15.655862 1.428571 0 0 -2 0 100\n')
            self.assertEqual(CTIP.from_file(path,cutoff=8.),p)
            self.assertEqual(potential_from_spec(potential_spec(p)),p)


@skipUnless(np is not None,'requires arrays extra')
class CTIPArrays(TestCase):
    def test_independent_exhaustive_piecewise_quadratic_solution(self):
        s = cluster()
        coefficients = ((1,-5.,20.,.7,0.,.1,30.),(2,3.,22.,1.1,-.05,0.,40.),
                        (3,-2.,21.,.8,-.1,.2,20.),(4,1.,23.,1.2,-.1,.1,10.))
        p = CTIP(coefficients,cutoff=8.,total_charge=.2)
        s = replace(s,types=[1,2,3,4],charges=[-3.,2.,-1.,2.2])
        base = np.array(independent_matrix(s,p))
        solutions = []
        for regions in product((-1,0,1),repeat=4):
            matrix,rhs = np.zeros((5,5)),np.zeros(5)
            matrix[:4,:4],matrix[:4,4],matrix[4,:4] = base,1.,1.
            rhs[:4],rhs[4] = -np.array([row[1] for row in coefficients]),.2
            for i,(region,row) in enumerate(zip(regions,coefficients)):
                if region:
                    bound = row[4] if region < 0 else row[5]
                    matrix[i,i] += 2*row[6]
                    rhs[i] += 2*row[6]*bound
            q = np.linalg.solve(matrix,rhs)[:4]
            if all((q[i] < row[4]+1e-14 if region < 0 else q[i] > row[5]-1e-14 if region > 0 else row[4]-1e-14 <= q[i] <= row[5]+1e-14)
                   for i,(region,row) in enumerate(zip(regions,coefficients))):
                solutions.append(q)
        self.assertEqual(len(solutions),1)
        solution = p.solve(s)
        self.assertGreater(solution.cycles,1)
        np.testing.assert_allclose(solution.charges,solutions[0],rtol=0.,atol=4e-14)
        with self.assertRaisesRegex(ValueError,'charge cycles'):
            replace(p,max_cycles=1).solve(s)

    def test_scalar_arrays_all_ensembles_and_checkpoint(self):
        from matterweave import NoseHoover
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.npt import IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
        s = cluster()
        controls = [{},dict(nvt=NoseHoover(.1,.3))]+[dict(npt=cls(.1,.00002,.3,2.)) for cls in
                   (IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)]
        p = model()
        for bath in controls:
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                potentials=[p],dt=1e-4,steps=5,pressure=True,**bath))
            if not bath:
                for (current,result),frame in zip(velocity_verlet(s,[p],1e-4,5,virial=True),frames):
                    np.testing.assert_allclose(current.positions,frame.positions,rtol=0.,atol=2e-15)
                    np.testing.assert_allclose(result.forces,frame.forces,rtol=0.,atol=5e-13)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=3,pressure=True),frames[2:]):
                    for name in ('positions','velocities','charges','forces','npt_rates'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                    self.assertEqual(a.extended_energy,b.extended_energy)

    def test_file_protocol_after_deletion(self):
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s = cluster()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            field,source,checkpoint = root/'NiO',root/'run.json',root/'restart.npz'
            field.write_text('Ni -5.84 14.15739 .54929 0 0 0 2 100\nO 0 15.655862 1.428571 0 0 -2 0 100\n')
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,box=s.cell.lengths,potentials=[dict(style='ctip',file='NiO',cutoff=8.)],dt=1e-4,
                stages=[dict(name='heat',steps=3,nvt=dict(temperature=.1,tdamp=.3)),dict(name='free',steps=3)])))
            frames = list(run_protocol(read_run(source)))
            save_checkpoint(checkpoint,frames[2])
            field.unlink()
            source.unlink()
            for a,b in zip(restart(checkpoint,steps=None),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.charges,b.charges)
                np.testing.assert_array_equal(a.forces,b.forces)
