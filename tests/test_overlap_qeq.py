"""Independent overlap-charge minima, conservative derivatives and restarts."""

from dataclasses import replace
from itertools import product
import json
from math import exp,fsum,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (QTPIE,RelativeQEq,ChargeEquilibration,Coulomb,Cell,State,evaluate,
                         velocity_verlet,minimize,MinimizationSettings)
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


def model(cls=QTPIE,**options):
    return cls(((1,3.,25.,1.,.224),(2,7.,28.,1.2,.5434)),cutoff=8.,**options)


def cluster():
    return State([7,19,41,79],[1.,2.,1.,2.],[(5.,5.,5.),(6.2,5.2,5.1),(5.3,6.5,5.7),(6.8,6.7,5.4)],
                 [(0.,.01,0.),(.01,0.,0.),(0.,0.,.01),(-.01,0.,0.)],Cell([26.]*3,[.2,-.1,.3]),types=[1,2,1,2])


def water():
    return State([17,23,41],[16.,1.,1.],[(6.,6.,6.),(6.96,6.,6.),(5.76,6.93,6.)],
                 [(0.,0.,0.)]*3,Cell([26.]*3),types=[1,2,2])


def reactive(mode='qtpie',**options):
    spec = json.loads((Path(__file__).with_name('fixtures')/'reaxff-acks2-water.json').read_text())
    spec.update(charge_method=mode,gaussian_exponents=((1,.224),(2,.5434)),**options)
    return potential_from_spec(spec)


def check_derivatives(test,state,term,atol):
    actual,h = evaluate(state,[term],virial=True),1e-5
    for i,a in product(range(len(state.ids)),range(3)):
        energies = []
        for sign in (-2,-1,1,2):
            x = [list(row) for row in state.positions]
            x[i][a] += sign*h
            energies.append(evaluate(replace(state,positions=x),[term]).energy)
        derivative = (energies[0]-8.*energies[1]+8.*energies[2]-energies[3])/(12.*h)
        test.assertAlmostEqual(-derivative,actual.forces[i][a],delta=atol)
    work = actual.virial+actual.virial_lower
    for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
        energies = []
        for sign in (-2,-1,1,2):
            x = [list(row) for row in state.positions]
            for row in x:
                row[b] += sign*h*row[a]
            energies.append(evaluate(replace(state,positions=x),[term]).energy)
        derivative = (energies[0]-8.*energies[1]+8.*energies[2]-energies[3])/(12.*h)
        test.assertAlmostEqual(-derivative,work[k],delta=atol*5.)
    for a in range(3):
        test.assertAlmostEqual(fsum(row[a] for row in actual.forces),0.,delta=atol)


class VariationalOverlap(TestCase):
    def test_analytic_dimer_minimum_force_and_dissociation(self):
        for cls,field in product((QTPIE,RelativeQEq),((0.,0.,0.),(.2,-.1,.05))):
            p = model(cls,field=field,field_scale=1.3)
            for r in (.5,1.,2.,4.,6.,9.):
                s = State([7,19],[1.,1.],[(0.,0.,0.),(r,0.,0.)],[(0.,0.,0.)]*2,types=[1,2])
                a,b = .224*3.571064831,.5434*3.571064831
                exponent = a*b/(a+b)
                overlap = (2.*sqrt(a*b)/(a+b))**1.5*exp(-exponent*r*r) if r < p.overlap_cutoff else 0.
                derivative = -2.*exponent*r*overlap
                field = p.field_scale*p.field[0]
                difference = (-4. if cls is QTPIE else 0.)+field*r
                effective = (0. if cls is QTPIE else -4.)+2.*difference*overlap/(1.+overlap)
                deffective = 2.*field*overlap/(1.+overlap)+2.*difference*derivative/(1.+overlap)**2
                if r < p.cutoff:
                    t = r/p.cutoff
                    taper = 1.-35.*t**4+84.*t**5-70.*t**6+20.*t**7
                    dtaper = -140.*t**3*(1.-t)**3/p.cutoff
                    shield = (r**3+1.2**-1.5)**(1./3.)
                    j = 14.4*taper/shield
                    dj = 14.4*(dtaper/shield-taper*r*r/shield**4)
                else:
                    j,dj = 0.,0.
                denominator = 53.-2.*j
                q = -effective/denominator
                energy = -.5*effective**2/denominator
                force = effective*deffective/denominator+effective**2*dj/denominator**2
                result = evaluate(s,[p],virial=True)
                self.assertAlmostEqual(result.charges[0],q,delta=2e-15)
                self.assertAlmostEqual(result.charges[1],-q,delta=2e-15)
                self.assertAlmostEqual(result.energy,energy,delta=2e-14)
                self.assertAlmostEqual(result.forces[1][0],force,delta=2e-14)

    def test_all_cartesian_and_nine_cell_derivatives(self):
        for cls in (QTPIE,RelativeQEq):
            p,s = model(cls,field=(.2,-.1,.05),total_charge=.3),cluster()
            check_derivatives(self,s,p,2e-9)
            result = evaluate(s,[p],virial=True)
            self.assertAlmostEqual(fsum(result.charges),.3,places=15)
            saved = replace(s,charges=result.charges)
            self.assertEqual(p.solve(saved).iterations,0)
            self.assertEqual(p.evaluate_equilibrated(saved,virial=True),result)
            scaled = evaluate(s,[replace(p,energy_scale=2.3)],virial=True)
            self.assertEqual(scaled.charges,result.charges)
            self.assertAlmostEqual(scaled.energy,2.3*result.energy,places=13)
            shifted = replace(s,positions=[tuple(a+b for a,b in zip(row,(1.2,-.8,.2))) for row in s.positions])
            self.assertAlmostEqual(evaluate(shifted,[p]).energy,result.energy,places=13)
            wrapped = [list(row) for row in s.positions]
            wrapped[0][0] += s.cell.lengths[0]
            self.assertAlmostEqual(evaluate(replace(s,positions=wrapped),[p]).energy,result.energy,places=13)

    def test_relative_zero_field_is_qeq_and_homonuclear_qtpie_is_neutral(self):
        p,s = model(RelativeQEq),cluster()
        qeq = ChargeEquilibration(tuple(row[:4] for row in p.coefficients),method='shielded',cutoff=8.,coupling=14.4)
        a,b = evaluate(s,[p],virial=True),evaluate(s,[qeq],virial=True)
        self.assertEqual(a.charges,b.charges)
        self.assertAlmostEqual(a.energy,b.energy,places=14)
        self.assertEqual(a.forces,b.forces)
        mono = replace(s,types=(1,)*4)
        result = evaluate(mono,[model()])
        self.assertEqual(result.charges,(0.,)*4)
        self.assertEqual(result.energy,0.)
        for companion in (Coulomb(8.),model(RelativeQEq)):
            with self.assertRaises(ValueError):
                evaluate(s,[model(),companion])

    def test_input_stability_convergence_and_file_validation(self):
        p,s = model(),cluster()
        for options in (dict(coefficients=()),dict(coefficients=((1,2.,3.,1.,0.),)),
                        dict(coefficients=p.coefficients+p.coefficients[:1]),dict(field=(0.,0.)),
                        dict(cutoff=-1.),dict(max_iterations=0),dict(coefficients=((1,2.,3.,1.,1e-320),))):
            with self.assertRaises(ValueError):
                replace(p,**options)
        with self.assertRaisesRegex(ValueError,'converge'):
            evaluate(s,[replace(p,max_iterations=1)])
        unstable = QTPIE(((1,3.,.1,1.,.3),),cutoff=8.)
        dimer = State([1,2],[1.,1.],[(0.,0.,0.),(.5,0.,0.)],[(0.,0.,0.)]*2,types=[1,1])
        with self.assertRaisesRegex(ValueError,'stable'):
            evaluate(dimer,[unstable])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            params,gauss = root/'params',root/'gauss'
            params.write_text('1 3 25 1\n2 7 28 1.2\n')
            gauss.write_text('1 .224D0 # O\n2 .5434 ! H\n')
            self.assertEqual(QTPIE.from_files(params,gauss,cutoff=8.),p)
            for text in ('1 .224\n','1 .224\n1 .5434\n','1 2 3\n','1 -1\n2 .5434\n'):
                gauss.write_text(text)
                with self.assertRaises(ValueError):
                    QTPIE.from_files(params,gauss)
        with self.assertRaises(ValueError):
            evaluate(replace(s,cell=Cell([10.]*3)),[p])

    def test_reactive_complete_energy_derivatives_minimization_and_null_types(self):
        for mode in ('qtpie','qeq_relative'):
            p,s = reactive(mode,field=(.03,-.02,.01)),water()
            check_derivatives(self,s,p,2e-7)
            actual = evaluate(s,[p],virial=True)
            self.assertAlmostEqual(fsum(p.energy_components(s).values()),actual.energy,places=11)
            self.assertEqual(p.solve(replace(s,charges=actual.charges)).iterations,0)
            fixed = replace(p,equilibrate_charges=False)
            self.assertEqual(evaluate(replace(s,charges=actual.charges),[fixed],virial=True),actual)
            relaxed = minimize(s,[p],MinimizationSettings(maxiter=3))
            self.assertLess(relaxed.evaluation.energy,actual.energy)
            excluded = replace(p,type_elements=((1,'O'),(2,'H'),(3,None)))
            expanded = State([17,23,41,79],[16.,1.,1.,1.],list(s.positions)+[s.positions[0]],[(0.,0.,0.)]*4,
                             s.cell,types=[1,2,2,3],charges=[0.,0.,0.,2.3])
            result = evaluate(expanded,[excluded])
            self.assertEqual(result.charges[-1],2.3)
            self.assertEqual(result.forces[:3],actual.forces)
            self.assertEqual(result.forces[-1],(0.,0.,0.))
            self.assertEqual(result.energy,actual.energy)
        for options in (dict(gaussian_exponents=()),dict(gaussian_exponents=((1,.2),(2,0.))),
                        dict(charge_method='qeq'),dict(charge_method='acks2')):
            with self.assertRaises(ValueError):
                replace(reactive(),**options)

    def test_energy_error_decreases_quadratically_with_timestep(self):
        s = cluster()
        p = model(field=(.1,-.05,.03))
        errors = []
        for dt in (.04,.02,.01):
            energies = []
            for current,result in velocity_verlet(s,[p],dt,round(.8/dt)):
                energies.append(result.energy+.5*fsum(m*fsum(v*v for v in row) for m,row in zip(current.masses,current.velocities)))
            errors.append(max(abs(e-energies[0]) for e in energies))
        self.assertGreater(errors[0]/errors[1],3.8)
        self.assertGreater(errors[1]/errors[2],3.8)


@skipUnless(np is not None,'requires arrays extra')
class OverlapArrays(TestCase):
    def test_reactive_gaussian_file_and_embedded_restart(self):
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        p,s = reactive(),water()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path,gauss,source = root/'ffield',root/'gauss',root/'run.json'
            lines = ['Reactive water',str(len(p.parameters))]+list(map(str,p.parameters))
            lines += [str(len(p.atom_parameters)),'atomic header 1','atomic header 2','atomic header 3']
            for row in p.atom_parameters:
                lines += [' '.join(map(str,row[:9]))]+[' '.join(map(str,row[i:i+8])) for i in (9,17,25)]
            lines += [str(len(p.bond_parameters)),'bond header']
            for row in p.bond_parameters:
                lines += [' '.join([str(int(x)) for x in row[:2]]+list(map(str,row[2:10]))),' '.join(map(str,row[10:]))]
            for rows,arity in ((p.off_diagonal,2),(p.angle_parameters,3),(p.torsion_parameters,4),(p.hydrogen_bond_parameters,3)):
                lines.append(str(len(rows)))
                lines += [' '.join([str(int(x)) for x in row[:arity]]+list(map(str,row[arity:]))) for row in rows]
            path.write_text('\n'.join(lines)+'\n')
            gauss.write_text('1 .224\n2 .5434\n')
            potential = dict(style='reaxff',file='ffield',charge_method='qtpie',gaussian_file='gauss',
                             type_elements=[[1,'O'],[2,'H']])
            data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,
                box=s.cell.lengths,potentials=[potential],dt=1e-5,
                stages=[dict(name='first',steps=3),dict(name='second',steps=3)])
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source)))
            checkpoint = root/'restart.npz'
            save_checkpoint(checkpoint,frames[2])
            for entry in (path,gauss,source):
                entry.unlink()
            for a,b in zip(restart(checkpoint,steps=None),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.charges,b.charges)
                np.testing.assert_array_equal(a.forces,b.forces)

    def test_independent_dense_augmented_solve(self):
        s = cluster()
        for cls in (QTPIE,RelativeQEq):
            p = model(cls,field=(.2,-.1,.05),total_charge=.2)
            rows = [p.coefficients[t-1] for t in s.types]
            n = len(rows)
            overlap,hessian = np.eye(n),np.diag([row[2] for row in rows])
            numerator = np.zeros(n)
            for i in range(n):
                for j in range(i):
                    delta = np.array(s.displacement(i,j))
                    r = np.linalg.norm(delta)
                    a,b = rows[i][4]*3.571064831,rows[j][4]*3.571064831
                    overlap[i,j] = overlap[j,i] = (2.*np.sqrt(a*b)/(a+b))**1.5*np.exp(-a*b/(a+b)*r*r)
                    t = r/p.cutoff
                    hessian[i,j] = hessian[j,i] = 14.4*(1.-35*t**4+84*t**5-70*t**6+20*t**7)/(r**3+(rows[i][3]*rows[j][3])**-1.5)**(1./3.)
            for i in range(n):
                for j in range(n):
                    delta = np.array(s.displacement(i,j))
                    numerator[i] += ((rows[i][1]-rows[j][1] if cls is QTPIE else 0.)-np.dot(p.field,delta))*overlap[i,j]
            effective = numerator/overlap.sum(axis=1)+(np.array([row[1] for row in rows]) if cls is RelativeQEq else 0.)
            matrix = np.zeros((n+1,n+1))
            matrix[:n,:n],matrix[:n,n],matrix[n,:n] = hessian,1.,1.
            expected = np.linalg.solve(matrix,np.append(-effective,.2))[:n]
            np.testing.assert_allclose(p.effective_electronegativities(s),effective,rtol=0.,atol=2e-15)
            np.testing.assert_allclose(p.solve(s).charges,expected,rtol=0.,atol=2e-14)

    def test_scalar_array_every_ensemble_and_exact_restart(self):
        from matterweave import NoseHoover
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.npt import IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
        controls = [{},dict(nvt=NoseHoover(.1,.3))]+[dict(npt=cls(.1,.00002,.3,2.)) for cls in
                   (IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)]
        models = [(cluster(),model(cls,field=(.1,-.05,.02))) for cls in (QTPIE,RelativeQEq)]
        models += [(water(),reactive(mode,field=(.03,-.02,.01))) for mode in ('qtpie','qeq_relative')]
        for s,p in models:
            for options in controls:
                cell = s.cell
                if type(options.get('npt')) in (IsotropicNPT,AnisotropicNPT):
                    cell = Cell(s.cell.lengths)
                frames = list(periodic_md(s.positions,s.velocities,cell,masses=s.masses,types=s.types,
                    charges=s.charges,potentials=[p],dt=1e-5,steps=5,pressure=True,**options))
                if not options:
                    for (current,result),frame in zip(velocity_verlet(s,[p],1e-5,5,virial=True),frames):
                        np.testing.assert_allclose(current.positions,frame.positions,rtol=0.,atol=2e-15)
                        np.testing.assert_allclose(result.forces,frame.forces,rtol=0.,atol=2e-12)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'restart.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=3,pressure=True),frames[2:]):
                        for name in ('positions','velocities','charges','forces'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_relative_file_loading_protocol_and_deleted_input_restart(self):
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s = cluster()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            params,gauss = root/'params',root/'gauss'
            params.write_text('1 3 25 1\n2 7 28 1.2\n')
            gauss.write_text('1 .224\n2 .5434\n')
            for style in ('qtpie','qeq_relative'):
                data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,
                    box=s.cell.lengths,potentials=[dict(style=style,file='params',gaussian_file='gauss',cutoff=8.,field=[.1,0.,0.])],
                    dt=1e-5,stages=[dict(name='heat',steps=3,nvt=dict(temperature=.1,tdamp=.3)),dict(name='free',steps=3)])
                source = root/'run.json'
                source.write_text(json.dumps(data))
                run = read_run(source)
                self.assertIn(gauss.resolve(),run.source_paths)
                frames = list(run_protocol(run))
                checkpoint = root/(style+'.npz')
                save_checkpoint(checkpoint,frames[2])
                source.unlink()
                for a,b in zip(restart(checkpoint,steps=None),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.charges,b.charges)
                term = run.potentials[0]
                self.assertEqual(potential_from_spec(potential_spec(term)),term)
            params.unlink()
            gauss.unlink()
            list(restart(checkpoint,steps=None))
