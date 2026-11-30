"""Complete nonlinear COMB charge energies and analytic mechanical derivatives."""

from dataclasses import replace
from itertools import product
import json
from math import exp,fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import COMB,Cell,Coulomb,State,evaluate
from matterweave.comb_parameters import FIELDS
from matterweave.native import potential_from_spec,potential_spec
from matterweave.nonlinear_charges import minimize_charges

try:
    import numpy as np
except ImportError:
    np = None


def records(**changes):
    base=dict(powerm=1,c=.3,d=1.,h=-.2,powern=1.,beta=.2,lam21=1.,lam22=1.,bigb1=.6,bigb2=.6,
        bigr=2.7,bigd=.2,lam11=2.,lam12=2.,biga1=1.3,biga2=1.3,plp1=.1,plp3=.05,plp6=.03,
        a123=110.,aconf=.2,addrep=.1,romigb=1.,romigc=1.,romigd=1.,romiga=1.,
        QL1=-4.,QU1=4.,DL1=.8,DU1=-.8,QL2=-4.,QU2=4.,DL2=.8,DU2=-.8,
        chi=.4,dj=4.,dk=.1,dl=.04,dm=.002,esm1=1.,cmn1=.02,cml1=.02,cmn2=.01,cml2=.01,coulcut=6.,hfocor=0.)
    rows=[]
    for a,b,c in product(('X','Y'),repeat=3):
        p=dict(base,chi=.4 if a=='X' else .9,esm1=1. if a=='X' else 1.3,
            cmn1=.02 if a=='X' else .03,cml1=.02 if b=='X' else .03)
        p.update(changes)
        rows.append((a,b,c,*tuple(p[name] for name in FIELDS)))
    return tuple(rows)


def model(**options):
    return COMB(records(),((1,'X'),(2,'Y')),coupling=.7,**options)


def system():
    return State((0,1,2),(1.,2.,1.),((1.,2.,3.),(2.4,2.2,3.1),(3.5,3.4,3.3)),
        ((.03,-.02,.01),(-.02,.01,-.03),(.01,.02,.03)),Cell((16.,17.,18.),(.4,-.3,.2)),
        types=(1,2,1),charges=(.1,-.2,.1))


class NonlinearCOMB(TestCase):
    def test_analytic_nonlinear_charge_minimum_and_unstable_stationary_point(self):
        def objective(q):
            a,b=q
            energy=-.348*a+.348*b+a*a+b*b+.25*(a**4+b**4)+.3*a*b
            return energy,(-.348+2*a+a**3+.3*b,.348+2*b+b**3+.3*a)
        solution=minimize_charges(objective,(3.,-3.),(0,1),0.,1e-12,200)
        self.assertAlmostEqual(solution.charges[0],.2,delta=2e-13)
        self.assertAlmostEqual(solution.charges[1],-.2,delta=2e-13)
        self.assertAlmostEqual(objective(solution.charges)[0],-.0704,delta=2e-15)
        self.assertLess(solution.residual,1e-12)
        def small_objective(q):
            energy,gradient=objective(q)
            return 1e-20*energy,tuple(1e-20*x for x in gradient)
        scaled=minimize_charges(small_objective,(3.,-3.),(0,1),0.,1e-32,200)
        self.assertAlmostEqual(scaled.charges[0],.2,delta=2e-13)
        with self.assertRaisesRegex(ValueError,'stable minimum'):
            minimize_charges(lambda q:(-sum(x*x for x in q),tuple(-2*x for x in q)),(0.,0.),(0,1),0.,1e-10,200)
        r=records(biga1=0.,biga2=0.,bigb1=0.,bigb2=0.,beta=0.,plp1=0.,plp3=0.,plp6=0.,aconf=0.,
            addrep=0.,dj=1.,dk=0.,dl=.25,dm=0.,cmn1=0.,cml1=0.,cmn2=0.,cml2=0.)
        r=tuple(tuple(list(row[:3])+[0. if row[0]=='X' and name=='chi' else .816 if name=='chi' else x
            for name,x in zip(FIELDS,row[3:])]) for row in r)
        p=COMB(r,((1,'X'),(2,'Y')),coupling=0.,tolerance=1e-12)
        s=State((0,1),(1.,1.),((0.,)*3,(1.4,0.,0.)),((0.,)*3,)*2,types=(1,2))
        actual=evaluate(s,[p])
        self.assertAlmostEqual(actual.charges[0],.2,delta=2e-13)
        self.assertAlmostEqual(actual.energy,-.0824,delta=2e-15)
        self.assertEqual(actual.forces,((0.,)*3,)*2)

    def test_fixed_and_relaxed_cartesian_charge_and_cell_gradients(self):
        s=system();h=1e-6
        for relaxed,mode,hfo in ((False,'energy_shift',0.),(True,'energy_shift',0.),
                (True,'force_shift',0.),(False,'force_shift',.3)):
            p=replace(model(equilibrate_charges=relaxed,coulomb_mode=mode,field=(.01,-.02,.03)),
                records=records(hfocor=hfo))
            actual=evaluate(s,[p],virial=True)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            for i,axis in product(range(3),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(values[1]-values[0])/(2*h),delta=2e-8)
            work=actual.virial+actual.virial_lower
            for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
                values=[]
                for sign in (-1,1):
                    x=[tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row)) for row in s.positions]
                    values.append(evaluate(replace(s,positions=x,cell=None),[p]).energy)
                self.assertAlmostEqual(work[index],-(values[1]-values[0])/(2*h),delta=3e-8)
            frozen=replace(p,equilibrate_charges=False)
            gradient=frozen.charge_gradient(s,actual.charges)
            for i in range(3):
                values=[]
                for sign in (-1,1):
                    q=list(actual.charges);q[i]+=sign*h
                    values.append(evaluate(replace(s,charges=q),[frozen]).energy)
                self.assertAlmostEqual(gradient[i],(values[1]-values[0])/(2*h),delta=2e-8)
            if relaxed:self.assertLess(max(gradient)-min(gradient),2*p.tolerance)

    def test_overcoordination_plateau_has_zero_force(self):
        r=records(biga1=0.,biga2=0.,bigb1=0.,bigb2=0.,beta=0.,plp1=0.,plp3=0.,plp6=0.,aconf=0.,
            addrep=0.,hfocor=.3)
        p=COMB(r,((1,'X'),),coupling=0.,equilibrate_charges=False)
        x=((0.,)*3,)+tuple(tuple(1.1*s for s in signs) for signs in product((-1,1),repeat=3))
        s=State(tuple(range(9)),(1.,)*9,x,((0.,)*3,)*9)
        result=evaluate(s,[p],virial=True)
        self.assertAlmostEqual(result.energy,8*.3/(1+exp(.1)),delta=2e-15)
        self.assertEqual(result.forces,((0.,)*3,)*9)
        self.assertEqual(result.virial,(0.,)*6)

    def test_fixed_groups_ignored_types_field_and_cache_independence(self):
        s=system();p=model(particles=(0,1),total_charge=.2,field=(.01,-.02,.03))
        mapping=p.type_elements+((3,None),)
        p=replace(p,type_elements=mapping)
        s=State((0,1,2,3),(1.,)*4,s.positions+(s.positions[0],),((0.,)*3,)*4,s.cell,
            types=(1,2,1,3),charges=(0.,0.,-.1,.7))
        first=p.solve(s)
        self.assertAlmostEqual(fsum(first.charges[:2]),.2,delta=1e-16)
        self.assertEqual(first.charges[2:],(-.1,.7))
        self.assertEqual(p.solve(replace(s,charges=(3.,-4.,-.1,.7))),first)
        self.assertEqual(replace(p).solve(s),first)
        reordered=replace(p,records=tuple(reversed(p.records)))
        self.assertEqual(evaluate(s,[reordered],virial=True),evaluate(s,[p],virial=True))
        self.assertEqual(replace(p,energy_scale=1e-20).solve(s),first)
        changed=p.solve(replace(s,charges=(0.,0.,-.2,.7)))
        self.assertNotEqual(changed.charges[:2],first.charges[:2])
        result=evaluate(s,[p])
        self.assertEqual(result.forces[-1],(0.,)*3)
        for axis in range(3):self.assertAlmostEqual(sum(f[axis] for f in result.forces),.1*p.field[axis],delta=3e-14)

    def test_invalid_coefficients_groups_and_companions(self):
        for params in (dict(records=records()[:-1]),dict(records=(records()[0],)*2),dict(type_elements=((1,'unknown'),)),
            dict(alpha=-1.),dict(coulomb_mode='none'),dict(reduced_elements=('unknown',)),dict(particles=(0,0)),dict(max_iterations=0)):
            with self.assertRaises(ValueError):replace(model(),**params)
        for changed in (dict(powern=0.),dict(powerm=2),dict(DU1=0.),dict(QL1=0.),dict(d=0.),dict(esm1=0.)):
            with self.assertRaises(ValueError):COMB(records(**changed),((1,'X'),(2,'Y')))
        with self.assertRaisesRegex(ValueError,'complete charge energy'):
            evaluate(system(),[model(),Coulomb()])
        with self.assertRaisesRegex(ValueError,'unknown IDs'):replace(model(),particles=(100,)).solve(system())
        with self.assertRaisesRegex(ValueError,'overlapping'):
            evaluate(replace(system(),positions=((0.,)*3,)*3),[model()])

    @skipUnless(np is not None,'requires arrays extra')
    def test_embedded_file_protocol_restart_after_deleting_originals(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        for mode in ('nvt','npt'):
            s=system()
            with TemporaryDirectory() as tmp:
                root=Path(tmp);forcefield=root/'field.comb';source=root/'run.json'
                forcefield.write_text('# Synthetic COMB coefficients\n'+'\n'.join(' '.join(map(str,row)) for row in records())+'\n')
                source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                    types=s.types,box=s.cell.lengths,dt=.0001,
                    potentials=[dict(style='comb',file=forcefield.name,type_elements=[[1,'X'],[2,'Y']],coupling=.7)],
                    stages=[dict(name='free',steps=3),dict(name='thermal',steps=3,**{mode:dict(temperature=.1,tdamp=.3,
                        **(dict(pressure=.001,pdamp=.7) if mode=='npt' else {}))})])))
                run=read_run(source);frames=list(run_protocol(run,pressure=True))
                checkpoint=root/'restart.npz';save_checkpoint(checkpoint,frames[2]);source.unlink();forcefield.unlink()
                for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','charges'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                    self.assertEqual(a.extended_energy,b.extended_energy)


if __name__=='__main__':
    import unittest
    unittest.main()
