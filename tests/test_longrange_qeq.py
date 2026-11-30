"""Variational periodic charges, kernel derivatives and exact continuation."""

from dataclasses import replace
from itertools import product
import json
from math import fsum,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,Ewald,LongRangeQEq,PPPM,PeriodicImages,SpecialBonds,State,evaluate)
from matterweave.charge_response import ChargeResponse
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def system(slab=False):
    return State((0,1,2,3),(1.,2.,1.,2.),
        ((1.,1.3,.5),(2.1,1.8,1.2),(1.7,3.4,1.6),(4.,2.7,2.5)),
        ((.01,0.,0.),(-.01,.003,.002),(0.,-.01,.003),(.004,0.,-.01)),
        Cell((8.,9.,3. if slab else 10.),(.4,0.,0.) if slab else (.4,-.2,.3),
             (True,True,not slab)),types=(1,2,1,2))


def model(kernel=None,**params):
    return LongRangeQEq(((1,1.,10.),(2,2.,12.)),
                        kernel or Ewald(cutoff=3.5,alpha=.7,kmax=6),tolerance=1e-12,**params)


class PeriodicCharges(TestCase):
    def test_analytic_charge_crystal_and_saved_stationarity(self):
        s = State((0,1),(1.,1.),((0.,0.,0.),(1.,1.,1.)),((0.,0.,0.),)*2,
                  Cell((2.,)*3),types=(1,2))
        p = model(PeriodicImages(Ewald(cutoff=4.53,alpha=1.3,kmax=8)))
        q = 1./(22.-2*1.76267477307099/sqrt(3))
        solution = p.solve(s)
        self.assertAlmostEqual(solution.charges[0],q,delta=3e-16)
        self.assertAlmostEqual(solution.charges[1],-q,delta=3e-16)
        self.assertAlmostEqual(evaluate(s,[p]).energy,-q/2,delta=3e-16)
        saved = replace(s,charges=solution.charges)
        exact = p.solve(saved)
        self.assertEqual(exact.iterations,0)
        self.assertEqual(exact.charges,solution.charges)

    def test_electrostatic_response_is_symmetric_charge_energy_gradient(self):
        for slab in (False,True):
            s = replace(system(slab),charges=(.3,-.2,.1,.2))
            special = SpecialBonds(((0,1),(1,2)),(1.,)*3,(0.,.5,1.))
            p = Ewald(cutoff=3.5,alpha=.7,kmax=6,neutralizing_background=True,
                      special_bonds=special,slab_factor=3. if slab else None)
            response = ChargeResponse(s,p)
            phi = response(s.charges)
            r = evaluate(s,[p])
            self.assertAlmostEqual(r.energy,.5*fsum(q*v for q,v in zip(s.charges,phi)),delta=5e-16)
            for i in range(4):
                values = []
                for sign in (-1,1):
                    q = list(s.charges)
                    q[i] += sign*1e-5
                    values.append(evaluate(replace(s,charges=q),[p]).energy)
                self.assertAlmostEqual(phi[i],(values[1]-values[0])/2e-5,delta=2e-11)
            v,w = (.2,.3,-.1,-.4),(.4,-.2,.3,-.1)
            self.assertAlmostEqual(fsum(a*b for a,b in zip(v,response(w))),
                                   fsum(a*b for a,b in zip(w,response(v))),delta=5e-16)

    def test_variational_cartesian_and_cell_derivatives(self):
        for slab in (False,True):
            s,h = system(slab),1e-4
            p = model(Ewald(cutoff=3.5,alpha=.7,kmax=5,slab_factor=3. if slab else None))
            r = evaluate(s,[p],virial=True)
            self.assertAlmostEqual(fsum(r.charges),0.,delta=1e-16)
            for i,a in product(range(4),range(3)):
                values = []
                for sign in (-2,-1,1,2):
                    x = [list(row) for row in s.positions]
                    x[i][a] += sign*h
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                derivative = (values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
                self.assertAlmostEqual(r.forces[i][a],-derivative,delta=3e-11)
            components = ((0,0),(1,1),(2,2),(0,1)) if slab else ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))
            for k,(a,b) in enumerate(components):
                values = []
                for sign in (-2,-1,1,2):
                    x = [list(row) for row in s.positions]
                    vectors = [list(row) for row in s.cell.vectors]
                    for row in x+vectors:
                        row[a] += sign*h*row[b]
                    cell = Cell((vectors[0][0],vectors[1][1],vectors[2][2]),
                                (vectors[1][0],vectors[2][0],vectors[2][1]),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                derivative = (values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
                self.assertAlmostEqual(r.virial[k],-derivative,delta=3e-11)

    def test_selected_fixed_charges_background_stability_and_input(self):
        s = replace(system(),charges=(.1,-.1,.2,-.2))
        p = model(particles=(0,1),total_charge=0.)
        result = p.solve(s)
        self.assertEqual(result.charges[2:],s.charges[2:])
        self.assertAlmostEqual(fsum(result.charges[:2]),0.,delta=1e-16)
        self.assertLessEqual(result.residual,p.tolerance)
        with self.assertRaisesRegex(ValueError,'neutrality'):
            replace(p,total_charge=.2).solve(s)
        charged = replace(p,total_charge=.2,electrostatics=replace(p.electrostatics,neutralizing_background=True))
        self.assertAlmostEqual(fsum(charged.solve(s).charges),.2,delta=1e-16)
        # Equal chi and zero charges have zero residual even at a saddle.
        bad = LongRangeQEq(((1,0.,.01),(2,0.,.01)),p.electrostatics)
        with self.assertRaisesRegex(ValueError,'stable'):
            bad.solve(system())
        with self.assertRaisesRegex(ValueError,'charge-dependent'):
            evaluate(s,[p,p.electrostatics])
        with self.assertRaisesRegex(ValueError,'analytic'):
            model(PPPM(differentiation='ik'))
        with self.assertRaisesRegex(ValueError,'missing'):
            replace(p,coefficients=((1,1.,10.),)).solve(s)
        with self.assertRaisesRegex(ValueError,'unknown'):
            replace(p,particles=(101,)).solve(s)
        with self.assertRaisesRegex(ValueError,'did not converge'):
            replace(model(),max_iterations=1).solve(s)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(charged)))),charged)


@skipUnless(np is not None,'requires arrays extra')
class MeshCharges(TestCase):
    def test_mesh_response_and_charge_convergence(self):
        for slab in (False,True):
            s = replace(system(slab),charges=(.3,-.2,.1,.2))
            kernel = PPPM(cutoff=3.5,alpha=.7,mesh=(32,32,48),order=8,
                          neutralizing_background=True,slab_factor=3. if slab else None)
            response = ChargeResponse(s,kernel)
            phi = response(s.charges)
            self.assertAlmostEqual(evaluate(s,[kernel]).energy,.5*fsum(q*v for q,v in zip(s.charges,phi)),delta=5e-16)
            for i in range(4):
                values = []
                for sign in (-1,1):
                    q = list(s.charges)
                    q[i] += sign*1e-5
                    values.append(evaluate(replace(s,charges=q),[kernel]).energy)
                self.assertAlmostEqual(phi[i],(values[1]-values[0])/2e-5,delta=3e-11)
            a = evaluate(s,[model(kernel)],virial=True)
            direct = Ewald(cutoff=3.5,alpha=.7,kmax=14,neutralizing_background=True,slab_factor=kernel.slab_factor)
            b = evaluate(s,[model(direct)],virial=True)
            np.testing.assert_allclose(a.charges,b.charges,atol=3e-10,rtol=0.)
            np.testing.assert_allclose(a.forces,b.forces,atol=3e-9,rtol=0.)

    def test_protocol_checkpoint_native_exclusions_and_file_import(self):
        from matterweave import NoseHoover,AxisNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        for slab in (False,True):
            s = system(slab)
            s = replace(s,cell=Cell(s.cell.lengths,periodic=s.cell.periodic))
            for inner in (Ewald(cutoff=3.5,alpha=.7,kmax=4,slab_factor=3. if slab else None),
                          PPPM(cutoff=3.5,alpha=.7,mesh=(12,12,20),slab_factor=3. if slab else None)):
                p = model(inner)
                for bath in ({},dict(nvt=NoseHoover(.02,.2)),
                             dict(npt=AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy'))):
                    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                        charges=s.charges,potentials=[p],steps=5,dt=.0001,pressure=True,**bath))
                    with TemporaryDirectory() as tmp:
                        path = Path(tmp)/'qeq.npz'
                        save_checkpoint(path,frames[2])
                        actual = list(restart(path,steps=3,pressure=True))
                    self.assertEqual(len(actual),4)
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','charges'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)
            data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,charges=s.charges,box=s.cell.lengths,periodic=s.cell.periodic,dt=.0001,
                potentials=[dict(style='qeq_long_range',file='params.qeq',electrostatics=potential_spec(inner))],
                special_bonds=dict(bonds=[[0,1],[1,2]],coul=[0.,.5,1.]),
                stages=[dict(name='thermal',steps=3,nvt=dict(temperature=.02,tdamp=.2)),dict(name='free',steps=3)])
            with TemporaryDirectory() as tmp:
                source,params,path = Path(tmp)/'run.json',Path(tmp)/'params.qeq',Path(tmp)/'qeq.npz'
                params.write_text('1 1 10\n2 2 12\n')
                source.write_text(json.dumps(data))
                frames = list(run_protocol(read_run(source),pressure=True))
                save_checkpoint(path,frames[2])
                source.unlink()
                params.unlink()
                actual = list(restart(path,steps=None,pressure=True))
            self.assertEqual(len(actual),len(frames)-2)
            for a,b in zip(actual,frames[2:]):
                np.testing.assert_array_equal(a.charges,b.charges)
                np.testing.assert_array_equal(a.forces,b.forces)


if __name__ == '__main__':
    import unittest
    unittest.main()
