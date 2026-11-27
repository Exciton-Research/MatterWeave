"""Small charged/dipolar cells, self torque, split invariance and mesh images."""

from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (PeriodicImages,Ewald,PPPM,DipoleCut,DipoleShiftedForce,DipoleEwald,
    State,Cell,evaluate)
from matterweave.native import potential_spec,potential_from_spec
from matterweave.rotation import multiply

try:
    import numpy as np
except ImportError:
    np = None


def polar(single=False):
    cell = Cell((1.2,1.4,1.7),(.3,.1,.2))
    return State((0,) if single else (0,1),(1.,) if single else (1.,2.),
        ((.2,.3,.4),) if single else ((.2,.3,.4),(.8,.9,1.)),
        ((.01,.02,.03),) if single else ((.01,.02,.03),(-.01,-.02,-.03)),cell,
        charges=(0.,) if single else (.2,-.2),semiaxes=((.1,.1,.1),) if single else ((.1,.1,.1),)*2)


class ElectrostaticImages(TestCase):
    def test_cscl_madelung_and_splitting_invariance_with_background(self):
        s = State((0,1),(1.,1.),((0.,0.,0.),(1.,1.,1.)),((0.,)*3,)*2,Cell((2.,)*3),charges=(1.,-1.))
        exact = -1.76267477307099/sqrt(3.)
        for alpha in (1.,1.5,2.):
            result = evaluate(s,[PeriodicImages(Ewald(cutoff=6.5/alpha,alpha=alpha,kmax=8))],virial=True)
            self.assertAlmostEqual(result.energy,exact,delta=3e-14)
            self.assertAlmostEqual(sum(result.virial[:3]),result.energy,delta=2e-13)
        # The neutralizing-background energy and virial remain primary-cell
        # terms while the real sum includes charged self images.
        s = replace(s,charges=(1.,-.3))
        values = [evaluate(s,[PeriodicImages(Ewald(cutoff=6.5/a,alpha=a,kmax=8,neutralizing_background=True))],virial=True)
                  for a in (1.,1.5,2.)]
        for r in values[1:]:
            self.assertAlmostEqual(r.energy,values[0].energy,delta=3e-14)
            for x,y in zip(r.virial,values[0].virial):
                self.assertAlmostEqual(x,y,delta=2e-13)

    def test_cubic_single_dipole_lorentz_energy(self):
        s = replace(polar(True),cell=Cell((1.2,)*3))
        expected = -2.*pi*(.2**2+.3**2+.4**2)/(3.*1.2**3)
        for a in (.8,1.3,1.8):
            p = PeriodicImages(DipoleEwald(6.5/a,((1,.2,-.3,.4),),alpha=a,kmax=7))
            r = evaluate(s,[p],virial=True)
            self.assertAlmostEqual(r.energy,expected,delta=2e-14)
            self.assertAlmostEqual(sum(r.virial[:3]),3.*r.energy,delta=1e-13)
            self.assertLess(max(abs(v) for row in r.forces+r.torques for v in row),1e-14)

    def test_self_image_torque_and_full_cell_work_derivatives(self):
        s = polar(True)
        moments = ((1,.2,-.3,.4),)
        for inner in (DipoleCut(3.5,moments),DipoleShiftedForce(3.5,moments),DipoleEwald(4.5,moments,alpha=1.3,kmax=5)):
            p = PeriodicImages(inner)
            r = evaluate(s,[p],virial=True)
            self.assertEqual(r.forces,((0.,)*3,))
            self.assertGreater(max(map(abs,r.torques[0])),.001)
            for axis in range(3):
                energies = []
                for sign in (-1,1):
                    rotation = (cos(1e-6/2),)+tuple(sign*sin(1e-6/2) if a == axis else 0. for a in range(3))
                    energies.append(evaluate(replace(s,quaternions=(multiply(rotation,s.quaternions[0]),)),[p]).energy)
                self.assertAlmostEqual(r.torques[0][axis],-(energies[1]-energies[0])/2e-6,delta=3e-9)
            # Every allowed upper-triangular deformation uses W_ba. The
            # self-image center force is zero but these moments are nonzero.
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    h = sign*1e-6
                    vectors = [tuple(v+h*row[b] if axis == a else v for axis,v in enumerate(row)) for row in s.cell.vectors]
                    cell = Cell((vectors[0][0],vectors[1][1],vectors[2][2]),(vectors[1][0],vectors[2][0],vectors[2][1]))
                    x = [tuple(v+h*row[b] if axis == a else v for axis,v in enumerate(row)) for row in s.positions]
                    energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                work = r.virial[k] if k < 3 else r.virial_lower[k-3]
                self.assertAlmostEqual(work,-(energies[1]-energies[0])/2e-6,delta=3e-9)

    def test_composed_charge_solver_and_serialization_restrictions(self):
        s = polar()
        inner = DipoleEwald(3.5,((1,.02,-.03,.04),),alpha=1.3,kmax=5)
        full = evaluate(s,[PeriodicImages(inner)],virial=True)
        split = evaluate(s,[PeriodicImages(replace(inner,include_charge_charge=False)),
            PeriodicImages(Ewald(cutoff=3.5,alpha=1.3,kmax=5))],virial=True)
        for name in ('energy','forces','torques','virial','virial_lower'):
            first,second = getattr(full,name),getattr(split,name)
            if name == 'energy':
                self.assertAlmostEqual(first,second,delta=2e-15)
            else:
                if name in ('forces','torques'):
                    first,second = sum(first,()),sum(second,())
                for x,y in zip(first,second):
                    self.assertAlmostEqual(x,y,delta=2e-15)
        p = PeriodicImages(inner)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with self.assertRaisesRegex(ValueError,'fully periodic'):
            evaluate(replace(s,cell=replace(s.cell,periodic=(True,True,False))),[p])


@skipUnless(np is not None,'requires arrays extra')
class MeshAndBodyImages(TestCase):
    def test_mesh_convergence_gradient_and_cache_isolation(self):
        s = replace(polar(),semiaxes=None,quaternions=None,angular_momenta=None)
        exact = evaluate(s,[PeriodicImages(Ewald(cutoff=3.5,alpha=1.3,kmax=6))],virial=True)
        errors = []
        for size in (12,24,32):
            p = PeriodicImages(PPPM(cutoff=3.5,alpha=1.3,mesh=(size,)*3,order=6))
            r = evaluate(s,[p],virial=True)
            errors.append(max(abs(r.energy-exact.energy),float(np.max(abs(np.asarray(r.forces)-exact.forces)))))
        self.assertLess(errors[-1],errors[0]/10.)
        self.assertLess(errors[-1],1e-7)
        pair = PPPM(cutoff=3.5,alpha=1.3,mesh=(24,)*3,order=6)
        evaluate(replace(s,cell=Cell((8.,)*3)),[pair])
        cache = pair._real_cache
        p = PeriodicImages(pair)
        r = evaluate(s,[p])
        self.assertIs(pair._real_cache,cache)
        for axis in range(3):
            energies = []
            for sign in (-1,1):
                x = [list(row) for row in s.positions]
                x[0][axis] += sign*1e-6
                energies.append(evaluate(replace(s,positions=x),[p]).energy)
            self.assertAlmostEqual(r.forces[0][axis],-(energies[1]-energies[0])/2e-6,delta=2e-9)

    def test_exact_longrange_and_polar_body_ensemble_restart(self):
        from matterweave import NoseHoover,AxisNPT,TriclinicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s = polar()
        for inner in (Ewald(cutoff=3.5,alpha=1.3,kmax=4),PPPM(cutoff=3.5,alpha=1.3,mesh=(16,)*3,order=6),
                      DipoleShiftedForce(3.5,((1,.02,-.03,.04),)),DipoleEwald(3.5,((1,.02,-.03,.04),),alpha=1.3,kmax=4)):
            finite = dict(semiaxes=s.semiaxes) if hasattr(inner,'dipoles') else {}
            for bath in ({},dict(nvt=NoseHoover(.02,.2)),
                         dict(npt=AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy')),
                         dict(npt=TriclinicNPT(.02,.001,.2,1.))):
                cell = Cell(s.cell.lengths) if isinstance(bath.get('npt'),AxisNPT) else s.cell
                frames = list(periodic_md(s.positions,s.velocities,cell,masses=s.masses,charges=s.charges,
                    potentials=[PeriodicImages(inner)],dt=.0001,steps=4,pressure=True,**finite,**bath))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'electrostatic-images.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=2,pressure=True),frames[2:]):
                        for key in ('positions','velocities','forces','quaternions','angular_momenta','torques','npt_rates'):
                            if getattr(a,key) is not None:
                                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
