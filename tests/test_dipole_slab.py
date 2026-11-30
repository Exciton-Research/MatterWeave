"""Neutral charge/dipole slabs: analytic fields, work and exact body restart."""

from dataclasses import replace
from itertools import product
import json
from math import cos,fsum,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,DipoleEwald,DipolePPPM,Ewald,PeriodicImages,State,evaluate)
from matterweave.rotation import multiply

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State((0,1),(1.,2.),((1.,1.,1.),(3.1,1.6,1.4)),((.01,0.,0.),(-.01,.003,.002)),
                 Cell((8.,9.,4.),(.4,0.,0.),(True,True,False)),types=(1,2),charges=(.4,-.4),
                 semiaxes=((.5,.8,1.1),(.7,.6,.9)),quaternions=((.9,.2,.3,.1),(.8,-.1,.2,.3)),
                 angular_momenta=((.01,.02,.03),(-.01,.03,.01)))


def model(**options):
    return DipoleEwald(3.5,((1,.2,.3,.4),(2,.3,-.1,.2)),alpha=.7,kmax=8,slab_factor=3.,**options)


class SlabMultipoles(TestCase):
    def test_independent_neutral_correction_energy_force_torque_and_work(self):
        s = system()
        for inc in (True,False):
            p = model(include_charge_charge=inc,dielectric=2.)
            padded = replace(s,cell=Cell((8.,9.,12.),s.cell.tilts))
            base = evaluate(padded,[replace(p,slab_factor=None)],virial=True)
            r = evaluate(s,[p],virial=True)
            moments = p.space_dipoles(s)
            mq = fsum(q*x[2] for q,x in zip(s.charges,s.positions))
            polar = tuple(fsum(mu[a] for mu in moments) for a in range(3))
            total = mq+polar[2]
            c = 2*pi/(s.cell.volume*p.slab_factor*p.dielectric)
            energy = c*((mq+polar[2])**2-(0. if inc else mq**2))
            self.assertAlmostEqual(r.energy-base.energy,energy,delta=3e-16)
            f = total if inc else polar[2]
            for i in range(2):
                self.assertAlmostEqual(r.forces[i][2]-base.forces[i][2],-2*c*s.charges[i]*f,delta=3e-16)
                expected = (-2*c*total*moments[i][1],2*c*total*moments[i][0],0.)
                for a in range(3):
                    self.assertAlmostEqual(r.torques[i][a]-base.torques[i][a],expected[a],delta=3e-16)
            work = (energy,energy,energy-2*c*mq*f,0.,2*c*total*polar[0],2*c*total*polar[1])
            for a,b,v in zip(r.virial,base.virial,work):
                self.assertAlmostEqual(a-b,v,delta=3e-16)
            self.assertEqual(r.virial_lower,base.virial_lower)

    def test_cartesian_torque_and_allowed_cell_derivatives(self):
        s,h = system(),1e-5
        for inc in (True,False):
            p = model(include_charge_charge=inc)
            r = evaluate(s,[p],virial=True)
            for i,axis in product(range(2),range(3)):
                values,turns = [],[]
                for sign in (-1,1):
                    x = [list(row) for row in s.positions]
                    x[i][axis] += sign*h
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                    turn = (cos(h/2),)+tuple(sign*sin(h/2) if a == axis else 0. for a in range(3))
                    q = list(s.quaternions)
                    q[i] = multiply(turn,q[i])
                    turns.append(evaluate(replace(s,quaternions=q),[p]).energy)
                self.assertAlmostEqual(r.forces[i][axis],-(values[1]-values[0])/(2*h),delta=3e-11)
                self.assertAlmostEqual(r.torques[i][axis],-(turns[1]-turns[0])/(2*h),delta=3e-11)
            for a,b in ((0,0),(1,1),(2,2),(1,0)):
                values = []
                strain_step = 1e-4
                for sign in (-2,-1,1,2):
                    rows = [list(row) for row in s.cell.vectors]
                    x = [list(row) for row in s.positions]
                    for row in rows+x:
                        row[b] += sign*strain_step*row[a]
                    cell = Cell(tuple(rows[i][i] for i in range(3)),(rows[1][0],0.,0.),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                work = r.virial[a] if a == b else r.virial_lower[0]
                derivative = (values[0]-8*values[1]+8*values[2]-values[3])/(12*strain_step)
                self.assertAlmostEqual(work,-derivative,delta=3e-11)

    def test_composition_charge_limit_translations_and_geometry(self):
        s,p = system(),model()
        full = evaluate(s,[p],virial=True)
        q = Ewald(p.cutoff,p.alpha,p.kmax,slab_factor=p.slab_factor)
        composed = evaluate(s,[replace(p,include_charge_charge=False),q],virial=True)
        self.assertAlmostEqual(full.energy,composed.energy,delta=3e-16)
        for name in ('forces','torques','virial','virial_lower'):
            a,b = getattr(full,name),getattr(composed,name)
            if name in ('forces','torques'):
                a,b = sum(a,()),sum(b,())
            for x,y in zip(a,b):
                self.assertAlmostEqual(x,y,delta=1e-15)
        zero = replace(p,dipoles=((1,0.,0.,0.),(2,0.,0.,0.)))
        self.assertAlmostEqual(evaluate(s,[zero]).energy,evaluate(s,[q]).energy,delta=3e-16)
        moved = replace(s,positions=[(x+.4,y-.2,z+.1) for x,y,z in s.positions])
        self.assertAlmostEqual(evaluate(moved,[p]).energy,full.energy,delta=3e-16)
        with self.assertRaisesRegex(ValueError,'neutrality'):
            evaluate(replace(s,charges=(.4,.2)),[p])
        with self.assertRaisesRegex(ValueError,'only xy tilt'):
            evaluate(replace(s,cell=replace(s.cell,tilts=(0.,.1,0.))),[p])
        with self.assertRaisesRegex(ValueError,'PeriodicImages'):
            PeriodicImages(p)
        # Antisymmetric slab work includes its field torque contribution.
        for axis,upper,lower,sign in ((0,5,2,1.),(1,4,1,-1.),(2,3,0,1.)):
            self.assertAlmostEqual(sign*(full.virial[upper]-full.virial_lower[lower])+
                                   sum(t[axis] for t in full.torques),0.,delta=1e-15)


@skipUnless(np is not None,'requires arrays extra')
class SlabBodyRuns(TestCase):
    def test_fft_convergence_and_body_ensembles_continuation(self):
        from matterweave import NoseHoover,Langevin,AxisNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        s,p = system(),replace(model(),kmax=14)
        direct = evaluate(s,[p],virial=True)
        mesh = DipolePPPM(p.cutoff,p.dipoles,alpha=p.alpha,slab_factor=3.,mesh=(40,40,56),order=8)
        for mode in ('analytic','ik'):
            r = evaluate(s,[replace(mesh,differentiation=mode)],virial=True)
            self.assertAlmostEqual(r.energy,direct.energy,delta=3e-9)
            for name in ('forces','torques','virial','virial_lower'):
                np.testing.assert_allclose(getattr(r,name),getattr(direct,name),atol=3e-8,rtol=0.)
        s = replace(s,cell=Cell(s.cell.lengths,periodic=s.cell.periodic))
        for p in (replace(p,kmax=4),replace(mesh,mesh=(12,12,20),order=6)):
            for bath in ({},dict(nvt=NoseHoover(.02,.2)),dict(thermostat=Langevin(.02,.2,17,angmom=1.)),
                         dict(npt=AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy'))):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[p],dt=.0001,steps=5,pressure=True,**bath))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'slab.npz'
                    save_checkpoint(path,frames[2])
                    actual = list(restart(path,steps=3,pressure=True))
                self.assertEqual(len(actual),4)
                for a,b in zip(actual,frames[2:]):
                    for name in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.extended_energy,b.extended_energy)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                    self.assertEqual(a.settings.box[2],4.)


if __name__ == '__main__':
    import unittest
    unittest.main()
