"""Charged multipole slabs from independent finite charge representations."""

from dataclasses import replace
from itertools import product
from math import cos,fsum,sin,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,DipoleEwald,DipolePPPM,Ewald,State,evaluate
from matterweave.electrostatics import _ewald_geometry,_slab_correction
from matterweave.rotation import multiply

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State((0,1),(1.,2.),((1.,1.,1.),(3.1,1.6,1.4)),((.01,0.,0.),(-.01,.003,.002)),
        Cell((8.,9.,4.),(.4,0.,0.),(True,True,False)),types=(1,2),charges=(.4,.2),
        semiaxes=((.5,.8,1.1),(.7,.6,.9)),quaternions=((.9,.2,.3,.1),(.8,-.1,.2,.3)),
        angular_momenta=((.01,.02,.03),(-.01,.03,.01)))


def model(**kwargs):
    return DipoleEwald(3.5,((1,.2,.3,.4),(2,.3,-.1,.2)),alpha=.7,kmax=8,
                       slab_factor=3.,neutralizing_background=True,**kwargs)


def charge_cluster(s,p):
    positions,charges,offsets = [],[],[]
    for x,q,mu in zip(s.positions,s.charges,p.space_dipoles(s)):
        length = sqrt(sum(v*v for v in mu))
        offset = tuple(.01*v/length for v in mu) if length else (0.,0.,0.)
        positions.extend((x,tuple(a+b for a,b in zip(x,offset)),tuple(a-b for a,b in zip(x,offset))))
        charges.extend((q,length/.02,-length/.02))
        offsets.extend(((0.,0.,0.),offset,tuple(-v for v in offset)))
    cluster = State(range(len(charges)),(1.,)*len(charges),positions,((0.,0.,0.),)*len(charges),s.cell,charges=charges)
    forces = [[0.,0.,0.] for _ in charges]
    energy = _slab_correction(_ewald_geometry(cluster,p.slab_factor),fsum(charges),p.dielectric,forces,None)
    result,torques = [],[]
    for i in range(len(s.ids)):
        result.append(tuple(fsum(row[a] for row in forces[3*i:3*i+3]) for a in range(3)))
        turn = [0.,0.,0.]
        for r,f in zip(offsets[3*i:3*i+3],forces[3*i:3*i+3]):
            turn[0] += r[1]*f[2]-r[2]*f[1]
            turn[1] += r[2]*f[0]-r[0]*f[2]
            turn[2] += r[0]*f[1]-r[1]*f[0]
        torques.append(tuple(turn))
    return energy,tuple(result),tuple(torques)


class ChargedSlabs(TestCase):
    def test_finite_charge_cluster_correction_and_composition(self):
        s,p = system(),model(dielectric=2.)
        padded = replace(s,cell=Cell((8.,9.,12.),s.cell.tilts))
        full = evaluate(s,[p],virial=True)
        base = evaluate(padded,[replace(p,slab_factor=None)],virial=True)
        e,f,t = charge_cluster(s,p)
        self.assertAlmostEqual(full.energy-base.energy,e,delta=3e-15)
        for field,expected in (('forces',f),('torques',t)):
            for a,b,c in zip(getattr(full,field),getattr(base,field),expected):
                for u,v,w in zip(a,b,c):
                    self.assertAlmostEqual(u-v,w,delta=3e-15)
        charge = Ewald(p.cutoff,p.alpha,p.kmax,p.dielectric,True,slab_factor=3.)
        composed = evaluate(s,[replace(p,include_charge_charge=False),charge],virial=True)
        self.assertAlmostEqual(full.energy,composed.energy,delta=3e-15)
        for name in ('forces','torques','virial','virial_lower'):
            a,b = getattr(full,name),getattr(composed,name)
            if name in ('forces','torques'):
                a,b = sum(a,()),sum(b,())
            for x,y in zip(a,b):
                self.assertAlmostEqual(x,y,delta=3e-15)

    def test_charged_force_torque_cell_work_and_translation(self):
        s,h = system(),1e-4
        for inc in (True,False):
            p = model(include_charge_charge=inc)
            r = evaluate(s,[p],virial=True)
            for i,a in product(range(2),range(3)):
                values,turns = [],[]
                for sign in (-2,-1,1,2):
                    x = [list(row) for row in s.positions]
                    x[i][a] += sign*h
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                    turn = (cos(sign*h/2),)+tuple(sin(sign*h/2) if k == a else 0. for k in range(3))
                    q = list(s.quaternions)
                    q[i] = multiply(turn,q[i])
                    turns.append(evaluate(replace(s,quaternions=q),[p]).energy)
                for data,value in ((values,r.forces[i][a]),(turns,r.torques[i][a])):
                    derivative = (data[0]-8*data[1]+8*data[2]-data[3])/(12*h)
                    self.assertAlmostEqual(-derivative,value,delta=3e-11)
            for a,b in ((0,0),(1,1),(2,2),(1,0)):
                values = []
                for sign in (-2,-1,1,2):
                    x,vectors = [list(row) for row in s.positions],[list(row) for row in s.cell.vectors]
                    for row in x+vectors:
                        row[b] += sign*h*row[a]
                    cell = Cell(tuple(vectors[i][i] for i in range(3)),(vectors[1][0],0.,0.),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                derivative = (values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
                self.assertAlmostEqual(-derivative,r.virial[a] if a == b else r.virial_lower[0],delta=3e-11)
            moved = replace(s,positions=[(x+.3,y-.1,z+.2) for x,y,z in s.positions])
            self.assertAlmostEqual(evaluate(moved,[p]).energy,r.energy,delta=3e-15)
            for axis in range(3):
                self.assertAlmostEqual(fsum(row[axis] for row in r.forces),0.,delta=3e-15)
            for axis,upper,lower,sign in ((0,5,2,1.),(1,4,1,-1.),(2,3,0,1.)):
                self.assertAlmostEqual(sign*(r.virial[upper]-r.virial_lower[lower])+
                    fsum(row[axis] for row in r.torques),0.,delta=3e-15)


@skipUnless(np is not None,'requires arrays extra')
class ChargedMeshSlabs(TestCase):
    def test_mesh_convergence_momentum_and_exact_pressure_restart(self):
        from matterweave import AxisNPT,NoseHoover
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s,p = system(),replace(model(),kmax=14)
        b = evaluate(s,[p],virial=True)
        for mode in ('analytic','ik'):
            mesh = DipolePPPM(p.cutoff,p.dipoles,alpha=p.alpha,slab_factor=3.,neutralizing_background=True,
                             mesh=(40,40,56),order=8,differentiation=mode)
            r = evaluate(s,[mesh],virial=True)
            for name in ('forces','torques','virial','virial_lower'):
                np.testing.assert_allclose(getattr(r,name),getattr(b,name),atol=3e-8,rtol=0.)
            if mode == 'ik':
                np.testing.assert_allclose(np.sum(r.forces,axis=0),0.,atol=3e-15)
        s = replace(s,cell=Cell(s.cell.lengths,periodic=s.cell.periodic))
        for p in (replace(p,kmax=4),replace(mesh,mesh=(12,12,20),order=6,differentiation='analytic')):
            for bath in ({},dict(nvt=NoseHoover(.02,.2)),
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
                    self.assertEqual(a.potential_energy,b.potential_energy)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                    self.assertEqual(a.extended_energy,b.extended_energy)


if __name__ == '__main__':
    import unittest
    unittest.main()
