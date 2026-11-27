"""Analytic planar wall energies, derivatives, cutoff limits and workflows."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import fsum,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
import json

from matterweave import PlanarWall,State,Cell,evaluate,minimize,MinimizationSettings
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


METHODS = ('lj93','lj126','lj1043','harmonic','morse','colloid')


def bare(p,r,radius):
    D = Decimal
    epsilon,sigma,alpha,length,cutoff = map(lambda v:D.from_float(float(v)),(p.epsilon,p.sigma,p.alpha,p.length,p.cutoff))
    if p.method == 'lj93':
        return epsilon*(D(2)/15*(sigma/r)**9-(sigma/r)**3)
    if p.method == 'lj126':
        return 4*epsilon*((sigma/r)**12-(sigma/r)**6)
    if p.method == 'lj1043':
        return 2*D.from_float(pi)*epsilon*(D(2)/5*(sigma/r)**10-(sigma/r)**4-
            D.from_float(sqrt(2.))*sigma**3/(3*(r+D('.61')/D.from_float(sqrt(2.))*sigma)**3))
    if p.method == 'harmonic':
        return epsilon*(r-cutoff)**2
    if p.method == 'morse':
        return epsilon*((-2*alpha*(r-length)).exp()-2*(-alpha*(r-length)).exp())
    radius = D.from_float(float(radius))
    gap = r-radius
    return epsilon*(sigma**6/D(7560)*((6*radius-gap)/gap**7+(gap+8*radius)/(gap+2*radius)**7)-
        (2*radius*r/(r*r-radius*radius)+(gap/(gap+2*radius)).ln())/6)


def precise(p,r,radius=.2):
    with localcontext() as context:
        context.prec = 100
        r,cutoff = Decimal.from_float(float(r)),Decimal.from_float(p.cutoff)
        h = Decimal('1e-30')
        def gradient(x):
            return (bare(p,x-2*h,radius)-8*bare(p,x-h,radius)+8*bare(p,x+h,radius)-bare(p,x+2*h,radius))/(12*h)
        energy,derivative = bare(p,r,radius),gradient(r)
        if p.cutoff_mode != 'none':
            energy -= bare(p,cutoff,radius)
        if p.cutoff_mode == 'force_shift':
            slope = gradient(cutoff)
            energy -= (r-cutoff)*slope
            derivative -= slope
        return float(energy),-float(derivative)


def system(face='zlo'):
    axis = 'xyz'.index(face[0])
    normal = 1. if face.endswith('lo') else -1.
    position = -.3 if normal > 0 else 4.
    x = [[.8,1.1,.9],[1.3,.9,1.4],[1.2,1.4,1.1]]
    for row,distance in zip(x,(.9,1.2,2.1)):
        row[axis] = position+normal*distance
    return State([7,19,41],[1.,2.,3.],x,[(0.,0.,0.)]*3,radii=(.2,.3,.4)),position


class WallPhysics(TestCase):
    def test_independent_energies_forces_and_shift_limits(self):
        for method,mode in product(METHODS,('none','energy_shift','force_shift')):
            p = PlanarWall(method=method,epsilon=.7,sigma=.8,alpha=1.3,length=.9,cutoff_mode=mode)
            for r in (.6,1.1,2.1,2.5*(1.-1e-7),2.5*(1.-1e-12),2.5*(1.-1e-15)):
                actual = p.energy_force(r,radius=.2)
                expected = precise(p,r)
                for a,b in zip(actual,expected):
                    self.assertAlmostEqual(a,b,delta=max(1e-300,abs(b)*3e-12),msg=str((method,mode,r,a,b)))
            self.assertEqual(p.energy_force(2.5,radius=.2),(0.,0.))
            self.assertEqual(p.energy_force(3.,radius=.2),(0.,0.))
        for radius in (1e-3,1e-8,1e-15):
            p = PlanarWall(method='colloid',epsilon=.7,sigma=.8)
            for r in (1.1,2.5*(1.-1e-12)):
                actual,expected = p.energy_force(r,radius=radius),precise(p,r,radius)
                for a,b in zip(actual,expected):
                    self.assertAlmostEqual(a,b,delta=max(1e-300,abs(b)*3e-12))

    def test_six_faces_selection_reaction_and_virial_conventions(self):
        for face,method in product(('xlo','xhi','ylo','yhi','zlo','zhi'),METHODS):
            s,position = system(face)
            p = PlanarWall(face=face,position=position,method=method,epsilon=.3,sigma=.7,particles=(7,41))
            actual = evaluate(s,[p],virial=True)
            axis,normal = 'xyz'.index(face[0]),1. if face.endswith('lo') else -1.
            self.assertEqual(actual.forces[1],(0.,0.,0.))
            expected = 0.
            for i in (0,2):
                distance = normal*(s.positions[i][axis]-position)
                expected += distance*normal*actual.forces[i][axis]
            self.assertAlmostEqual(actual.virial[axis],expected,places=13)
            self.assertEqual(p.reaction_force(s),tuple(-fsum(f[k] for f in actual.forces) for k in range(3)))
            position_result = evaluate(s,[replace(p,virial_mode='position')],virial=True)
            self.assertEqual(position_result.energy,actual.energy)
            self.assertEqual(position_result.forces,actual.forces)
            self.assertEqual(evaluate(s,[replace(p,virial_mode='none')],virial=True).virial,(0.,)*6)

    def test_all_cartesian_and_nine_fixed_wall_work_derivatives(self):
        s,position = system('zlo')
        h = 1e-5
        for method in METHODS:
            p = PlanarWall(position=position,method=method,epsilon=.3,sigma=.7,virial_mode='position')
            actual = evaluate(s,[p],virial=True)
            for i,a in product(range(3),range(3)):
                energies = []
                for sign in (-2,-1,1,2):
                    x = [list(row) for row in s.positions]
                    x[i][a] += sign*h
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                derivative = (energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
                self.assertAlmostEqual(-derivative,actual.forces[i][a],delta=3e-9)
            work = actual.virial+actual.virial_lower
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
                energies = []
                for sign in (-2,-1,1,2):
                    x = [list(row) for row in s.positions]
                    for row in x:
                        row[b] += sign*h*row[a]
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                derivative = (energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
                self.assertAlmostEqual(-derivative,work[k],delta=5e-9)

    def test_edges_input_domains_and_minimization(self):
        cell = Cell((8.,9.,10.),periodic=(True,True,False))
        p = PlanarWall.at_edge(cell,'zhi',method='harmonic',epsilon=.5,sigma=0.)
        self.assertEqual(p.position,10.)
        self.assertEqual(p.face,'zhi')
        s,_ = system()
        for options in (dict(face='bad'),dict(method='bad'),dict(epsilon=-1.),dict(cutoff=0.),
                        dict(particles=()),dict(allow_periodic=1),dict(sigma=0.)):
            with self.assertRaises(ValueError):
                replace(PlanarWall(),**options)
        for position in (float(s.positions[0][2]),float(s.positions[0][2])+1.):
            with self.assertRaisesRegex(ValueError,'behind'):
                evaluate(s,[PlanarWall(position=position)])
        with self.assertRaisesRegex(ValueError,'periodic'):
            evaluate(replace(s,cell=Cell((8.,)*3)),[PlanarWall()])
        periodic = replace(s,cell=Cell((8.,)*3))
        for mode in ('wall','position'):
            wall = PlanarWall(allow_periodic=True,virial_mode=mode)
            original = evaluate(periodic,[wall],virial=True)
            moved = replace(periodic,positions=[tuple(a+b for a,b in zip(x,(8.,-8.,8.))) for x in periodic.positions])
            shifted = evaluate(moved,[wall],virial=True)
            self.assertAlmostEqual(shifted.energy,original.energy,delta=3e-13)
            for first,second in zip(shifted.forces,original.forces):
                for a,b in zip(first,second):
                    self.assertAlmostEqual(a,b,delta=3e-12)
        with self.assertRaises(ValueError):
            evaluate(s,[PlanarWall(particles=(123,))])
        with self.assertRaises(ValueError):
            evaluate(replace(s,radii=None),[PlanarWall(method='colloid')])
        with self.assertRaisesRegex(ValueError,'surface'):
            PlanarWall(method='colloid').energy_force(.2,radius=.3)
        relaxed = minimize(s,[PlanarWall(method='harmonic')],MinimizationSettings(maxiter=5))
        self.assertLess(relaxed.evaluation.energy,evaluate(s,[PlanarWall(method='harmonic')]).energy)
        self.assertEqual(potential_from_spec(potential_spec(p)),p)
        huge = replace(s,positions=[(x[0],x[1],1.2) for x in s.positions])
        with self.assertRaisesRegex(ValueError,'finite range'):
            PlanarWall(method='harmonic',epsilon=5e307).evaluate(huge)


@skipUnless(np is not None,'requires arrays extra')
class WallRuns(TestCase):
    def test_scalar_array_composition_and_checkpoints(self):
        from matterweave import Morse,velocity_verlet,NoseHoover
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        x = [(2.+i,2.+j,.9+.5*k) for i in range(2) for j in range(2) for k in range(2)]
        v = np.random.default_rng(841).normal(0.,.05,(8,3))
        cell = Cell((8.,8.,4.),periodic=(True,True,False))
        s = State(range(8),[1.]*8,x,v,cell)
        for method in METHODS[:-1]:
            walls = [PlanarWall(face=face,position=position,method=method,epsilon=.1,sigma=.5)
                     for face,position in (('zlo',0.),('zhi',4.))]
            terms = walls+[Morse(depth=.05,alpha=1.,length=1.,cutoff=2.5)]
            for bath in ({},dict(nvt=NoseHoover(.1,.2))):
                frames = list(periodic_md(x,v,cell,potentials=terms,dt=.0001,steps=5,pressure=True,**bath))
                if not bath:
                    for (current,result),frame in zip(velocity_verlet(s,terms,.0001,5,virial=True),frames):
                        np.testing.assert_allclose(current.positions,frame.positions,rtol=0.,atol=2e-15)
                        np.testing.assert_allclose(result.forces,frame.forces,rtol=0.,atol=1e-12)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'restart.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=3,pressure=True),frames[2:]):
                        np.testing.assert_array_equal(a.positions,b.positions)
                        np.testing.assert_array_equal(a.forces,b.forces)
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_spheres_colloid_and_selected_axis_pressure(self):
        from matterweave import AxisNPT,Morse
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        x = [(2.+i,2.+j,.9+.5*k) for i in range(2) for j in range(2) for k in range(2)]
        v = np.random.default_rng(841).normal(0.,.05,(8,3))
        cell = Cell((8.,8.,4.),periodic=(True,True,False))
        walls = [PlanarWall(face=face,position=position,method='colloid',epsilon=.1,sigma=.5)
                 for face,position in (('zlo',0.),('zhi',4.))]
        terms = walls+[Morse(depth=.05,alpha=1.,length=1.,cutoff=2.5)]
        control = AxisNPT(.1,.001,.2,1.,axes=('x','y'),couple='xy')
        frames = list(periodic_md(x,v,cell,potentials=terms,radii=np.linspace(.1,.25,8),
            angular_velocities=np.tile((.1,.2,.3),(8,1)),npt=control,dt=.0001,steps=6,pressure=True))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'restart.npz'
            save_checkpoint(path,frames[2])
            for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                for name in ('positions','velocities','forces','angular_velocities','npt_rates'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.potential_energy,b.potential_energy)
                self.assertEqual(a.extended_energy,b.extended_energy)

    def test_json_protocol_wall_selection_and_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        data = dict(version=1,positions=[(2.,2.,1.),(3.,3.,1.2)],velocities=[(.1,0.,0.),(0.,.1,0.)],
            box=[8.,8.,4.],periodic=[True,True,False],dt=.0001,
            potentials=[dict(style='planar_wall',face='zlo',position=0.,method='harmonic',epsilon=.1)],
            stages=[dict(name='heat',steps=3,nvt=dict(temperature=.1,tdamp=.2)),
                    dict(name='pressure',steps=3,npt=dict(mode='axes',axes=['x','y'],couple='xy',temperature=.1,pressure=.001,tdamp=.2,pdamp=1.))])
        with TemporaryDirectory() as tmp:
            source,checkpoint = Path(tmp)/'run.json',Path(tmp)/'restart.npz'
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source),pressure=True))
            save_checkpoint(checkpoint,frames[2])
            source.unlink()
            for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)
