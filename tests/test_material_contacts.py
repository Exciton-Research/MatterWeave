"""Material Hertz/DMT forces, adhesion loading and restitution-derived damping."""

from dataclasses import replace
import json
from math import hypot,log,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import MaterialContact,MaterialPlane,GranularSDS,State,Cell,evaluate,velocity_verlet
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


def spheres(overlap=.02):
    return State((0,1),(1.,2.),((2.,2.,2.),(3.-overlap,2.,2.)),((0.,)*3,)*2,radii=(.4,.6))


class MaterialLaws(TestCase):
    def test_restitution_prefactors_and_zero_one_limits(self):
        overlap,R,m,speed = .02,.24,2./3,.3
        for method in ('hooke','hertz'):
            factor = 1. if method == 'hooke' else sqrt(overlap*R)
            for damping in ('tsuji','coeff_restitution'):
                for e in (0.,.2,.7,1.):
                    p = GranularSDS(normal_stiffness=100.,normal_damping=e,method=method,damping=damping)
                    a,fn,energy,critical,eta = p._normal_response(overlap,R,m,speed)
                    if damping == 'tsuji':
                        coefficients = (1.2728,-4.2783,11.087,-22.348,27.467,-18.022,4.8218)
                        alpha = sqrt(2.)*sum(c*e**i for i,c in enumerate(coefficients))
                    else:
                        multiplier = 2. if method == 'hooke' else sqrt(5.)
                        alpha = multiplier if not e else -multiplier*log(e)/hypot(pi,log(e))
                    self.assertAlmostEqual(eta,alpha*sqrt(m*100.*factor),places=13)
                    self.assertAlmostEqual(fn,100.*factor*overlap-eta*speed)
        for damping in ('tsuji','coeff_restitution'):
            with self.assertRaisesRegex(ValueError,'between zero and one'):
                GranularSDS(damping=damping,normal_damping=1.1)

    def test_hooke_requested_restitution_converges(self):
        s = replace(spheres(0.),velocities=((.4,0.,0.),(-.2,0.,0.)))
        p = GranularSDS(normal_stiffness=100.,normal_damping=.6,damping='coeff_restitution',
                       tangential_stiffness=0.)
        errors = []
        for dt in (.0004,.0001):
            final = list(velocity_verlet(s,[p],dt,round(.4/dt)))[-1][0]
            measured = (final.velocities[1][0]-final.velocities[0][0])/.6
            errors.append(abs(measured-.6))
        self.assertLess(errors[1],5e-4)
        self.assertLess(errors[1],errors[0]/2.)

    def test_material_force_energy_gradient_and_dmt_well(self):
        s = spheres()
        for gamma in (0.,.2):
            p = MaterialContact(young_modulus=1000.,poisson_ratio=.25,surface_energy=gamma,
                                tangential_stiffness=0.)
            E = 1000./(2.*(1.-.25**2))
            k,R,delta = (4./3)*E,.24,.02
            pull = 4.*pi*gamma*R
            r = evaluate(s,[p],virial=True)
            expected = k*sqrt(R*delta)*delta-pull
            self.assertAlmostEqual(r.forces[1][0],expected,places=12)
            self.assertAlmostEqual(r.energy,.4*k*sqrt(R)*delta**2.5-pull*delta,places=14)
            h = 1e-6
            xp,xm = list(s.positions),list(s.positions)
            xp[1] = (xp[1][0]+h,2.,2.)
            xm[1] = (xm[1][0]-h,2.,2.)
            derivative = (evaluate(replace(s,positions=xp),[p]).energy-evaluate(replace(s,positions=xm),[p]).energy)/(2*h)
            self.assertAlmostEqual(r.forces[1][0],-derivative,delta=2e-8)
            self.assertAlmostEqual(r.virial[0],(1.-delta)*expected)
            if gamma:
                equilibrium = (pull/(k*sqrt(R)))**(2./3)
                minimum = evaluate(spheres(equilibrium),[p])
                self.assertAlmostEqual(minimum.forces[1][0],0.,places=12)
                self.assertAlmostEqual(minimum.energy,-.6*pull*equilibrium,places=13)
            separated = evaluate(spheres(-1e-6),[p])
            self.assertEqual(separated.energy,0.)
            self.assertEqual(separated.contact_history,())

    def test_adhesive_friction_uses_elastic_loading_and_material_plane(self):
        p = MaterialContact(young_modulus=1000.,poisson_ratio=.25,surface_energy=.2,
            normal_damping=10.,tangential_damping=10.,tangential_stiffness=0.,friction=.3,
            twisting=(0.,100.,.2))
        R = .24
        pull = 4.*pi*.2*R
        delta = (pull/(p.normal_stiffness*sqrt(R)))**(2./3)
        s = replace(spheres(delta),velocities=((0.,1.,0.),(0.,0.,0.)),angular_velocities=((1.,0.,0.),(0.,)*3))
        r = evaluate(s,[p],contact_dt=.001)
        self.assertAlmostEqual(r.forces[0][0],0.,places=12)
        self.assertAlmostEqual(abs(r.forces[0][1]),.3*2.*pull,places=12)
        self.assertAlmostEqual(abs(r.torques[0][0]),.2*2.*pull,places=12)
        wall = MaterialPlane(young_modulus=1000.,poisson_ratio=.25,surface_energy=.2)
        self.assertAlmostEqual(wall.normal_stiffness,p.normal_stiffness)
        self.assertAlmostEqual(wall.tangential_stiffness,8.*1000./(4.*(2.-.25)*(1.+.25)))
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(wall)))),wall)
        for options in (dict(poisson_ratio=-1.),dict(poisson_ratio=.5),dict(young_modulus=0.),
                        dict(surface_energy=-1.),dict(young_modulus=1e-320),
                        dict(young_modulus=1e308,poisson_ratio=-.9999999999999999),
                        dict(surface_energy=.1,limit_damping=True),
                        dict(surface_energy=.1,damping='coeff_restitution',normal_damping=.5)):
            with self.assertRaises(ValueError):
                MaterialContact(**options)


@skipUnless(np is not None,'requires arrays extra')
class MaterialRuns(TestCase):
    def test_exact_ensembles_and_future_adhesive_contact(self):
        from matterweave import NoseHoover,AxisNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s = replace(spheres(-.0003),cell=Cell((8.,)*3),velocities=((.2,0.,0.),(-.2,0.,0.)),
                    angular_velocities=((.1,.2,.3),(-.1,.1,.3)))
        for gamma in (0.,.2):
            p = MaterialContact(young_modulus=1000.,surface_energy=gamma,rolling=(10.,.2,.3),twisting='marshall')
            for bath in ({},dict(nvt=NoseHoover(.2,.2)),dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy')),
                         dict(thermostat=Langevin(.2,.2,91,omega=True))):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,
                    angular_velocities=s.angular_velocities,potentials=[p],dt=.0001,steps=15,pressure=True,**bath))
                self.assertEqual(frames[2].contact_history,())
                self.assertTrue(frames[-1].contact_history)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'restart.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=13,pressure=True),frames[2:]):
                        for field in ('positions','velocities','forces','angular_velocities','torques'):
                            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.contact_history,b.contact_history)

    def test_runfile_top_level_exclusions_and_embedded_materials(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s = spheres()
        for p in (GranularSDS(),MaterialContact(surface_energy=.2)):
            data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=[8.]*3,
                radii=s.radii,potentials=[potential_spec(p)],dt=.0001,stages=[dict(name='contact',steps=3)],
                special_bonds=dict(bonds=[[0,1]],lj=[0.,1.,1.]))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'run.json'
                path.write_text(json.dumps(data))
                run = read_run(path)
                frames = list(run_protocol(run,pressure=True))
                np.testing.assert_array_equal(frames[-1].forces,np.zeros((2,3)))
                self.assertEqual(frames[-1].contact_history,())
                data.pop('special_bonds')
                path.write_text(json.dumps(data))
                frames = list(run_protocol(read_run(path),pressure=True))
                checkpoint = Path(tmp)/'restart.npz'
                save_checkpoint(checkpoint,frames[1])
                path.unlink()
                for a,b in zip(restart(checkpoint,steps=2,pressure=True),frames[1:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    self.assertEqual(a.contact_history,b.contact_history)
