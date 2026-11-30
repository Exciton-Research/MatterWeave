"""Point/ellipsoid mixtures, solvent branches and correctly counted rotors."""

from dataclasses import replace
from itertools import product
from math import cos,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,DipoleCut,GayBerne,InducedDipoles,Langevin,LennardJones,
    NoseHoover,PeriodicImages,RESquared,State,TriclinicNPT,evaluate,kinetic_temperature,read_lammps_data,read_lammps_dump,velocity_verlet)
from matterweave.rotation import multiply,quaternion

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State((0,1,2),(1.,2.,1.3),((2.,2.,2.),(3.9,2.3,2.1),(2.7,4.1,2.4)),
        ((.1,.02,-.03),(-.02,.05,.03),(.03,-.02,.04)),Cell((10.,11.,12.),(.2,-.1,.3)),
        types=(1,2,2),semiaxes=((.4,.55,.7),(0.,)*3,(0.,)*3),
        quaternions=(quaternion((.8,.2,.3,.1)),(1.,0.,0.,0.),(1.,0.,0.,0.)),
        angular_momenta=((.02,.01,-.03),(0.,)*3,(0.,)*3))


def models():
    rows = ((1,1,2.,.3,4.),(1,2,1.5,.35,4.),(2,2,.2,.6,4.))
    wells = ((1,1.,.8,.6),(2,1.,1.,1.))
    return RESquared(rows,wells),GayBerne(rows,wells)


class PointSolvent(TestCase):
    def test_spinless_points_temperature_and_free_motion(self):
        s = system()
        self.assertEqual(s.principal_moments_of_inertia[1:],((0.,)*3,)*2)
        self.assertEqual(s.spin_angular_velocities[1:],((0.,)*3,)*2)
        self.assertAlmostEqual(kinetic_temperature(s,include_rotation=True),s.kinetic_energy/6)
        final,_ = list(velocity_verlet(s,[],.001,3))[-1]
        for i in (1,2):
            self.assertEqual(final.angular_momenta[i],(0.,)*3)
            self.assertEqual(final.quaternions[i],s.quaternions[i])
            for a in range(3):self.assertAlmostEqual(final.positions[i][a],s.positions[i][a]+.003*s.velocities[i][a],delta=2e-15)
        with self.assertRaisesRegex(ValueError,'three positive'):
            replace(s,semiaxes=((.4,0.,.7),*s.semiaxes[1:]))
        with self.assertRaisesRegex(ValueError,'cannot carry spin'):
            replace(s,angular_momenta=(s.angular_momenta[0],(.1,0.,0.),(0.,)*3))

    def test_point_lj_and_integrated_sphere_solvent_closed_forms(self):
        s = State((0,1),(1.,2.),((0.,0.,0.),(1.3,0.,0.)),((0.,)*3,)*2,
            types=(1,1),semiaxes=((0.,)*3,)*2)
        for shifted in (False,True):
            mode = 'energy_shift' if shifted else 'none'
            p = RESquared(((1,1,.3,.7,3.),),((1,1.,1.,1.),),cutoff_mode=mode)
            expected = evaluate(s,[LennardJones(.3,.7,3.)],virial=True)
            actual = evaluate(s,[p],virial=True)
            edge = (.7/3.)**6
            expected_energy = expected.energy+(0. if shifted else 4*.3*edge*(edge-1))
            self.assertAlmostEqual(actual.energy,expected_energy,delta=2e-17)
            for a,b in zip(actual.forces[0],expected.forces[0]):self.assertAlmostEqual(a,b,delta=3e-17)
            self.assertEqual(actual.torques,((0.,)*3,)*2)
        s = replace(s,types=(1,2),positions=((0.,0.,0.),(1.8,0.,0.)),semiaxes=((.5,)*3,(0.,)*3))
        p = RESquared(((1,1,2.,.3,3.),(1,2,1.5,.3,3.),(2,2,.2,.3,3.)),((1,1.,1.,1.),(2,4.,5.,6.)))
        a,h,sigma = .5,1.8-.5-.15,.3
        expected = sum(3*sigma**3*b**3/(4*pi*h**3)*1.5/m*(sigma/h)**n*(1+o*sigma/h)*a**3/(a+h/b)**3
            for m,n,o,b in ((-36.,0,3.,2.),(2025.,6,45/56,60**(1/3))))
        actual = evaluate(s,[p])
        self.assertAlmostEqual(actual.energy,expected,delta=1e-18)
        self.assertEqual(actual.torques[1],(0.,)*3)
        # Solvent well factors do not enter the integrated mixed branch.
        self.assertEqual(actual,evaluate(s,[replace(p,well_depths=((1,1.,1.,1.),(2,1.,1.,1.)))]))

    def test_solvent_force_body_torque_and_all_work_derivatives(self):
        s = system()
        for p in models():
            if isinstance(p,GayBerne) and np is None:
                continue
            result = evaluate(s,[p],virial=True)
            for i,a in product(range(3),range(3)):
                energies = []
                for sign in (-1,1):
                    x = [list(v) for v in s.positions];x[i][a] += sign*1e-6
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=3e-8)
            for a in range(3):
                energies = []
                for sign in (-1,1):
                    turn = (cos(5e-7),*(sin(sign*5e-7) if b == a else 0. for b in range(3)))
                    q = (multiply(turn,s.quaternions[0]),*s.quaternions[1:])
                    energies.append(evaluate(replace(s,quaternions=q),[p]).energy)
                self.assertAlmostEqual(result.torques[0][a],-(energies[1]-energies[0])/2e-6,delta=3e-8)
            for expected,(a,b) in zip((*result.virial,*result.virial_lower),
                ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
                energies = []
                for sign in (-1,1):
                    x = [tuple(v+sign*1e-6*row[a] if c == b else v for c,v in enumerate(row)) for row in s.positions]
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(expected,-(energies[1]-energies[0])/2e-6,delta=3e-8)
            turned = replace(s,quaternions=(s.quaternions[0],quaternion((.7,.1,.2,.3)),quaternion((.1,.3,.5,.7))))
            self.assertEqual(result,evaluate(turned,[p],virial=True))

    def test_point_induction_and_rejected_body_moments(self):
        s = replace(system(),charges=(.2,-.1,-.1),semiaxes=((0.,)*3,)*3,angular_momenta=((0.,)*3,)*3)
        p = InducedDipoles(((1,.03),(2,.04)),DipoleCut(3.,((1,0.,0.,0.),(2,0.,0.,0.))))
        actual = evaluate(s,[p],virial=True)
        expected = evaluate(replace(s,semiaxes=None,quaternions=None,angular_momenta=None),[p],virial=True)
        for key in ('energy','forces','virial'):
            self.assertEqual(getattr(actual,key),getattr(expected,key))
        self.assertEqual(actual.torques,((0.,)*3,)*3)
        with self.assertRaisesRegex(ValueError,'anisotropic'):
            replace(p,polarizabilities=((1,.03,.04,.05),(2,.04))).solve(s)
        with self.assertRaisesRegex(ValueError,'finite-size'):
            evaluate(s,[DipoleCut(3.,((1,.1,0.,0.),(2,0.,0.,0.)))])

    @skipUnless(np is not None,'requires arrays extra')
    def test_mixed_data_roundtrip_and_invalid_flags(self):
        s = system()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'mixed.data'
            density = 1/((4*pi/3)*.4*.55*.7)
            q = ' '.join(map(str,s.quaternions[0]))
            path.write_text('Mixed point/ellipsoid fixture\n\n3 atoms\n1 ellipsoids\n2 atom types\n'
                '0 10 xlo xhi\n0 11 ylo yhi\n0 12 zlo zhi\n.2 -.1 .3 xy xz yz\n\nAtoms # ellipsoid\n\n'
                f'1 1 1 {density:.17g} 2 2 2\n2 2 0 2 3.9 2.3 2.1\n3 2 0 1.3 2.7 4.1 2.4\n'
                f'\nEllipsoids\n\n1 .8 1.1 1.4 {q}\n\nVelocities\n\n'
                '1 .1 .02 -.03 .02 .01 -.03\n2 -.02 .05 .03 0 0 0\n3 .03 -.02 .04 0 0 0\n')
            imported = read_lammps_data(path).state
            self.assertEqual(imported.semiaxes,s.semiaxes)
            np.testing.assert_allclose(imported.masses,s.masses,atol=3e-16,rtol=0.)
            self.assertEqual(imported.angular_momenta[1:],((0.,)*3,)*2)
            dump = Path(tmp)/'source.dump'
            lines = ['ITEM: TIMESTEP','0','ITEM: NUMBER OF ATOMS','3','ITEM: BOX BOUNDS pp pp pp',
                '0 10','0 11','0 12','ITEM: ATOMS id type mass xu yu zu shapex shapey shapez quatw quati quatj quatk angmomx angmomy angmomz']
            for i in range(3):
                q = s.quaternions[i] if any(s.semiaxes[i]) else (0.,)*4
                lines.append(' '.join(map(str,(i+1,s.types[i],s.masses[i],*s.positions[i],
                    *(2*a for a in s.semiaxes[i]),*q,*s.angular_momenta[i]))))
            dump.write_text('\n'.join(lines)+'\n')
            snapshot = read_lammps_dump(dump).state
            self.assertEqual(snapshot.semiaxes,s.semiaxes)
            self.assertEqual(snapshot.quaternions[1:],((1.,0.,0.,0.),)*2)
            for p in models():
                self.assertAlmostEqual(evaluate(imported,[p]).energy,evaluate(s,[p]).energy,delta=3e-15)
                self.assertAlmostEqual(evaluate(snapshot,[p]).energy,evaluate(s,[p]).energy,delta=3e-15)
            text = path.read_text()
            path.write_text(text.replace('2 2 0 ','2 2 2 ',1))
            with self.assertRaisesRegex(ValueError,'ellipsoidflag'):
                read_lammps_data(path)

    @skipUnless(np is not None,'requires arrays extra')
    def test_mixed_ensembles_and_exact_checkpoints(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        s = system()
        for p in models():
            for kwargs in ({},{'nvt':NoseHoover(.1,.3)},
                {'thermostat':Langevin(.1,.3,91,angmom=1.)},{'npt':TriclinicNPT(.1,.001,.3,1.)}):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[p],dt=.0001,steps=4,pressure=True,**kwargs))
                for f in frames:
                    self.assertAlmostEqual(kinetic_temperature(f,include_rotation=True),f.kinetic_energy/6)
                    np.testing.assert_array_equal(f.angular_momenta[1:],np.zeros((2,3)))
                    np.testing.assert_array_equal(f.torques[1:],np.zeros((2,3)))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'mixed.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=2,pressure=True),frames[2:]):
                        for key in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()
