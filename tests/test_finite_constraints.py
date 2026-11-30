"""Center-distance constraints on independently rotating finite particles."""

from dataclasses import replace
import json
from math import cos,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,DipoleField,GranularContact,Langevin,MinimizationSettings,NoseHoover,Rattle,State,
    UniformField,evaluate,kinetic_temperature,minimize,velocity_verlet)

try:
    import numpy as np
except ImportError:
    np = None


def system(kind='ellipsoid'):
    extras = (dict(radii=(.3,.4),angular_velocities=((.1,.2,.3),(-.2,.1,.2))) if kind == 'sphere' else
        dict(semiaxes=((.3,.4,.5),(0.,0.,0.) if kind == 'mixed' else (.4,.5,.6)),
             angular_momenta=((.01,.02,.03),(0.,0.,0.) if kind == 'mixed' else (-.02,.01,.01))))
    return State((0,1),(1.,2.),((2.-4/3,2.,2.),(2.+2/3,2.,2.)),
        ((0.,-.4,0.),(0.,.2,0.)),Cell((10.,)*3),types=(1,2),charges=(.2,-.2),**extras)


def constraint():
    return Rattle(((0,1,2.),),tolerance=1e-13)


class FiniteDistances(TestCase):
    def test_centripetal_work_and_untouched_spin(self):
        for kind in ('sphere','ellipsoid','mixed'):
            s,c = system(kind),constraint()
            first = list(velocity_verlet(s,(),.0001,3,virial=True,constraints=c))
            force,work = c.forces(s.positions,s.velocities,((0.,)*3,)*2,s.masses,s.cell,s.ids)
            self.assertAlmostEqual(force[0][0],.12,delta=1e-16)
            self.assertAlmostEqual(work[0],-.24,delta=2e-16)
            self.assertEqual(first[0][1].virial,work)
            for state,_ in first:
                self.assertAlmostEqual(sum(v*v for v in state.displacement(0,1)),4.,delta=4e-13)
                d=state.displacement(0,1)
                self.assertAlmostEqual(sum(a*(b-c) for a,b,c in zip(d,state.velocities[0],state.velocities[1])),0.,delta=4e-10)
                if kind == 'sphere':self.assertEqual(state.angular_velocities,s.angular_velocities)
                else:self.assertEqual(state.angular_momenta,s.angular_momenta)
                dof = (9 if kind == 'mixed' else 12)-1
                self.assertAlmostEqual(kinetic_temperature(state,include_rotation=True),2*state.kinetic_energy/dof)

    def test_analytic_circular_motion_converges(self):
        s,c = system('sphere'),constraint()
        duration,omega = .04,.3
        center = (2.,2.,2.)
        exact = tuple((center[0]+(x[0]-center[0])*cos(omega*duration),
                       center[1]+(x[0]-center[0])*sin(omega*duration),x[2]) for x in s.positions)
        errors = []
        for dt in (.001,.0005):
            final,_ = list(velocity_verlet(s,(),dt,round(duration/dt),constraints=c))[-1]
            errors.append(max(abs(a-b) for x,y in zip(final.positions,exact) for a,b in zip(x,y)))
        self.assertLess(errors[1],errors[0]/3.5)

    def test_constrained_rotation_and_center_minimum(self):
        s = replace(system('mixed'),positions=((0.,-1.,0.),(0.,1.,0.)),charges=(1.,-1.),
            angular_momenta=((0.,)*3,)*2)
        field = DipoleField((1.,0.,0.),((1,0.,.2,0.),(2,0.,0.,0.)),virial_mode='position')
        settings = MinimizationSettings(ftol=1e-8,maxiter=1500,dmax=.1,amax=.2)
        result = minimize(s,[field],settings,constraints=constraint())
        self.assertTrue(result.converged,result.reason)
        self.assertAlmostEqual(result.evaluation.energy,-2.2,delta=2e-13)
        self.assertAlmostEqual(sum(x*x for x in result.state.displacement(0,1)),4.,delta=4e-13)
        self.assertEqual(result.state.quaternions[1],s.quaternions[1])
        self.assertEqual(result.state.velocities,s.velocities)

    @skipUnless(np is not None,'requires arrays extra')
    def test_all_fixed_cell_modes_pressure_and_exact_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        for kind in ('sphere','ellipsoid','mixed'):
            s,c = system(kind),constraint()
            shape = dict(radii=s.radii,angular_velocities=s.angular_velocities) if kind == 'sphere' else dict(
                semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
            bath = Langevin(.1,.3,71,**(dict(omega=True) if kind == 'sphere' else dict(angmom=1.)))
            for kwargs in ({},{'nvt':NoseHoover(.1,.3)},{'thermostat':bath}):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    potentials=[UniformField((.03,.02,-.01))],constraints=c,dt=.0001,steps=6,pressure=True,**shape,**kwargs))
                for f in frames:
                    self.assertEqual(f.removed_dof,1)
                    self.assertAlmostEqual(np.linalg.norm(f.positions[0]-f.positions[1]),2.,delta=2e-13)
                    self.assertIsNotNone(f.constraint_forces)
                    dof = (9 if kind == 'mixed' else 12)-1
                    self.assertAlmostEqual(kinetic_temperature(f,include_rotation=True),2*f.kinetic_energy/dof)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'constrained.npz'
                    save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=3,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','torques','constraint_forces'):
                            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        if kind == 'sphere':np.testing.assert_array_equal(a.angular_velocities,b.angular_velocities)
                        else:
                            np.testing.assert_array_equal(a.quaternions,b.quaternions)
                            np.testing.assert_array_equal(a.angular_momenta,b.angular_momenta)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    @skipUnless(np is not None,'requires arrays extra')
    def test_contact_history_with_center_constraint_and_exact_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        s=system('sphere')
        c=Rattle(((0,1,.6),),tolerance=1e-13)
        p=GranularContact(normal_stiffness=10.,normal_damping=.1,tangential_damping=.2,
            tangential_stiffness=3.,friction=.3,history=True)
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,
            angular_velocities=s.angular_velocities,potentials=[p],constraints=c,dt=.0001,steps=6,pressure=True))
        self.assertTrue(frames[-1].contact_history)
        self.assertGreater(np.max(abs(frames[-1].torques)),0.)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'contacts.npz';save_checkpoint(path,frames[3])
            for a,b in zip(restart(path,steps=3,pressure=True),frames[3:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.angular_velocities,b.angular_velocities)
                self.assertEqual(a.contact_history,b.contact_history)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    @skipUnless(np is not None,'requires arrays extra')
    def test_constrained_mixed_protocol_survives_input_removal(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s=system('mixed')
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json'
            path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                box=s.cell.lengths,types=s.types,semiaxes=s.semiaxes,quaternions=s.quaternions,
                angular_momenta=s.angular_momenta,potentials=[],dt=.0001,
                stages=[dict(name='constrain',steps=3,constraints=dict(bonds=constraint().bonds)),
                    dict(name='thermalize',steps=3,constraints=dict(bonds=constraint().bonds),nvt=dict(temperature=.1,tdamp=.3))])))
            full=list(run_protocol(read_run(path)))
            checkpoint=Path(tmp)/'run.npz';save_checkpoint(checkpoint,full[1]);path.unlink()
            for a,b in zip(restart(checkpoint,steps=5,pressure=True),full[1:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.quaternions,b.quaternions)
                self.assertEqual(a.extended_energy,b.extended_energy)


if __name__ == '__main__':
    import unittest
    unittest.main()
