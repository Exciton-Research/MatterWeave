"""Dipole orientation restraints, angular momentum and all cell derivatives."""

from dataclasses import replace
from itertools import product
import json
from math import cos,hypot,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import DipoleAngles,Cell,State,evaluate,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.rotation import multiply,quaternion,to_space
from matterweave.native import potential_spec,potential_from_spec,validate_topology
from tests.test_dipoles import cross
from tests.test_gaussian_angles import write_data as gaussian_data,model as gaussian_model

try:
    import numpy as np
except ImportError:
    np=None


def system():
    return State((0,1,2),(1.,2.,2.),((2.,2.,2.),(3.1,2.3,2.2),(3.5,3.,2.7)),
        ((.03,-.02,.01),(-.02,.01,-.03),(.01,.02,.03)),Cell((10.,)*3),types=(1,2,2),
        semiaxes=((.5,.5,.5),(.7,.7,.7),(.7,.7,.7)),quaternions=((.9,.1,.2,.3),(.8,-.2,.1,.3),(1.,0.,0.,0.)),
        angular_momenta=((.01,.02,.03),(-.02,.03,-.01),(.01,-.02,.02)))


def model():
    return DipoleAngles(((0,1,2,1),),((1,.4,.8),),((1,.3,.2,.1),(2,0.,0.,0.)))


def write_data(path,p,s=None,source=False):
    s=system() if s is None else s
    if not source:
        gaussian_data(path,gaussian_model(),s);text=path.read_text();start=text.index('Angle Coeffs');end=text.index('\n\nAtoms',start)
        label,k,target=p.coefficients[0]
        text=text[:start]+f'Angle Coeffs # dipole\n\n{label} {k:.17g} {target*180/pi:.17g}'+text[end:]
        text=text[:text.index('\nAngles')]+'\nAngles\n\n1 '+str(label)+' '+' '.join(str(i+1) for i in p.angles[0][:3])+'\n'
        path.write_text(text);return
    lines=['Dipole angle reference','','3 atoms','2 atom types',str(len(p.angles))+' angles',
        str(max(row[0] for row in p.coefficients))+' angle types','']
    lines += [f'0 {length:.17g} {axis}lo {axis}hi' for axis,length in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):lines.append(' '.join(map(str,s.cell.tilts))+' xy xz yz')
    lines+=['','Angle Coeffs # dipole','']+[f'{label} {k:.17g} {theta*180/pi:.17g}' for label,k,theta in p.coefficients]
    lines+=['','Atoms # hybrid','']
    for i,(label,x,shape,mu) in enumerate(zip(s.types,s.positions,s.semiaxes,p.space_dipoles(s)),1):
        lines.append(' '.join(map(str,(i,label,*x,2*shape[0],1.,0.,*mu,1))))
    lines+=['','Velocities','']+[' '.join(map(str,(i,*v,*omega))) for i,(v,omega) in enumerate(zip(s.velocities,s.spin_angular_velocities),1)]
    lines+=['','Angles','']+[' '.join(map(str,(i,label,*(pid+1 for pid in ids)))) for i,(*ids,label) in enumerate(p.angles,1)]
    path.write_text('\n'.join(lines)+'\n')


class DipoleAngleTests(TestCase):
    def test_closed_form_energy_force_torque_and_magnitude_invariance(self):
        for gamma in (0.,.2,.8,1.4,2.6,pi):
            p=replace(model(),dipoles=((1,0.,0.,2.),(2,0.,0.,0.)))
            s=replace(system(),positions=((2.,2.,2.),(2.+1.3*sin(gamma),2.,2.+1.3*cos(gamma)),(4.,3.,2.)),quaternions=((1.,0.,0.,0.),)*3)
            a=evaluate(s,(p,),virial=True);delta=cos(gamma)-cos(.8);slope=2*.4*delta
            self.assertAlmostEqual(a.energy,.4*delta*delta,delta=3e-16)
            self.assertAlmostEqual(a.torques[0][1],-slope*sin(gamma),delta=4e-16)
            angular_work=1.3*(a.forces[1][0]*cos(gamma)-a.forces[1][2]*sin(gamma))
            self.assertAlmostEqual(angular_work,slope*sin(gamma),delta=6e-16)
            self.assertAlmostEqual(sum(a.virial[:3]),0.,delta=4e-16)
            b=evaluate(s,(replace(p,dipoles=((1,0.,0.,.003),(2,0.,0.,0.))),),virial=True)
            self.assertEqual(a,b)
        # A nonzero energy at aligned, non-equilibrium orientation survives zero torque.
        self.assertGreater(evaluate(s,(p,)).energy,.1)

    def test_cartesian_rotation_and_all_nine_cell_derivatives(self):
        s,p=system(),model();a=evaluate(s,(p,),virial=True);h=2e-6
        for i,axis in product(range(3),range(3)):
            values=[];rotations=[]
            for sign in (-1,1):
                positions=[list(row) for row in s.positions];positions[i][axis]+=sign*h
                values.append(evaluate(replace(s,positions=positions),(p,)).energy)
                turn=[cos(h/2),0.,0.,0.];turn[axis+1]=sign*sin(h/2);q=list(s.quaternions);q[i]=multiply(turn,q[i])
                rotations.append(evaluate(replace(s,quaternions=q),(p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=5e-11)
            self.assertAlmostEqual(a.torques[i][axis],-(rotations[1]-rotations[0])/(2*h),delta=5e-11)
        tensor=dict(zip(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)),a.virial));tensor.update(zip(((1,0),(2,0),(2,1)),a.virial_lower))
        for first,second in product(range(3),repeat=2):
            energies=[]
            for sign in (-1,1):
                positions=tuple(tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row)) for row in s.positions)
                energies.append(evaluate(replace(s,positions=positions),(p,)).energy)
            self.assertAlmostEqual(tensor[first,second],-(energies[1]-energies[0])/(2*h),delta=5e-11)

    def test_global_angular_momentum_rotation_covariance_and_dummy(self):
        s,p=system(),model();a=evaluate(s,(p,),virial=True)
        orbital=cross(s.displacement(1,0),a.forces[1])
        for x,y in zip(orbital,a.torques[0]):self.assertAlmostEqual(x+y,0.,delta=1e-16)
        turn=quaternion((.3,.4,-.2,.7));rotated=replace(s,positions=tuple(to_space(turn,x) for x in s.positions),
            quaternions=tuple(multiply(turn,q) for q in s.quaternions),cell=None)
        other=evaluate(rotated,(p,))
        self.assertAlmostEqual(a.energy,other.energy,delta=2e-16)
        for field in ('forces','torques'):
            for before,after in zip(getattr(a,field),getattr(other,field)):
                for x,y in zip(to_space(turn,before),after):self.assertAlmostEqual(x,y,delta=2e-16)
        dummy=replace(s,positions=(*s.positions[:2],(8.,9.,7.)))
        self.assertEqual(evaluate(dummy,(p,),virial=True),a)
        wound=replace(s,positions=(s.positions[0],(s.positions[1][0]+10.,*s.positions[1][1:]),s.positions[2]))
        self.assertAlmostEqual(evaluate(wound,(p,)).energy,a.energy,delta=3e-16)

    def test_ordered_roles_signed_coefficients_and_reordered_state(self):
        s,p=system(),model();a=evaluate(s,(p,),virial=True)
        reverse=replace(p,angles=((2,1,0,1),),dipoles=((1,.3,.2,.1),(2,.2,.1,.3)))
        both=replace(p,angles=(*p.angles,*reverse.angles),dipoles=reverse.dipoles)
        expected=evaluate(s,(replace(p,dipoles=reverse.dipoles),reverse),virial=True)
        self.assertEqual(evaluate(s,(both,),virial=True),expected)
        negative=evaluate(s,(replace(p,coefficients=((1,-.4,.8),)),),virial=True)
        self.assertEqual(negative.energy,-a.energy)
        for x,y in zip(negative.torques,a.torques):self.assertEqual(x,tuple(-v for v in y))
        order=(2,0,1);reordered=replace(s,**{field:tuple(getattr(s,field)[i] for i in order) for field in
            ('ids','masses','positions','velocities','types','semiaxes','quaternions','angular_momenta')})
        b=evaluate(reordered,(p,),virial=True);self.assertEqual(b.energy,a.energy)
        for i,j in enumerate(order):self.assertEqual(b.forces[i],a.forces[j]);self.assertEqual(b.torques[i],a.torques[j])

    def test_source_import_serde_and_invalid_inputs(self):
        s,p=system(),model();self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'molecule.data';write_data(path,p)
            row=read_lammps_data(path).typed_coefficients('Angles','dipole')[0]
            for x,y in zip(row,p.coefficients[0]):self.assertAlmostEqual(x,y,delta=2e-16)
        for args in (dict(angles=((0,1,0,1),)),dict(angles=((0,1,2,2),)),dict(angles=((0,1,2,1),(0,1,2,1))),
                dict(coefficients=((1,float('inf'),.8),))):
            with self.assertRaises(ValueError):replace(p,**args)
        for state in (replace(s,positions=(s.positions[0],s.positions[0],s.positions[2])),replace(s,semiaxes=None,quaternions=None,angular_momenta=None)):
            with self.assertRaises(ValueError):evaluate(state,(p,))
        with self.assertRaises(ValueError):evaluate(s,(replace(p,dipoles=((1,0.,0.,0.),(2,0.,0.,0.))),))
        validate_topology(replace(p,angles=((0,1,2,19),),coefficients=((19,.4,.8),)),3)


@skipUnless(np is not None,'requires arrays extra')
class DipoleAngleRuns(TestCase):
    def test_spheres_bodies_all_baths_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for shape,control in product((system().semiaxes,((.4,.5,.7),)*3),({},dict(nvt=NoseHoover(.1,.3)),
                    dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                s=replace(system(),semiaxes=shape);p=model()
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,semiaxes=s.semiaxes,
                    quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=(p,),dt=.0002,steps=8,pressure=True,**control))
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                    for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                    self.assertEqual(a.extended_energy,b.extended_energy)

    def test_imported_protocol_both_forms_and_deleted_input(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,source=root/'molecule.data',root/'run.json';s,p=system(),model();write_data(data,p)
                params=dict(topology='system',lammps_coefficients='dipole',dipoles=p.dipoles)
                entries=dict(dipole_angles=params) if dictionary else [dict(params,style='dipole_angles')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.quaternions,b.quaternions);np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.torques,b.torques);self.assertEqual(a.extended_energy,b.extended_energy)
