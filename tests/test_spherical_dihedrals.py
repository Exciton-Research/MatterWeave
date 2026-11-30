"""Coupled angular work, ordered bending roles and smooth torsion limits."""

from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import SphericalDihedrals,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_cosine_impropers import system,write_data as improper_data,models as improper_models

try:
    import numpy as np
except ImportError:
    np=None


def models():
    rows=(((.4,2.,.3,1.,1.,.2,.5,1.5,.7,-.2),(-.2,1.,1.1,0.,2.,.3,1.,0.,0.,2.)),
        ((.7,1.,.4,0.,1.,pi/2,0.,1.,pi/2,0.),),
        ((.4,1.,1.2,1.,1.,pi/2,0.,1.,pi/2,0.),(.1,0.,0.,2.,1.,.7,1.,0.,0.,2.)),
        ((.3,.7,.4,1.,.5,.3,1.,1.2,.5,.8),))
    return tuple(SphericalDihedrals(((0,1,2,3,1),),((1,terms),)) for terms in rows)


def angular_state(phi=.9,theta1=1.1,theta2=1.4):
    s=system();x=((2.+1.1*cos(theta1),2.+1.1*sin(theta1),2.),(2.,2.,2.),(3.3,2.,2.),
        (3.3-1.2*cos(theta2),2.+1.2*sin(theta2)*cos(phi),2.+1.2*sin(theta2)*sin(phi)),s.positions[4])
    return replace(s,positions=x)


def angular_oracle(p,phi,t1,t2):
    energy=0.;derivatives=[0.,0.,0.]
    for amplitude,n,a,u,l,b,v,m,c,w in p.coefficients[0][1]:
        arguments=(n*(phi-a),l*(t1-b),m*(t2-c));frequencies=(n,l,m)
        factors=[offset-cos(arg) for offset,arg in zip((u,v,w),arguments)]
        energy+=amplitude*factors[0]*factors[1]*factors[2]
        for i in range(3):derivatives[i]+=amplitude*frequencies[i]*sin(arguments[i])*factors[(i+1)%3]*factors[(i+2)%3]
    return energy,tuple(derivatives)


def write_data(path,p,s=None):
    s=system() if s is None else s;improper_data(path,improper_models()[0],s);text=path.read_text()
    text=text.replace('impropers','dihedrals').replace('improper types','dihedral types').replace('Impropers','Dihedrals')
    start=text.index('Improper Coeffs');end=text.index('\n\nAtoms',start);lines=[]
    for label,terms in p.coefficients:
        values=[]
        for row in terms:
            row=list(row)
            for i in (2,5,8):row[i]*=180/pi
            values.extend(row)
        lines.append(str(label)+' '+str(len(terms))+' '+' '.join(format(v,'.17g') for v in values))
    text=text[:start]+'Dihedral Coeffs # spherical\n\n'+'\n'.join(lines)+text[end:]
    text=text[:text.index('\nDihedrals')]+'\nDihedrals\n\n'+'\n'.join(' '.join(map(str,(n,label,*(pid+1 for pid in ids)))) for n,(*ids,label) in enumerate(p.dihedrals,1))+'\n'
    text=text.replace('1 dihedrals',str(len(p.dihedrals))+' dihedrals').replace('1 dihedral types',str(max(row[0] for row in p.coefficients))+' dihedral types')
    path.write_text(text)


class SphericalDihedralTests(TestCase):
    def test_independent_generalized_angular_work(self):
        for p,phi,t1,t2 in product(models(),(.2,.9,2.3,5.1),(.4,1.1),(1.4,2.4)):
            s=angular_state(phi,t1,t2);a=evaluate(s,(p,),virial=True);energy,derivatives=angular_oracle(p,phi,t1,t2)
            self.assertAlmostEqual(a.energy,energy,delta=3e-15)
            directions=((0.,-1.2*sin(t2)*sin(phi),1.2*sin(t2)*cos(phi)),(-1.1*sin(t1),1.1*cos(t1),0.),
                (1.2*sin(t2),1.2*cos(t2)*cos(phi),1.2*cos(t2)*sin(phi)))
            for force,direction,slope in zip((a.forces[3],a.forces[0],a.forces[3]),directions,derivatives):
                self.assertAlmostEqual(sum(x*y for x,y in zip(force,direction)),-slope,delta=4e-15)

    def test_cartesian_all_affine_derivatives_and_momentum(self):
        h=1e-6;s=angular_state()
        for p in models():
            a=evaluate(s,(p,),virial=True)
            self.assertAlmostEqual(sum(a.virial[:3]),0.,delta=4e-15)
            for axis in range(3):self.assertAlmostEqual(sum(f[axis] for f in a.forces),0.,delta=4e-16)
            torque=[0.,0.,0.]
            for x,f in zip(s.positions,a.forces):
                cross=(x[1]*f[2]-x[2]*f[1],x[2]*f[0]-x[0]*f[2],x[0]*f[1]-x[1]*f[0])
                for axis in range(3):torque[axis]+=cross[axis]
            for value in torque:self.assertAlmostEqual(value,0.,delta=2e-15)
            for i,axis in product(range(5),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-10)
            index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for first,second in product(range(3),repeat=2):
                energies=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
                self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=4e-10)

    def test_smooth_sine_weighted_limits_and_genuine_cusps(self):
        p=models()[1];h=1e-6
        for t1,t2 in ((0.,1.4),(pi,1.4),(0.,0.)):
            s=angular_state(theta1=t1,theta2=t2)
            # Exact collinearity, rather than sin(pi) roundoff.
            x=list(s.positions)
            if t1 in (0.,pi):x[0]=(2.+(1.1 if t1==0. else -1.1),2.,2.)
            if t2==0.:x[3]=(2.1,2.,2.)
            s=replace(s,positions=x);a=evaluate(s,(p,))
            for i,axis in product(range(4),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=2e-10)
        for row,theta1,theta2 in (((.7,1.,.4,0.,1.,pi/2,0.,0.,0.,2.),0.,1.4),
                ((.7,1.,.4,0.,0.,0.,2.,1.,pi/2,0.),1.1,0.)):
            one=replace(p,coefficients=((1,(row,)),));s=angular_state(theta1=theta1,theta2=theta2);x=list(s.positions)
            if not theta1:x[0]=(3.1,2.,2.)
            if not theta2:x[3]=(2.1,2.,2.)
            s=replace(s,positions=x);a=evaluate(s,(one,))
            for i,axis in product(range(4),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),(one,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-10)
        with self.assertRaises(ValueError):evaluate(angular_state(theta1=0.),(models()[2],))
        with self.assertRaises(ValueError):evaluate(angular_state(phi=0.),(models()[3],))
        with self.assertRaises(ValueError):evaluate(angular_state(theta1=0.),(models()[0],))

    def test_pure_bends_constants_ordered_roles_and_winding(self):
        p=SphericalDihedrals(((0,1,2,3,1),),((1,((.3,0.,0.,2.,1.,0.,1.,0.,0.,2.),)),))
        self.assertEqual(evaluate(angular_state(theta1=0.),(p,)).forces,((0.,)*3,)*5)
        constant=replace(p,coefficients=((1,((.1,0.,0.,2.,0.,0.,3.,0.,0.,4.),)),))
        self.assertAlmostEqual(evaluate(replace(system(),positions=((2.,)*3,)*5),(constant,)).energy,.6,delta=2e-16)
        s=angular_state();p=models()[0];other=replace(p,dihedrals=((3,2,1,0,1),));both=replace(p,dihedrals=(*p.dihedrals,*other.dihedrals))
        self.assertAlmostEqual(evaluate(s,(both,)).energy,evaluate(s,(p,other)).energy,delta=2e-16)
        self.assertNotAlmostEqual(evaluate(s,(p,)).energy,evaluate(s,(other,)).energy)
        x=list(s.positions);x[0]=(x[0][0]+s.cell.lengths[0],*x[0][1:])
        self.assertAlmostEqual(evaluate(replace(s,positions=x),(p,)).energy,evaluate(s,(p,)).energy,delta=3e-15)
        high=replace(p,coefficients=((1,((1e-18,1e18,.3,1.,0.,0.,2.,0.,0.,2.),)),))
        state=angular_state(phi=pi/2);a=evaluate(state,(high,));direction=(0.,-1.2*sin(1.4),0.)
        self.assertAlmostEqual(sum(x*y for x,y in zip(a.forces[3],direction)),-sin(1e18*(pi/2-.3)),delta=2e-14)

    def test_source_import_serde_and_invalid_terms(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'molecule.data'
            for p in models():
                write_data(path,p);rows=read_lammps_data(path).typed_coefficients('Dihedrals','spherical')
                for a,b in zip(rows[0][1],p.coefficients[0][1]):
                    for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=3e-16)
                self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for change in (dict(coefficients=((1,()),)),dict(coefficients=((1,((1.,2.),)),)),dict(dihedrals=((0,1,2,2,1),)),dict(dihedrals=((0,1,2,3,2),))):
            with self.assertRaises(ValueError):replace(models()[0],**change)


@skipUnless(np is not None,'requires arrays extra')
class SphericalDihedralRuns(TestCase):
    def test_baths_finite_particles_and_exact_continuations(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for p in models()[:3]:
                s=replace(angular_state(),cell=Cell(system().cell.lengths))
                for geometry,controls in product(({},dict(radii=(.2,)*5),dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_imported_both_protocol_forms_and_deleted_inputs(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for p,dictionary in product(models()[:3],(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,source=root/'molecule.data',root/'run.json';write_data(data,p,angular_state())
                params=dict(topology='system',lammps_coefficients='spherical');entries=dict(spherical_dihedrals=params) if dictionary else [dict(params,style='spherical_dihedrals')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0001,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
