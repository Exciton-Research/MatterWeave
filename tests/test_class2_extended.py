"""Sixth-order bending and bounded dissociation cross terms."""

from dataclasses import replace
from itertools import product
import json
from math import cos,exp,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Class2P6Angles,Class2XEAngles,Class2XEDihedrals,State,evaluate,read_lammps_data
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate
from tests.test_class2 import state

try:
    import numpy as np
except ImportError:
    np=None


SCHEMAS={
    Class2P6Angles:('class2/p6','Angles',(0,),
        (('bond_bond','BondBond','bb',()),('bond_angle','BondAngle','ba',()))),
    Class2XEAngles:('class2xe','Angles',(0,),
        (('bond_bond','BondBond','bb',()),('bond_angle','BondAngle','ba',()))),
    Class2XEDihedrals:('class2xe','Dihedrals',(1,3,5),
        (('middle_bond_torsion','MiddleBondTorsion','mbt',()),('end_bond_torsion','EndBondTorsion','ebt',()),
         ('angle_torsion','AngleTorsion','at',(6,7)),('angle_angle_torsion','AngleAngleTorsion','aat',(1,2)),
         ('bond_bond13','BondBond13','bb13',())))}


def models():
    return (Class2P6Angles(((0,1,2,1),(3,2,1,2)),((1,1.8,2.,-.3,.15,.08,.04),(2,1.6,1.,.2,.12,-.03,.05)),
        bond_bond=((1,.3,1.,1.1),(2,-.2,.9,1.2)),bond_angle=((1,.2,-.1,1.,1.1),(2,.15,.3,.9,1.2))),
        Class2XEAngles(((0,1,2,1),(3,2,1,2)),((1,1.8,2.,-.3,.15),(2,1.6,1.,.2,.12)),
            bond_bond=((1,.3,1.2,1.,1.1),(2,-.2,.8,.9,1.2)),
            bond_angle=((1,.2,-.1,.9,1.3,1.,1.1),(2,.15,.3,1.1,.7,.9,1.2))),
        Class2XEDihedrals(((0,1,2,3,1),),((1,.2,.3,.15,-.4,.05,.2),),
            middle_bond_torsion=((1,1.2,.2,-.1,.15,1.1),),
            end_bond_torsion=((1,.8,1.1,.1,-.2,.3,-.1,.15,.05,1.,1.2),),
            angle_torsion=((1,.1,.2,-.1,.15,-.2,.25,1.8,1.6),),
            angle_angle_torsion=((1,.3,1.9,1.7),),bond_bond13=((1,-.2,.9,1.,1.2),)))


def convert(row,angles):
    return (row[0],*(v*180./pi if i in angles else v for i,v in enumerate(row[1:])))


def torsion_reference(r1,r2,r3,phi):
    """Independent energy and endpoint work for two perpendicular bond angles."""
    m=models()[2]
    s=State(range(4),(1.,)*4,((r1,0.,0.),(0.,0.,0.),(0.,r2,0.),
        (r3*cos(phi),r2,-r3*sin(phi))),((0.,)*3,)*4)
    c=tuple(cos(n*phi) for n in (1,2,3));dc=tuple(-n*sin(n*phi) for n in (1,2,3))
    dot=lambda a,b:sum(v*w for v,w in zip(a,b))
    coeff=m.coefficients[0][1:]
    energy=sum(k*(1-cos(n*phi-phase)) for n,(k,phase) in enumerate(zip(coeff[::2],coeff[1::2]),1))
    torque=sum(n*k*sin(n*phi-phase) for n,(k,phase) in enumerate(zip(coeff[::2],coeff[1::2]),1))
    alpha,*a,reference=m.middle_bond_torsion[0][1:];factor=1-exp(-alpha*(r2-reference))
    energy+=factor*dot(a,c);torque+=factor*dot(a,dc)
    row=m.end_bond_torsion[0][1:];alpha1,alpha3=row[:2]
    e1,e3=exp(-alpha1*(r1-row[8])),exp(-alpha3*(r3-row[9]))
    energy+=(1-e1)*dot(row[2:5],c)+(1-e3)*dot(row[5:8],c)
    torque+=(1-e1)*dot(row[2:5],dc)+(1-e3)*dot(row[5:8],dc)
    radial=alpha1*e1*dot(row[2:5],c)
    row=m.angle_torsion[0][1:]
    for k in range(2):
        factor=pi/2-row[6+k];energy+=factor*dot(row[3*k:3*k+3],c);torque+=factor*dot(row[3*k:3*k+3],dc)
    amplitude,t1,t2=m.angle_angle_torsion[0][1:];factor=amplitude*(pi/2-t1)*(pi/2-t2)
    energy+=factor*cos(phi);torque-=factor*sin(phi)
    amplitude,alpha,target1,target3=m.bond_bond13[0][1:]
    first,last=exp(-alpha*(r1-target1)),exp(-alpha*(r3-target3))
    energy+=amplitude*(1-first)*(1-last);radial+=amplitude*alpha*first*(1-last)
    return s,m,energy,(-radial,-torque/r1)


def write_data(path,m,s=None):
    s=state() if s is None else s
    style,kind,angles,groups=SCHEMAS[type(m)];rows=getattr(m,kind.lower())
    text='Extended Class II\n\n4 atoms\n2 atom types\n'+str(len(rows))+' '+kind.lower()+'\n'+\
        str(max(row[-1] for row in rows))+' '+kind[:-1].lower()+' types\n\n'+\
        '0 8 xlo xhi\n0 8 ylo yhi\n0 8 zlo zhi\n\nMasses\n\n1 1\n2 2\n\nAtoms # full\n\n'
    text+='\n'.join(str(i+1)+' 1 '+str(s.types[i])+' 0 '+' '.join(format(v,'.17g') for v in x) for i,x in enumerate(s.positions))
    text+='\n\nVelocities\n\n'+'\n'.join(str(i+1)+' '+' '.join(format(v,'.17g') for v in x) for i,x in enumerate(s.velocities))
    text+='\n\n'+kind+'\n\n'+'\n'.join(str(i+1)+' '+str(row[-1])+' '+' '.join(str(v+1) for v in row[:-1]) for i,row in enumerate(rows))
    for field,section,indices in (('coefficients',kind[:-1],angles),)+tuple((f,section,indices) for f,section,token,indices in groups):
        if not getattr(m,field):continue
        text+='\n\n'+section+' Coeffs\n\n'+'\n'.join(' '.join(format(v,'.17g') for v in convert(row,indices)) for row in getattr(m,field))
    path.write_text(text+'\n')


class ExtendedClass2Physics(TestCase):
    def test_independent_perpendicular_torsion_energy_and_endpoint_work(self):
        for r1,r2,r3,phi in product((.8,2.),(.9,1.7),(.7,2.3),(-1.1,.4,2.2)):
            s,m,energy,force=torsion_reference(r1,r2,r3,phi);actual=evaluate(s,(m,))
            self.assertAlmostEqual(actual.energy,energy,delta=4e-16)
            self.assertAlmostEqual(actual.forces[0][0],force[0],delta=4e-16)
            self.assertAlmostEqual(actual.forces[0][2],force[1],delta=4e-16)
    def test_independent_angle_polynomial_and_exponential_limits(self):
        theta=1.1;r1,r2=1.2,.9
        s=State((0,1,2),(1.,)*3,((r1,0.,0.),(0.,0.,0.),(r2*cos(theta),r2*sin(theta),0.)),((0.,)*3,)*3)
        for cls,coeffs in ((Class2P6Angles,(.9,.8,-.1,.2,.04,.03)),(Class2XEAngles,(.9,.8,-.1,.2))):
            cross=dict(bond_bond=((1,.4,1.,1.),),bond_angle=((1,.3,-.2,1.,1.),)) if cls is Class2P6Angles else\
                dict(bond_bond=((1,.4,1.3,1.,1.),),bond_angle=((1,.3,-.2,.8,1.1,1.,1.),))
            m=cls(((0,1,2,1),),((1,*coeffs),),**cross);r=evaluate(s,(m,))
            d=theta-coeffs[0];energy=sum(k*d**n for n,k in enumerate(coeffs[1:],2));angular=sum(n*k*d**(n-1) for n,k in enumerate(coeffs[1:],2))
            if cls is Class2P6Angles:
                a,b=r1-1,r2-1;coupling=.3*a-.2*b
                energy+=.4*a*b+coupling*d;radial=.4*b+.3*d
            else:
                a,b=1-exp(-1.3*(r1-1)),1-exp(-1.3*(r2-1))
                coupling=.3*(1-exp(-.8*(r1-1)))-.2*(1-exp(-1.1*(r2-1)))
                energy+=.4*a*b+coupling*d;radial=.4*1.3*exp(-1.3*(r1-1))*b+.3*.8*exp(-.8*(r1-1))*d
            angular+=coupling
            self.assertAlmostEqual(r.energy,energy,delta=2e-16)
            self.assertAlmostEqual(r.forces[0][0],-radial,delta=3e-16)
            self.assertAlmostEqual(r.forces[0][1],angular/r1,delta=3e-16)
        m=Class2XEAngles(((0,1,2,1),),((1,theta,0.,0.,0.),),bond_bond=((1,.4,1.3,1.,1.),))
        s=replace(s,positions=((1e4,0.,0.),(0.,0.,0.),(1e4*cos(theta),1e4*sin(theta),0.)))
        r=evaluate(s,(m,));self.assertEqual(r.energy,.4);self.assertEqual(r.forces,((0.,)*3,)*3)
        from matterweave.class2_extended import _stretch
        value,slope=_stretch(1e-20,0.,1.3)
        self.assertAlmostEqual(value/1e-20,1.3,delta=2e-16);self.assertEqual(slope,1.3)

    def test_all_cartesian_and_affine_derivatives(self):
        s=state();h=1e-6
        for m in models():
            result=evaluate(s,(m,),virial=True)
            for i,a in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(v) for v in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(m,)).energy)
                self.assertAlmostEqual(result.forces[i][a],-(values[1]-values[0])/(2*h),delta=2e-9)
            indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    x=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    values.append(evaluate(replace(s,positions=x,cell=cell),(m,)).energy)
                self.assertAlmostEqual(result.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=3e-9)
            for a in range(3):self.assertAlmostEqual(sum(f[a] for f in result.forces),0.,delta=5e-16)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(m)))),m)

    def test_import_coefficients_and_validation(self):
        with TemporaryDirectory() as tmp:
            for m in models():
                style,kind,angles,groups=SCHEMAS[type(m)];path=Path(tmp)/'molecule.data';write_data(path,m)
                data=read_lammps_data(path);p=type(m)(**{kind.lower():data.rows(kind)},**data.class2_parameters(kind,style))
                for name in ('coefficients',)+tuple(g[0] for g in groups):
                    for a,b in zip(getattr(m,name),getattr(p,name)):
                        for v,w in zip(a,b):self.assertAlmostEqual(v,w,delta=5e-16)
                self.assertAlmostEqual(evaluate(replace(data.state,ids=range(4)),(p,)).energy,evaluate(state(),(m,)).energy,delta=1e-15)
        for m in models():
            with self.assertRaises(ValueError):replace(m,coefficients=())
            with self.assertRaises(ValueError):replace(m,coefficients=(m.coefficients[0][:-1],))
            with self.assertRaises(ValueError):evaluate(replace(state(),ids=(7,8,9,10)),(m,))
        m=models()[1]
        with self.assertRaises(ValueError):replace(m,bond_bond=((1,.2,-1.,1.,1.),))
        with self.assertRaises(ValueError):replace(models()[2],end_bond_torsion=((1,-1.,1.,.1,.2,.3,.1,.2,.3,1.,1.),))


@skipUnless(np is not None,'requires arrays extra')
class ExtendedClass2Runs(TestCase):
    def test_all_models_point_sphere_body_baths_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=state()
        with TemporaryDirectory() as tmp:
            for m in models():
                for geometry in ({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                    for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),
                            dt=.0005,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                        for a,b in zip(actual,frames[2:]):
                            for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_imported_system_staged_restart(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for m in models():
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';source=root/'run.json';write_data(data,m)
                style=SCHEMAS[type(m)][0];native=potential_spec(m)['style']
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name,atom_style='full'),
                    potentials=[dict(style=native,topology='system',lammps_coefficients=style)],dt=.0005,
                    stages=[dict(name='free',steps=3),dict(name='warm',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames)-2)
                for a,b in zip(actual,frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.extended_energy,b.extended_energy)
