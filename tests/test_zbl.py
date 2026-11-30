"""Switched collision kernels, precise cutoff limits, type mixing and restart."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import ulp,nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ZBL,ZBLMixture,RadialMixture,SpecialBonds,PeriodicImages,ImageSpecialBonds,Cell,State,evaluate,read_lammps_data
from matterweave.native import potential_from_spec,potential_spec
from matterweave.cell_basis import canonical_cell,rotate
from tests.test_particle_expressions import system

try:
    import numpy as np
except ImportError:
    np=None


def decimal_reference(p,r):
    with localcontext() as ctx:
        ctx.prec=100
        z1,z2,inner,outer,c,length,r=map(Decimal.from_float,map(float,
            (p.z1,p.z2,p.inner,p.cutoff,p.coulomb_constant,p.angstrom,r)))
        inverse=((z1.ln()*Decimal.from_float(.23)).exp()+(z2.ln()*Decimal.from_float(.23)).exp())/(Decimal.from_float(.46850)*length)
        def kernel(x):
            value=Decimal(0);first=Decimal(0);second=Decimal(0)
            for coeff,decay in ((.18175,3.19980),(.50986,.94229),(.28022,.40290),(.02817,.20162)):
                coeff,decay=map(Decimal.from_float,(coeff,decay));rate=decay*inverse
                term=c*z1*z2/x*coeff*(-rate*x).exp();slope=rate+1/x
                value+=term;first-=term*slope;second+=term*(slope*slope+1/(x*x))
            return value,first,second
        if r>=outer:return 0.,0.
        v,first,_=kernel(r);e,ep,epp=kernel(outer);d=outer-inner
        a=(-3*ep+d*epp)/(d*d);b=(2*ep-d*epp)/(d*d*d)
        value=v-e+d*ep/2-d*d*epp/12;force=-first
        if r>inner:
            t=r-inner;value+=t**3*(a/3+b*t/4);force-=t*t*(a+b*t)
        return float(value),float(force)


def mixture(override=False,**kwargs):
    rows=((1,1,6.,6.),(2,2,8.,8.))
    if override:rows+=((1,2,7.,9.),)
    return ZBLMixture(rows,inner=1.,cutoff=3.2,**kwargs)


def write_data(path,p,*,diagonal=False):
    s=system();coefficients='\n'.join(' '.join(map(str,(a,z1,z2) if diagonal else (a,b,z1,z2)))
        for a,b,z1,z2 in p.coefficients)
    atoms='\n'.join(' '.join(map(str,(i+1,1,t,0.,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions)))
    velocities='\n'.join(' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities))
    path.write_text('Switched collision import\n\n4 atoms\n2 atom types\n0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n'
        '\nMasses\n\n1 1\n2 2\n\n'+('Pair Coeffs' if diagonal else 'PairIJ Coeffs')+' # zbl\n\n'+coefficients+
        '\n\nAtoms # full\n\n'+atoms+'\n\nVelocities\n\n'+velocities+'\n')


class CollisionPairPhysics(TestCase):
    def test_independent_switch_polynomial_and_precise_outer_limits(self):
        for p in (ZBL(6.,8.,1.,3.),ZBL(1.,92.,.5,2.),ZBL(6.,8.,2.999999,3.),
                ZBL(6.,8.,.1,.3,coulomb_constant=230.7078669,angstrom=.1)):
            points=(p.inner*.6,p.inner,(p.inner+p.cutoff)/2,nextafter(p.cutoff,0.),
                p.cutoff*(1-1e-8),p.cutoff*(1-1e-12),p.cutoff,p.cutoff*1.1)
            for r in points:
                actual=p.radial(r);expected=decimal_reference(p,r)
                for a,e in zip(actual,expected):
                    if e:self.assertAlmostEqual(a/e,1.,delta=5e-13)
                    else:self.assertEqual(a,0.)
        p=ZBL(6,8,1,3);step=1e-4
        for r in (p.inner,p.cutoff):
            left=p.radial(r-step);mid=p.radial(r);right=p.radial(r+step)
            self.assertLess(abs(left[0]-mid[0]),step*(abs(mid[1])+1.))
            self.assertLess(abs(right[0]-mid[0]),step*(abs(mid[1])+1.))
        self.assertGreater(p.radial(nextafter(3.,0.))[0],0.)

    def test_type_mixing_explicit_cross_nuclei_and_portable_specs(self):
        for override in (False,True):
            p=mixture(override);child=p._table._parameters[1,2]
            self.assertEqual((child.z1,child.z2),(7.,9.) if override else (6.,8.))
            self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
        p=mixture(True);reverse=replace(p,coefficients=((1,1,6,6),(2,2,8,8),(2,1,9,7)))
        self.assertEqual(p,reverse)
        for coefficients in ((),((1,2,6,8),),((1,1,6,8),),((1,1,-6,-6),),((1,1,6,6),(1,1,6,6))):
            with self.assertRaises(ValueError):ZBLMixture(coefficients)
        for params in (dict(inner=0.),dict(inner=3.),dict(z1=0.),dict(angstrom=0.),dict(coulomb_constant=0.)):
            with self.assertRaises(ValueError):ZBL(**params)
        with self.assertRaises(ValueError):ZBL().radial(0.)

    def test_cartesian_all_affine_work_weights_and_generic_radial_composition(self):
        s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6
        special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6))
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for p in (ZBL(6,8,1,3.2,special_bonds=special),mixture(True,special_bonds=special)):
            actual=evaluate(s,(p,),virial=True)
            for i,a in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(actual.forces[i][a],-(values[1]-values[0])/(2*h),delta=2e-9)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    values.append(evaluate(replace(s,positions=tuple(rotate(rotation,transform(row)) for row in s.positions),cell=cell),(p,)).energy)
                self.assertAlmostEqual(actual.virial[indices[tuple(sorted((a,b)))]],-(values[1]-values[0])/(2*h),delta=3e-9)
        p=ZBL(6,8,1,3);self.assertEqual(RadialMixture(((1,1,dict(potential_spec(p))),)).pairs[0][2],p)

    def test_primitive_self_images_and_resolved_exclusions(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3));p=ZBL(6,8,1,2.8)
        actual=evaluate(s,(PeriodicImages(p),),virial=True);energy,force=decimal_reference(p,2.)
        # Exponentials and the cutoff polynomial accumulate several float
        # rounding steps before the independently computed 100-digit target.
        self.assertAlmostEqual(actual.energy,3*energy,delta=8*ulp(3*energy));self.assertEqual(actual.forces,((0.,)*3,))
        for value in actual.virial[:3]:self.assertAlmostEqual(value,2*force,delta=8*ulp(2*force))
        excluded=PeriodicImages(p,image_special_bonds=ImageSpecialBonds(((0,0,1,0,0),),lj=(0.,)*3))
        self.assertAlmostEqual(evaluate(s,(excluded,)).energy,2*energy,delta=8*ulp(2*energy))

    def test_diagonal_and_explicit_pairij_source_import(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'system.data'
            for diagonal in (False,True):
                p=mixture(not diagonal);write_data(path,p,diagonal=diagonal)
                rows=read_lammps_data(path).pair_coefficients('zbl')
                self.assertEqual(ZBLMixture(rows,inner=p.inner,cutoff=p.cutoff),p)
                path.write_text(path.read_text().replace('1 6.0 6.0','1 6.0') if diagonal else
                    path.read_text().replace('1 1 6.0 6.0','1 1 6.0'))
                with self.assertRaises(ValueError):read_lammps_data(path).pair_coefficients('zbl')


@skipUnless(np is not None,'requires arrays extra')
class CollisionPairRuns(TestCase):
    def test_all_geometries_baths_and_exact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for p in (ZBL(6,8,1,3.2),mixture(True)):
                for geometry in ({},dict(radii=s.radii,angular_velocities=((.1,.2,.3),)*4),
                        dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
                    for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),
                            dt=.0002,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                        for a,b in zip(actual,frames[2:]):
                            for name in ('positions','velocities','forces','radii','quaternions','angular_momenta','angular_velocities','torques'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_source_coefficients_and_protocol_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';source=root/'run.json';write_data(data,mixture(True))
                params=dict(lammps_coefficients='zbl',inner=1.,cutoff=3.2)
                entries=dict(zbl_mixture=params) if dictionary else [dict(params,style='zbl_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source)
                self.assertEqual(run.potentials,(mixture(True),))
                data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
