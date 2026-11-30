"""Independent MOF-FF radial laws, full work, endpoint cores and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,erf,exp,hypot,pi,sin,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (DampedBuckingham,MOFFFPairs,CosineBuckinghamAngles,Cell,State,evaluate,PeriodicImages,
    RadialMixture,SpecialBonds,NoseHoover,IsotropicNPT,Langevin,read_lammps_data)
from matterweave.mofff import _gaussian,_switch
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np=None


def model(method='dsf',smooth=.7,coulomb_smooth=1.):
    return MOFFFPairs(((1,1,1.2,2.,.12,.4,.7,3.),(1,2,1.4,1.8,.2,.6,.9,3.2),(2,2,1.1,2.2,.15,.5,.8,2.8)),cutoff=3.,smooth=smooth,
        method=method,coulomb_cutoff=3.4,coulomb_smooth=coulomb_smooth,alpha=.5,kmax=9)


def system():
    return State(range(4),(1.,)*4,((2.,2.,2.),(3.1,2.1,2.),(2.4,3.2,2.3),(4.1,3.,2.8)),
        ((.03,.02,-.01),(-.01,.03,.02),(.02,-.02,.01),(-.03,-.01,-.02)),Cell((8.,9.,10.),(.3,-.2,.4)),types=(1,2,1,2),charges=(.3,-.2,.1,-.2))


def angle(smooth=.7):
    return CosineBuckinghamAngles(((0,1,2,1),),((1,.4,3,.6),),model(smooth=smooth).coefficients,cutoff=3.,smooth=smooth)


def decimal_radial(p,r):
    with localcontext() as ctx:
        ctx.prec=90;r=Decimal(r);a,k,c,d,cut,smooth=map(Decimal,(p.amplitude,p.decay,p.dispersion,p.damping,p.cutoff,p.smooth))
        rep=a*(-k*r).exp();den=r**14+d;attraction=c*r**8/den;value=rep-attraction;force=k*rep+c*r**7*(8*d-6*r**14)/den**2
        if smooth<1 and r>smooth*cut:
            if r>=cut:return 0.,0.
            # Independent expanded polynomial in the normalized coordinate.
            x=(r-smooth*cut)/(cut*(1-smooth));s=1-10*x**3+15*x**4-6*x**5;ds=(-30*x**2+60*x**3-30*x**4)/(cut*(1-smooth))
            value,force=value*s,force*s-value*ds
        return float(value),float(force)


def gaussian_series(alpha,r):
    with localcontext() as ctx:
        ctx.prec=90;a=Decimal(alpha);q=Decimal(r);x=a*q;term=Decimal(1);energy=Decimal(1);force=Decimal(0)
        for n in range(1,500):
            term*=-x*x/n;energy+=term/(2*n+1);force-=2*n*term/(2*n+1)
            if abs(term)<Decimal('1e-85'):break
        rootpi=Decimal('3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825').sqrt()
        scale=2*a/rootpi;return float(scale*energy),float(scale*force/q) if q else 0.


def write_data(path,s=None,p=None,angular=None):
    s=system() if s is None else s;p=model() if p is None else p
    rows=['MOF-FF data','',f'{len(s.ids)} atoms','2 atom types']
    if angular:rows+=['2 bonds','1 bond types','1 angles','1 angle types']
    rows+=['']+[f'0 {length:.17g} {axis}lo {axis}hi' for axis,length in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):rows+=[' '.join(map(str,s.cell.tilts))+' xy xz yz']
    rows+=['','Masses','','1 1','2 1','','PairIJ Coeffs # buck6d/coul/gauss/'+p.method,'']
    rows+=[' '.join(format(v,'.17g') for v in row) for row in p.coefficients]
    if angular:
        rows+=['','Bond Coeffs # harmonic','','1 0 1','','Angle Coeffs # cosine/buck6d','']
        rows+=[' '.join(format(v,'.17g') for v in (label,k,m,phase*180/pi)) for label,k,m,phase in angular.coefficients]
    rows+=['','Atoms # full','']
    rows+=[' '.join(map(str,(i+1,1,t,q,*x))) for i,(t,q,x) in enumerate(zip(s.types,s.charges,s.positions))]
    rows+=['','Velocities','']+[' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities)]
    if angular:rows+=['','Bonds','','1 1 1 2','2 1 2 3','','Angles','','1 1 1 2 3']
    path.write_text('\n'.join(rows)+'\n')


class MOFFFPhysics(TestCase):
    def test_high_precision_damped_dispersion_switch_and_soft_core(self):
        for smooth,damping in product((0.,.7,.99,1.),(.4,1e-100,1e100)):
            p=DampedBuckingham(damping=damping,smooth=smooth)
            for r in (.0001,.2,.9,1.,2.1,2.7,2.999999):
                actual=p.radial(r);expected=decimal_radial(p,r)
                for a,b in zip(actual,expected):self.assertAlmostEqual(a,b,delta=4e-15*max(1.,abs(b)))
        p=DampedBuckingham(amplitude=0.);self.assertEqual(p.radial(0.),(0.,0.))
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        self.assertEqual(evaluate(s,(p,)).forces,((0.,)*3,)*2)
        with self.assertRaises(ValueError):evaluate(s,(DampedBuckingham(),))
        self.assertGreater(p.radial(1e-10)[1],0.)
        # The inverse-power damping in source is D/r^14, giving an r^8 core.
        value,_=p.radial(1e-8);self.assertAlmostEqual(value/(-p.dispersion/p.damping*1e-64),1.,delta=5e-14)
        extreme=DampedBuckingham(amplitude=0.,dispersion=1e300,damping=1e300,cutoff=2.,smooth=1.)
        self.assertAlmostEqual(extreme.radial(1e-20)[0]/-1e-160,1.,delta=2e-13)

        underflow=DampedBuckingham(amplitude=0.,dispersion=1e70,damping=1.,smooth=1.)
        self.assertEqual(underflow.radial(1e-50)[0],0.)
        self.assertAlmostEqual(underflow.radial(1e-50)[1]/8e-280,1.,delta=2e-13)
        steep=DampedBuckingham(amplitude=1.,decay=1e308,dispersion=0.,smooth=1.)
        with localcontext() as ctx:
            ctx.prec=90;expected=float(Decimal(steep.decay)*(-Decimal(steep.decay)*Decimal(8e-306)).exp())
        self.assertEqual(steep.radial(8e-306)[0],0.)
        self.assertAlmostEqual(steep.radial(8e-306)[1]/expected,1.,delta=2e-13)

    def test_gaussian_independent_series_at_overlap_and_radial_work(self):
        for alpha,r in product((0.,.7,1.3),(0.,1e-200,1e-8,.01,.1,.8,2.,3.4)):
            for a,b in zip(_gaussian(alpha,r),gaussian_series(alpha,r)):self.assertAlmostEqual(a,b,delta=3e-15)
        tiny=_gaussian(.7,1e-200)[1];self.assertAlmostEqual(tiny/(4*.7**3/(3*sqrt(pi))*1e-200),1.,delta=3e-16)
        s=system();h=2e-6
        for method,smooth,coul in (('dsf',.7,1.),('long',.7,1.),('long',.7,.6)):
            p=model(method,smooth,coul);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=3e-10)
            self.affine(p,s,a,h)

    def affine(self,p,s,a,h=2e-6):
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for first,second in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                values.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-(values[1]-values[0])/(2*h),delta=4e-10)

    def test_special_weights_gaussian_long_smoothing_is_conservative(self):
        s=system();s=replace(s,positions=((1.,2.,2.),(3.5,2.2,2.),(2.,3.8,2.),(4.1,3.,2.8)))
        special=SpecialBonds(((0,1),(1,2)),(.2,.4,.7),(.3,.6,.9))
        for method,coul in (('dsf',1.),('long',1.),('long',.6)):
            p=replace(model(method,coulomb_smooth=coul),special_bonds=special);a=evaluate(s,(p,),virial=True);h=2e-6
            x=[list(row) for row in s.positions];x[0][0]+=h;ep=evaluate(replace(s,positions=x),(p,)).energy;x[0][0]-=2*h;em=evaluate(replace(s,positions=x),(p,)).energy
            self.assertAlmostEqual(a.forces[0][0],-(ep-em)/(2*h),delta=2e-10);self.affine(p,s,a)
        dimer=State((0,1),(1.,)*2,((0.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2,types=(1,1),charges=(.2,-.2))
        disabled=replace(model(),special_bonds=SpecialBonds(((0,1),),(0.,)*3,(0.,)*3))
        self.assertEqual(evaluate(dimer,(disabled,)).energy,0.)
        self.assertEqual(evaluate(dimer,(disabled,)).forces,((0.,)*3,)*2)
        p=replace(model('long'),coefficients=tuple((a,b,0.,k,c,d,g,r) for a,b,A,k,c,d,g,r in model().coefficients));x=list(s.positions);x[1]=x[0]
        a=evaluate(replace(s,positions=x),(p,));self.assertTrue(all(abs(v)<1 for row in a.forces for v in row))

    def test_cosine_endpoint_core_gradients_and_collinear_stationarity(self):
        s=replace(system(),charges=(0.,)*4);p=angle();a=evaluate(s,(p,),virial=True);h=2e-6
        for i,axis in product(range(4),range(3)):
            values=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=4e-10)
        self.affine(p,s,a)
        s=replace(s,positions=((1.,2.,2.),(2.,2.,2.),(3.,2.,2.),(5.,5.,5.)))
        for phase in (0.,pi,2*pi):
            self.assertTrue(isinstance(evaluate(s,(replace(p,coefficients=((1,.4,3,phase),)),)).energy,float))
        with self.assertRaises(ValueError):evaluate(s,(p,))
        zero=replace(p,coefficients=((1,0.,3,.6),));self.assertEqual(evaluate(s,(zero,)).forces[1],(0.,)*3)

    def test_imports_serialization_mixtures_images_and_domains(self):
        for p in (DampedBuckingham(),model(),model('long'),angle()):self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        p=DampedBuckingham();table=RadialMixture(((1,1,p),));s=replace(system(),types=(1,)*4,charges=(0.,)*4)
        self.assertEqual(evaluate(s,(table,)),evaluate(s,(p,)))
        for method in ('dsf','long'):
            p=model(method)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'molecule.data';write_data(path,p=p,angular=angle());data=read_lammps_data(path)
                self.assertEqual(data.pair_coefficients('buck6d/coul/gauss/'+method),p.coefficients)
                for x,y in zip(data.typed_coefficients('Angles','cosine/buck6d')[0],angle().coefficients[0]):self.assertAlmostEqual(x,y,delta=3e-16)
        primitive=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.5,)*3),charges=(0.,))
        p=PeriodicImages(model());a=evaluate(primitive,(p,),virial=True);self.assertEqual(a.forces,((0.,)*3,));self.affine(p,primitive,a)
        for params in (dict(smooth=1.1),dict(damping=-1.),dict(decay=0.)):
            with self.assertRaises(ValueError):DampedBuckingham(**params)
        for params in (dict(method='other'),dict(kmax=True),dict(coulomb_smooth=.9),dict(coefficients=()),dict(dielectric=0.),dict(search='other')):
            with self.assertRaises(ValueError):replace(model(),**params)
        for m in (0,-1,2.5,True):
            with self.assertRaises(ValueError):replace(angle(),coefficients=((1,.4,m,.6),))


@skipUnless(np is not None,'requires arrays extra')
class MOFFFRuns(TestCase):
    def test_baths_points_spheres_bodies_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for p in (model(),replace(model('long'),kmax=3),angle()):
                for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_protocol_forms_imports_and_deleted_sources(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'molecule.data';p=model();angular=angle();write_data(data,p=p,angular=angular);source=root/'run.json'
                pair=dict(lammps_coefficients='buck6d/coul/gauss/dsf',cutoff=3.,smooth=.7,coulomb_cutoff=3.4)
                bending=dict(topology='system',lammps_coefficients='cosine/buck6d',pairs=angular.pairs,cutoff=3.,smooth=.7)
                entries=dict(mofff_pairs=pair,cosine_buckingham_angles=bending) if dictionary else [dict(pair,style='mofff_pairs'),dict(bending,style='cosine_buckingham_angles')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,special_bonds=dict(lj=[0.,0.,1.],coul=[0.,0.,1.]),dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));saved=root/'saved.npz';save_checkpoint(saved,frames[2])
                for a,b in zip(restart(saved,steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);self.assertEqual(a.potential_energy,b.potential_energy)
