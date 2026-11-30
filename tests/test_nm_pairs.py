"""Independent N-M powers, conservative split joins and exact continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (NMPair,SplitNMPair,Cell,State,evaluate,RadialMixture,PeriodicImages,SpecialBonds,ImageSpecialBonds,
    NoseHoover,IsotropicNPT,Langevin,read_lammps_data)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_mofff import system,write_data as mofff_data,model as mofff_model
from tests.test_bond_valence import affine

try:
    import numpy as np
except ImportError:
    np=None


def models():return NMPair(.2,1.1,9.,5.,3.),SplitNMPair(.2,2**(1/6),4.,6.,3.)


def oracle(p,r,shift=False):
    with localcontext() as ctx:
        ctx.prec=120
        def raw(distance):
            e,l,n,m,x=map(Decimal,(p.epsilon,p.length,p.repulsive,p.attractive,distance))
            if isinstance(p,SplitNMPair) and distance>=p.length:n,m=Decimal(12),Decimal(6)
            t=(l/x).ln()
            if n==m:return e*(m*t-1)*(m*t).exp(),e*m*m*t*(m*t).exp()/x
            a=(n*t).exp();b=(m*t).exp()
            return e/(n-m)*(m*a-n*b),e*n*m/(n-m)*(a-b)/x
        e,f=raw(r)
        if shift and p.cutoff_mode!='none':
            ec,fc=raw(p.cutoff);e-=ec
            if p.cutoff_mode=='force_shift':e+=(Decimal(r)-Decimal(p.cutoff))*fc;f-=fc
        return float(e),float(f)


def write_data(path,p,s=None):
    s=system() if s is None else s;mofff_data(path,s,mofff_model());text=path.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start);style='nm/cut/split' if isinstance(p,SplitNMPair) else 'nm/cut';values=(p.epsilon,p.length,p.repulsive,p.attractive,p.cutoff)
    text=text[:start]+'PairIJ Coeffs # '+style+'\n\n'+'\n'.join(' '.join(format(v,'.17g') for v in (a,b,*values)) for a,b in ((1,1),(1,2),(2,2)))+text[end:];path.write_text(text)


class NMPairPhysics(TestCase):
    def test_independent_wells_nearly_equal_powers_and_equal_limit(self):
        for cls,(n,m) in product((NMPair,SplitNMPair),((12.,6.),(9.,5.),(4.,6.),(6.,6.),(nextafter(6.,7.),6.),(6.,nextafter(6.,5.)),(.5,.1))):
            p=cls(.2,1.1,n,m,3.)
            for r in (.2,.7,1.,nextafter(p.length,0.),p.length,nextafter(p.length,2.),1.4,2.3,3.):
                for a,b in zip(p.radial(r),oracle(p,r)):self.assertAlmostEqual(a,b,delta=1e-13*max(1.,abs(b)))
        for scale in (1e-200,1e200):
            for cls in (NMPair,SplitNMPair):
                p=cls(scale,scale,4.,6.,3*scale);self.assertEqual(p.radial(scale),(-scale,0.))
                for a,b in zip(p.radial(.9*scale),oracle(p,.9*scale)):self.assertAlmostEqual(a/b,1.,delta=3e-13)

    def test_common_minimum_and_continuous_shifted_join(self):
        for n,m,mode in product((.5,4.,12.),(3.,6.),('none','energy_shift','force_shift')):
            p=SplitNMPair(.2,1.3,n,m,3.,mode);self.assertEqual(p.radial(p.length),(-.2,0.))
            for r in (nextafter(p.length,0.),p.length,nextafter(p.length,2.)):
                s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2);a=evaluate(s,(p,));e,f=oracle(p,r,True)
                self.assertAlmostEqual(a.energy,e,delta=3e-15);self.assertAlmostEqual(a.forces[0][0],f,delta=3e-14)
        for cls in (NMPair,SplitNMPair):
            p=cls(.2,1.3,4.,6.,.9,'energy_shift');r=.85;s=State((0,1),(1.,)*2,((r,0.,0.),(0.,)*3),((0.,)*3,)*2)
            self.assertAlmostEqual(evaluate(s,(p,)).energy,oracle(p,r,True)[0],delta=2e-14)

    def test_cartesian_forces_and_all_nine_cell_derivatives(self):
        s=system();h=1e-6
        for base,mode,weighted,images in product(models(),('none','energy_shift','force_shift'),(False,True),(False,True)):
            special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.2,.4,.6),coul=(.9,.8,.7)) if weighted else None
            p=replace(base,cutoff_mode=mode,special_bonds=special)
            if images:p=PeriodicImages(replace(p,special_bonds=None),image_special_bonds=ImageSpecialBonds(tuple((a,b,0,0,0) for a,b in special.bonds),lj=special.lj,coul=special.coul) if special else None)
            a=evaluate(s,(p,),virial=True);self.assertNotEqual(a.energy,0.)
            for i,axis in product(range(4),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;energies.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-8)
            affine(self,p,s,a)

    def test_explicit_tables_weights_images_and_source_coefficients(self):
        for p in models():
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'system.data';write_data(path,p);style='nm/cut/split' if isinstance(p,SplitNMPair) else 'nm/cut';rows=read_lammps_data(path).radial_pairs(style);table=RadialMixture(rows)
                self.assertEqual(evaluate(system(),(p,)),evaluate(system(),(table,)))
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.7,)*3));a=evaluate(one,(PeriodicImages(p),),virial=True)
            positions=tuple((.2+1.7*i,.3+1.7*j,.4+1.7*k) for i,j,k in product(range(4),repeat=3));many=State(range(64),(1.,)*64,positions,((0.,)*3,)*64,Cell((6.8,)*3));b=evaluate(many,(p,),virial=True)
            self.assertAlmostEqual(a.energy,b.energy/64,delta=3e-15)
            for x,y in zip(a.virial,b.virial):self.assertAlmostEqual(x,y/64,delta=2e-14)
            self.assertEqual(a.forces,((0.,)*3,))
            with self.assertRaises(ValueError):evaluate(replace(system(),types=(1,2,1,2)),(RadialMixture(((1,1,p),(2,2,p))),))

    def test_limits_validation_and_scalar_normalization(self):
        overlap=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        for p in models():
            self.assertEqual(evaluate(overlap,(replace(p,epsilon=0.),)).energy,0.)
            with self.assertRaises(ValueError):evaluate(overlap,(p,))
            for changes in (dict(epsilon=-1.),dict(length=0.),dict(repulsive=0.),dict(attractive=-1.),dict(cutoff=0.),dict(repulsive=True)):
                with self.assertRaises(ValueError):replace(p,**changes)
            if np is not None:
                q=replace(p,epsilon=np.float32(.3),repulsive=np.float32(4.1));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(q)))),q)


@skipUnless(np is not None,'requires arrays extra')
class NMPairRuns(TestCase):
    def test_ensembles_shapes_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for base,mode,geometry,controls in product(models(),('none','energy_shift','force_shift'),
                    ({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                    ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                p=replace(base,cutoff_mode=mode);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[3])
                for a,b in zip(restart(saved,steps=5,pressure=True),frames[3:]):
                    for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_both_json_forms_stages_and_deleted_source_files(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for p,dictionary in product(models(),(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';write_data(data,p);source=root/'run.json';params=dict(lammps_coefficients='nm/cut/split' if isinstance(p,SplitNMPair) else 'nm/cut');entries=dict(radial_mixture=params) if dictionary else [dict(params,style='radial_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));saved=root/'saved.npz';save_checkpoint(saved,frames[2])
                for a,b in zip(restart(saved,steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
