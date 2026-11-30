"""Independent screened laws, angular derivatives, image stars and restart."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import combinations,product
import json
from math import fsum,nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Vashishta,State,Cell,PeriodicImages,ImageSpecialBonds,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from tests import test_dielectric_correction as dielectric_tests
from tests.test_mofff import system as mofff_system

try:
    import numpy as np
except ImportError:
    np=None


def model(**kwargs):
    return Vashishta((('X','X','X',.4,7.,.2,-.3,2.,.1,1.7,.05,3.2,.3,.7,2.4,2.,-1/3),),**kwargs)


def system():return replace(mofff_system(),types=(1,)*4)


def heterogeneous(**kwargs):
    names=('A','B');rows=[]
    for i,j,k in product(range(2),repeat=3):
        if j==k:
            total=i+j;pair=(.18+.03*total,6.+total,(.2,-.3)[i],(.2,-.3)[j],2.,.04+.01*total,1.7,.02,3.1+.1*total)
            gamma=.6+.1*i+.05*j;r0=2.4+.1*i
        else:pair=(0.,)*9;gamma=r0=0.
        rows.append((names[i],names[j],names[k],*pair,.3+.1*i+.05*(j!=k),gamma,r0,2.+i,-.3+.4*i))
    return Vashishta(tuple(rows),**kwargs)


def pair_oracle(p,r,first=1,second=1):
    q=p._parameters(first,second,second)
    with localcontext() as ctx:
        ctx.prec=120;x,cut=map(Decimal,(r,q.rc))
        if x>=cut or not cut:return 0.,0.
        def raw(x):
            h,eta,zi,zj,l1,d,l4,w=map(Decimal,(q.H,q.eta,q.zi,q.zj,q.lambda1,q.D,q.lambda4,q.W));charge=zi*zj*Decimal(p.coulomb_constant);v1=charge*(-x/l1).exp()/x if l1 else charge/x;v4=d*(-x/l4).exp()/x**4 if l4 else d/x**4
            energy=h/x**eta+v1-v4-w/x**6
            force=h*eta/x**(eta+1)+v1*(1/x+(1/l1 if l1 else 0))-v4*(4/x+(1/l4 if l4 else 0))-6*w/x**7
            return energy,force
        e,f=raw(x);ec,fc=raw(cut)
        return float(e-ec+(x-cut)*fc),float(f-fc)


def oracle(p,s):
    with localcontext() as ctx:
        ctx.prec=100;energy=Decimal(0);n=len(s.ids)
        for i,j in combinations(range(n),2):
            r=sum(Decimal(v)**2 for v in s.displacement(i,j)).sqrt();e,_=pair_oracle(p,float(r),s.types[i],s.types[j]);energy+=Decimal(e)
        for i in range(n):
            for j,k in combinations((a for a in range(n) if a!=i),2):
                pj=p._parameters(s.types[i],s.types[j],s.types[j]);pk=p._parameters(s.types[i],s.types[k],s.types[k]);q=p._parameters(s.types[i],s.types[j],s.types[k]);u=tuple(map(Decimal,s.displacement(j,i)));v=tuple(map(Decimal,s.displacement(k,i)));r=sum(a*a for a in u).sqrt();t=sum(a*a for a in v).sqrt()
                if not q.B or r>=pj.r0 or t>=pk.r0:continue
                c=sum(a*b for a,b in zip(u,v))/(r*t);d=c-Decimal(q.costheta);screen=(-Decimal(pj.gamma)/(Decimal(pj.r0)-r)-Decimal(pk.gamma)/(Decimal(pk.r0)-t)).exp();energy+=Decimal(q.B)*d*d/(1+Decimal(q.C)*d*d)*screen
        return float(energy)


def write_model(path,p):path.write_text('# Vashishta test coefficients\n'+'\n'.join(' '.join(map(str,row[:10]))+'\n '+' '.join(map(str,row[10:])) for row in p.records)+'\n')


def extreme_pairs():
    for r,charge,cutoff in ((1e-200,1e-200,3.2),(1e200,1e200,1e201)):
        p=model();row=list(p.records[0]);row[3]=row[7]=row[8]=row[10]=row[12]=0.;row[5]=charge;row[6]=-charge;row[11]=cutoff;p=replace(p,records=(tuple(row),));s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2)
        yield p,s,r


class VashishtaPhysics(TestCase):
    def test_independent_screened_force_shift_and_last_interior_tail(self):
        for constant in (0.,1.,14.399645):
            p=model(coulomb_constant=constant);cut=p.cutoff
            for r in (.3,.7,1.1,2.,3.,nextafter(cut,0.),cut):
                for a,b in zip(p.pair_radial(r),pair_oracle(p,r)):
                    if b:self.assertAlmostEqual(a/b,1.,delta=5e-13)
                    else:self.assertEqual(a,0.)
        p=model();self.assertAlmostEqual(evaluate(system(),(p,)).energy,oracle(p,system()),delta=3e-15)
        q=heterogeneous();s=replace(system(),types=(1,2,1,2));self.assertAlmostEqual(evaluate(s,(q,)).energy,oracle(q,s),delta=3e-15)
        # Source lambda zero is an unscreened inverse-power term.
        row=list(p.records[0]);row[7]=row[9]=0.;q=replace(p,records=(tuple(row),))
        for a,b in zip(q.pair_radial(1.2),pair_oracle(q,1.2)):self.assertAlmostEqual(a,b,delta=2e-15)
        for p,s,r in extreme_pairs():
            a=evaluate(s,(p,),virial=True);energy,force=pair_oracle(p,r);self.assertAlmostEqual(a.energy/energy,1.,delta=5e-13);self.assertAlmostEqual(a.forces[1][0]/force,1.,delta=5e-13)

    def test_every_force_and_nine_cell_derivatives_for_separate_terms(self):
        h=2e-6
        for factory,kind in product((model,heterogeneous),('pair','angle','combined')):
            s=system() if factory is model else replace(system(),types=(1,2,1,2));p=factory();rows=[]
            for record in p.records:
                row=list(record)
                if kind=='pair':row[12]=0.
                if kind=='angle':row[3]=row[5]=row[6]=row[8]=row[10]=0.
                rows.append(tuple(row))
            p=replace(p,records=tuple(rows));a=evaluate(s,(p,),virial=True);self.assertNotEqual(a.energy,0.)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=2e-9)
            dielectric_tests.DielectricPhysics.affine(self,p,s,a)

    def test_primitive_images_supercell_and_alias_null_mappings(self):
        p=model();s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3,(.2,.1,.15)));a=evaluate(s,(p,),virial=True);self.assertEqual(a,evaluate(s,(PeriodicImages(p),),virial=True));dielectric_tests.DielectricPhysics.affine(self,p,s,a)
        for v in a.forces[0]:self.assertAlmostEqual(v,0.,delta=3e-17)
        # An independent larger cell contains identical neighbor stars.
        vectors=s.cell.vectors;positions=tuple(tuple(s.positions[0][axis]+sum(n*vectors[k][axis] for k,n in enumerate(shift)) for axis in range(3)) for shift in product(range(3),repeat=3));large=State(tuple(range(27)),(1.,)*27,positions,((0.,)*3,)*27,Cell(tuple(3*x for x in s.cell.lengths),tuple(3*x for x in s.cell.tilts)));self.assertAlmostEqual(evaluate(large,(p,)).energy/27,a.energy,delta=3e-15)
        s=system();q=replace(p,type_elements=((1,'X'),(2,'X'),(3,'NULL')));foreign=replace(s,types=(1,2,3,1));kept=(0,1,3);small=State(tuple(s.ids[i] for i in kept),tuple(s.masses[i] for i in kept),tuple(s.positions[i] for i in kept),tuple(s.velocities[i] for i in kept),s.cell);b=evaluate(foreign,(q,));self.assertAlmostEqual(b.energy,evaluate(small,(p,)).energy,delta=3e-15);self.assertEqual(b.forces[2],(0.,)*3)

    def test_inactive_geometry_resource_limits_and_embedded_file(self):
        p=model()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.vashishta';write_model(path,p);self.assertEqual(Vashishta.from_file(path),p);spec=dict(style='vashishta',file=path.name);q=potential_from_spec(spec,base_directory=tmp);path.unlink();self.assertEqual(q,p);self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
        with self.assertRaises(ValueError):evaluate(system(),(replace(p,max_sites=1),))
        with self.assertRaises(ValueError):evaluate(system(),(replace(p,max_terms=1),))
        with self.assertRaises(ValueError):PeriodicImages(p,image_special_bonds=ImageSpecialBonds(()))
        row=list(p.records[0]);row[3]=row[5]=row[6]=row[8]=row[10]=row[12]=0.;q=replace(p,records=(tuple(row),));s=replace(system(),positions=((0.,)*3,)*4);self.assertEqual(evaluate(s,(q,)).energy,0.)
        with self.assertRaises(ValueError):evaluate(s,(p,))
        q=heterogeneous();rows=[list(row) for row in q.records];rows[1][12]+=.1
        with self.assertRaises(ValueError):replace(q,records=rows)
        with self.assertRaises(ValueError):replace(q,records=q.records[:-1])


@skipUnless(np is not None,'requires arrays extra')
class VashishtaRuns(TestCase):
    def test_arrays_shapes_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=model()
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_deleted_potential_file_json_forms_and_continued_stages(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);p=model();s=system();data=root/'model.vashishta';write_model(data,p);params=dict(file=data.name);entries=dict(vashishta=params) if dictionary else [dict(params,style='vashishta')];source=root/'run.json';source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(source);source.unlink();data.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
