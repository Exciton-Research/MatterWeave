"""Independent EDIP environments, coordination forces and exact continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import combinations,product
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import EDIP,State,Cell,PeriodicImages,ImageSpecialBonds,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from tests import test_bond_valence as cell_tests
from tests.test_mofff import system as mofff_system

try:
    import numpy as np
except ImportError:
    np=None


def model(**kwargs):return EDIP((('X','X','X',.4,.9,3.2,1.,1.5,.08,.2,.6,.3,.5,4.,.7,2.,-.2,.8,.5,.6),),**kwargs)


def system():return replace(mofff_system(),types=(1,)*4)


def heterogeneous(**kwargs):
    names=('A','B');rows=[]
    for i,j,k in product(range(2),repeat=3):
        pair=(.4+.1*i+.03*j,.9+.05*j,3.2+.05*i-.05*j,1.+.05*i+.1*j,1.5+.2*i+.1*j,.08+.02*i) if j==k else (0.,)*6
        eta=.2+.05*(j+k);gamma=.6+.1*j if j==k else 0.;lam=.3+.1*i+.05*(j+k);mu=.5+.03*i+.01*(j+k);rho=4.+.2*i if j==k else 0.;sigma=.7+.05*i if j==k else 0.
        rows.append((names[i],names[j],names[k],*pair,eta,gamma,lam,mu,rho,sigma,2.+.2*(j+k),-.2+.05*i,.8,.5,.6))
    return EDIP(tuple(rows),**kwargs)


def oracle(p,s):
    """100-digit direct evaluation of the manual's full center energies."""
    with localcontext() as ctx:
        ctx.prec=110;atomic=[];coord=[]
        for i in range(len(s.ids)):
            neighbors=[];z=Decimal(0)
            for j in range(len(s.ids)):
                if i==j:continue
                q=p._parameters(s.types[i],s.types[j],s.types[j]);u=tuple(map(Decimal,s.displacement(j,i)));r=sum(x*x for x in u).sqrt();a,c,alpha=map(Decimal,(q.a,q.c,q.alpha))
                if r>=a:continue
                if r<=c or not alpha:f=Decimal(1)
                else:x=(r-c)/(a-c);f=(-alpha*x**3/(1-x**3)).exp()
                z+=f;neighbors.append((j,u,r,q))
            energy=Decimal(0);coord.append(float(z))
            for j,u,r,q in neighbors:
                if not q.A:continue
                A,B,a,beta,rho,sigma=map(Decimal,(q.A,q.B,q.a,q.beta,q.rho,q.sigma));rep=(B/r)**rho if rho else Decimal(1);energy+=A*(rep-(-beta*z*z).exp())*(-sigma/(a-r)).exp()
            for (j,u,r,pj),(k,v,t,pk) in combinations(neighbors,2):
                q=p._parameters(s.types[i],s.types[j],s.types[k]);lam,eta,mu,Q0,u1,u2,u3,u4=map(Decimal,(q.lambda_,q.eta,q.mu,q.Q0,q.u1,q.u2,q.u3,q.u4))
                if not lam or not Q0:continue
                c=sum(x*y for x,y in zip(u,v))/(r*t);tau=u1+u2*(u3*(-u4*z).exp()-(-2*u4*z).exp());x=Q0*(-mu*z).exp()*(c+tau)**2;screen=(-Decimal(pj.gamma)/(Decimal(pj.a)-r)-Decimal(pk.gamma)/(Decimal(pk.a)-t)).exp();energy+=lam*(1-(-x).exp()+eta*x)*screen
            atomic.append(float(energy))
        return fsum(atomic),tuple(coord),tuple(atomic)


def write_model(path,p):path.write_text('# EDIP test coefficients\n'+'\n'.join(' '.join(map(str,row[:10]))+'\n '+' '.join(map(str,row[10:])) for row in p.records)+'\n')


def scaled(p,length,energy):
    rows=[]
    for record in p.records:
        row=list(record)
        for index in (3,11):row[index]*=energy
        for index in (4,5,6,10,14):row[index]*=length
        rows.append(tuple(row))
    return replace(p,records=rows)


def small_angle():
    p=heterogeneous();rows=[]
    for record in p.records:
        row=list(record);row[3]=0.;row[9]=0.;row[10]=0.;row[11]=.3 if row[0]=='A' else 0.;row[12]=0.;row[15]=2.;row[16]=1e-30;row[17]=0.;rows.append(tuple(row))
    p=replace(p,records=rows);s=State((0,1,2),(1.,)*3,((1.,1.,1.),(2.,1.,1.),(1.,2.,1.)),((0.,)*3,)*3,Cell((10.,)*3),types=(1,2,2));return p,s


class EDIPPhysics(TestCase):
    def test_independent_coordination_and_directed_atomic_energies(self):
        for factory in (model,heterogeneous):
            p=factory();s=system() if factory is model else replace(system(),types=(1,2,1,2));expected,z,atomic=oracle(p,s);a=evaluate(s,(p,));self.assertAlmostEqual(a.energy,expected,delta=4e-15);self.assertEqual(a.energy,fsum(p.atomic_energies(s)))
            for x,y in zip(p.coordination(s),z):self.assertAlmostEqual(x,y,delta=2e-15)
            for x,y in zip(p.atomic_energies(s),atomic):self.assertAlmostEqual(x,y,delta=3e-15)
            self.assertTrue(any(q.c<sum(v*v for v in s.displacement(0,j))**.5<q.a for j in (1,2,3) for q in (p._parameters(s.types[0],s.types[j],s.types[j]),)))
        p=model();s=system();a=evaluate(s,(p,),virial=True);length,energy=1e-10,1e-21;q=scaled(p,length,energy);tiny=replace(s,positions=tuple(tuple(v*length for v in row) for row in s.positions),cell=Cell(tuple(v*length for v in s.cell.lengths),tuple(v*length for v in s.cell.tilts)));b=evaluate(tiny,(q,),virial=True)
        self.assertAlmostEqual(b.energy/energy,a.energy,delta=5e-15)
        for x,y in zip(sum(b.forces,()),sum(a.forces,())):self.assertAlmostEqual(x*length/energy,y,delta=5e-14)
        for x,y in zip(b.virial,a.virial):self.assertAlmostEqual(x/energy,y,delta=5e-14)

    def test_coordination_force_chain_every_cartesian_and_cell_derivative(self):
        h=2e-6
        for factory,component in product((model,heterogeneous),('pair','angle','combined')):
            p=factory();s=system() if factory is model else replace(system(),types=(1,2,1,2));rows=[]
            for record in p.records:
                row=list(record)
                if component=='pair':row[11]=0.
                elif component=='angle':row[3]=0.
                rows.append(tuple(row))
            p=replace(p,records=rows);a=evaluate(s,(p,),virial=True);self.assertNotEqual(a.energy,0.)
            for i,axis in product(range(4),range(3)):
                energies=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;energies.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-9)
            cell_tests.affine(self,p,s,a)

    def test_tiny_angular_energy_and_coordination_without_site_penalties(self):
        p,s=small_angle();a=evaluate(s,(p,));self.assertAlmostEqual(a.energy/6e-61,1.,delta=8e-14);self.assertAlmostEqual(a.forces[1][1]/-1.2e-30,1.,delta=8e-14)
        p=model();row=list(p.records[0]);row[3]=row[11]=0.;q=replace(p,records=(tuple(row),));self.assertEqual(evaluate(system(),(q,)).energy,0.);self.assertEqual(q.coordination(system()),p.coordination(system()))
        s=replace(system(),positions=((0.,)*3,)*4);self.assertEqual(q.coordination(s),(3.,)*4);self.assertEqual(evaluate(s,(q,)).forces,((0.,)*3,)*4)
        with self.assertRaises(ValueError):evaluate(s,(p,))

    def test_primitive_images_supercell_and_null_type_aliases(self):
        p=model();s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3,(.2,.1,.15)));a=evaluate(s,(p,),virial=True);self.assertEqual(a,evaluate(s,(PeriodicImages(p),),virial=True));cell_tests.affine(self,p,s,a)
        for v in a.forces[0]:self.assertAlmostEqual(v,0.,delta=2e-14)
        vectors=s.cell.vectors;positions=tuple(tuple(s.positions[0][axis]+sum(n*vectors[k][axis] for k,n in enumerate(shift)) for axis in range(3)) for shift in product(range(3),repeat=3));large=State(tuple(range(27)),(1.,)*27,positions,((0.,)*3,)*27,Cell(tuple(3*x for x in s.cell.lengths),tuple(3*x for x in s.cell.tilts)));self.assertAlmostEqual(evaluate(large,(p,)).energy/27,a.energy,delta=5e-15)
        s=system();q=replace(p,type_elements=((1,'X'),(2,'X'),(3,'NULL')));foreign=replace(s,types=(1,2,3,1));kept=(0,1,3);small=State(tuple(s.ids[i] for i in kept),tuple(s.masses[i] for i in kept),tuple(s.positions[i] for i in kept),tuple(s.velocities[i] for i in kept),s.cell);b=evaluate(foreign,(q,));self.assertAlmostEqual(b.energy,evaluate(small,(p,)).energy,delta=3e-15);self.assertEqual(b.forces[2],(0.,)*3)

    def test_potential_files_serde_symmetry_and_resource_validation(self):
        p=heterogeneous()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.edip';write_model(path,p);self.assertEqual(EDIP.from_file(path),p);q=potential_from_spec(dict(style='edip',file=path.name),base_directory=tmp);path.unlink();self.assertEqual(q,p);self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
        for params in (dict(max_sites=1),dict(max_terms=1)):
            with self.assertRaises(ValueError):evaluate(replace(system(),types=(1,2,1,2)),(replace(p,**params),))
        rows=[list(row) for row in p.records];rows[1][11]+=.1
        with self.assertRaises(ValueError):replace(p,records=rows)
        with self.assertRaises(ValueError):replace(p,records=p.records[:-1])
        with self.assertRaises(ValueError):PeriodicImages(p,image_special_bonds=ImageSpecialBonds(()))


@skipUnless(np is not None,'requires arrays extra')
class EDIPRuns(TestCase):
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

    def test_deleted_model_files_json_forms_and_staged_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);p=model();s=system();data=root/'model.edip';write_model(data,p);params=dict(file=data.name);entries=dict(edip=params) if dictionary else [dict(params,style='edip')];source=root/'run.json';source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(source);source.unlink();data.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
