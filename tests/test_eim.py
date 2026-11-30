"""Independent embedded-ion laws, inferred charges and conservative splines."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import combinations,product
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import EIM,EmbeddedIon,State,Cell,PeriodicImages,ImageSpecialBonds,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from tests import test_bond_valence as cell_tests
from tests.test_mofff import system as mofff_system

try:
    import numpy as np
except ImportError:
    np=None


_PI='3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798214808651'


def model(kind=1,mode='spline',baseline=False,**kwargs):
    elements=(('A',1,1.,1.,0.,0.,0.,.1 if baseline else 0.),('B',2,2.,3.,0.,0.,0.,-.2 if baseline else 0.))
    pairs=(('A','A',3.2,3.3,-.2,1.1,6.,3.,0.,.15,.8,3.5,.5,.4,1.,kind),('A','B',3.4,3.3,-.25,1.15,6.5,3.2,2.2,.15,.9,3.6,.55,.45,1.,kind),('B','B',3.1,3.2,-.15,1.2,7.,3.5,0.,.15,.8,3.6,.6,.5,1.,kind))
    return EIM(elements,pairs,mode=mode,**kwargs)


def system():
    s=mofff_system();types=(1,2,1,2)
    return replace(s,types=types,masses=tuple(1. if t==1 else 2. for t in types))


def _erfc(x):
    term=x;total=term
    for k in range(1,500):
        term*=2*x*x/Decimal(2*k+1);total+=term
        if abs(term)<Decimal('1e-115')*max(Decimal(1),abs(total)):break
    return 1-2/Decimal(_PI).sqrt()*(-x*x).exp()*total


def _radial(p,r,first,second):
    names=(p._labels[first],p._labels[second]);q=p._parameters[tuple(sorted(names))];x=max(r,Decimal(p.core_radius));zero=Decimal(0);values=[zero]*6;low,high=map(Decimal,p.global_parameters[1:]);denominator=_erfc(low)-_erfc(high)
    def taper(start,cutoff):
        start,cutoff=map(Decimal,(start,cutoff))
        if x>=cutoff:return zero,zero
        slope=(high-low)/(cutoff-start);a=low+slope*(x-start)
        return (_erfc(a)-_erfc(high))/denominator,-2/Decimal(_PI).sqrt()*slope*(-a*a).exp()/denominator
    eb,r0,alpha,beta=map(Decimal,(q.Eb,q.r0,q.alpha,q.beta))
    if eb and (q.cut_phi_a or q.cut_phi_r):
        for coefficient,power,cutoff in ((-eb*alpha/(beta-alpha),beta,q.cut_phi_a),(eb*beta/(beta-alpha),alpha,q.cut_phi_r)):
            if not coefficient or not cutoff or x>=cutoff:continue
            value=coefficient*(-power*(x/r0-1)).exp() if q.kind==1 else coefficient*(r0/x)**power;derivative=-power*value/(r0 if q.kind==1 else x);f,df=taper(q.r0,cutoff);values[0]+=value*f;values[1]+=derivative*f+value*df
    difference=Decimal(p._metadata[names[1]][2])-Decimal(p._metadata[names[0]][2])
    if q.A_eta and difference and x<q.cut_eta:
        f,df=taper(q.start_eta,q.cut_eta);amplitude=Decimal(q.A_eta)*difference;values[2]=amplitude*f;values[3]=amplitude*df
    if q.A_psi and x<q.cut_psi:
        f,df=taper(q.start_psi,q.cut_psi);amplitude=Decimal(q.A_psi)*(-Decimal(q.zeta)*x).exp();values[4]=amplitude*f;values[5]=amplitude*(df-Decimal(q.zeta)*f)
    if r<Decimal(p.core_radius):values[1]=values[3]=values[5]=zero
    return tuple(values)


def radial_oracle(p,r,first=1,second=2):
    with localcontext() as ctx:ctx.prec=110;return tuple(map(float,_radial(p,Decimal(r),first,second)))


def oracle(p,s):
    with localcontext() as ctx:
        ctx.prec=110;zero=Decimal(0);q=[zero]*len(s.ids);v=[zero]*len(s.ids);forces=[[zero]*3 for _ in s.ids];edges=[];energy=zero
        for i,j in combinations(range(len(s.ids)),2):
            delta=tuple(map(Decimal,s.displacement(i,j)));r=sum(d*d for d in delta).sqrt();values=_radial(p,r,s.types[i],s.types[j]);edges.append((i,j,delta,r,values));q[i]+=values[2];q[j]-=values[2]
        for i,j,delta,r,values in edges:v[i]+=q[j]*values[4];v[j]+=q[i]*values[4]
        for i,j,delta,r,(phi,dphi,eta,deta,psi,dpsi) in edges:
            baseline=Decimal(p._metadata[p._labels[s.types[i]]][-1])*Decimal(p._metadata[p._labels[s.types[j]]][-1]);energy+=phi-baseline*psi;derivative=dphi+(q[i]*q[j]-baseline)*dpsi+(v[i]-v[j])*deta
            if derivative:
                for axis,d in enumerate(delta):forces[i][axis]-=derivative*d/r;forces[j][axis]+=derivative*d/r
        energy+=sum(a*b/2 for a,b in zip(q,v));return float(energy),tuple(map(float,q)),tuple(map(float,v)),tuple(tuple(map(float,row)) for row in forces)


def write_model(path,p):
    lines=['global: '+' '.join(map(str,p.global_parameters))]
    lines+=['element: '+' '.join(map(str,row)) for row in p.elements]
    lines+=['pair: '+' '.join(map(str,row[:9]))+' &\n '+' '.join(map(str,row[9:])) for row in p.pairs]
    path.write_text('\n'.join(lines)+'\n')


def write_data(path,s):
    masses={t:m for t,m in zip(s.types,s.masses)};lines=['Embedded-ion source control','',f'{len(s.ids)} atoms',f'{max(s.types)} atom types']
    lines += [f'0 {v:.17g} {a}lo {a}hi' for a,v in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):lines+=[' '.join(map(str,s.cell.tilts))+' xy xz yz']
    lines+=['','Masses','']+[' '.join(map(str,row)) for row in sorted(masses.items())]+['','Atoms # atomic','']
    lines+=[' '.join(map(str,(i+1,t,*x))) for i,(t,x) in enumerate(zip(s.types,s.positions))]+['','Velocities','']+[' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities)];path.write_text('\n'.join(lines)+'\n')


class EIMPhysics(TestCase):
    def test_independent_analytic_functions_charges_and_electric_potentials(self):
        self.assertIs(EIM,EmbeddedIon)
        for kind,baseline in product((1,2),(False,True)):
            p=model(kind,'analytic',baseline);s=system();a=evaluate(s,(p,));e,q,v,forces=oracle(p,s);self.assertAlmostEqual(a.energy,e,delta=3e-14)
            for x,y in zip(p.ionic_charges(s),q):self.assertAlmostEqual(x,y,delta=4e-16)
            for x,y in zip(p.electric_potentials(s),v):self.assertAlmostEqual(x,y,delta=4e-16)
            for x,y in zip(sum(a.forces,()),sum(forces,())):self.assertAlmostEqual(x,y,delta=8e-14)
            for r in (.1,.3,.9,1.2,2.,2.8,3.4,3.6):
                for x,y in zip(p.radial_functions(r,1,2),radial_oracle(p,r)):self.assertAlmostEqual(x,y,delta=5e-13*max(1.,abs(y)))

    def test_spline_and_analytic_full_force_chain_and_nine_cell_derivatives(self):
        s=system();h=2e-6
        for kind,mode in product((1,2),('spline','analytic')):
            p=model(kind,mode,baseline=True);a=evaluate(s,(p,),virial=True);self.assertNotEqual(a.energy,0.)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=4e-9)
            cell_tests.affine(self,p,s,a);self.assertAlmostEqual(fsum(p.ionic_charges(s)),0.,delta=2e-16);self.assertAlmostEqual(fsum(p.atomic_energies(s)),a.energy,delta=8e-16)
            self.assertEqual(a,evaluate(replace(s,charges=(99.,)*4),(p,),virial=True))

    def test_density_symmetries_constant_core_and_scalar_table_convergence(self):
        s=system();p=model();rows=tuple((*row[:3],row[3]+100.,*row[4:]) for row in p.elements);self.assertEqual(evaluate(s,(p,)),evaluate(s,(replace(p,elements=rows),)))
        pairs=tuple((*row[:9],-row[9],*row[10:]) for row in p.pairs);inverted=replace(p,pairs=pairs);a=evaluate(s,(p,));b=evaluate(s,(inverted,));self.assertEqual(a,b);self.assertEqual(p.ionic_charges(s),tuple(-x for x in inverted.ionic_charges(s)))
        overlap=replace(s,positions=((0.,)*3,)*4);a=evaluate(overlap,(p,),virial=True);self.assertEqual(a.forces,((0.,)*3,)*4);self.assertEqual(a.virial,(0.,)*6);self.assertNotEqual(a.energy,0.)
        p=model(mode='analytic');r=p.cutoff/3;expected=p.radial_functions(r,1,2);errors=[]
        for count in (501,1001,2001):
            q=replace(p,mode='spline',grid_points=count);actual=q.radial_functions(r,1,2);errors.append(max(abs(a-b) for a,b in zip(actual,expected)))
        self.assertTrue(all(b<a for a,b in zip(errors,errors[1:])),errors)

    def test_complete_images_supercell_aliases_and_null_particles(self):
        p=model();s=State((0,1),(1.,2.),((.2,.3,.4),(1.,.9,.7)),((0.,)*3,)*2,Cell((2.73,)*3,(.2,.1,.15)),types=(1,2));a=evaluate(s,(p,),virial=True);self.assertEqual(a,evaluate(s,(PeriodicImages(p),),virial=True));cell_tests.affine(self,p,s,a)
        vectors=s.cell.vectors;positions=tuple(tuple(row[axis]+sum(n*vectors[k][axis] for k,n in enumerate(shift)) for axis in range(3)) for shift in product(range(3),repeat=3) for row in s.positions);large=State(tuple(range(54)),(1.,2.)*27,positions,((0.,)*3,)*54,Cell(tuple(3*x for x in s.cell.lengths),tuple(3*x for x in s.cell.tilts)),types=(1,2)*27);self.assertAlmostEqual(evaluate(large,(p,)).energy/27,a.energy,delta=8e-14)
        q=replace(p,type_elements=((1,'A'),(2,'B'),(3,'NULL')));s=replace(system(),types=(1,2,3,2));kept=(0,1,3);small=State(tuple(s.ids[i] for i in kept),tuple(s.masses[i] for i in kept),tuple(s.positions[i] for i in kept),tuple(s.velocities[i] for i in kept),s.cell,types=tuple(s.types[i] for i in kept));self.assertAlmostEqual(evaluate(s,(q,)).energy,evaluate(small,(p,)).energy,delta=5e-15);self.assertEqual(q.ionic_charges(s)[2],0.)

    def test_source_files_reference_masses_serde_and_limits(self):
        p=model();self.assertEqual(p.masses_for_types((1,2,1,2)),system().masses)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.eim';write_model(path,p);self.assertEqual(EIM.from_file(path),p);q=potential_from_spec(dict(style='eim',file=path.name),base_directory=tmp);path.unlink();self.assertEqual(q,p);self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
        with self.assertRaises(ValueError):replace(p,max_table_values=1)
        with self.assertRaises(ValueError):evaluate(system(),(replace(p,max_pairs=1),))
        with self.assertRaises(ValueError):replace(p,global_parameters=(2.,1.,-1.))
        with self.assertRaises(ValueError):PeriodicImages(p,image_special_bonds=ImageSpecialBonds(()))


@skipUnless(np is not None,'requires arrays extra')
class EIMRuns(TestCase):
    def test_arrays_shapes_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for mode,geometry,controls in product(('spline','analytic'),({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                p=model(mode=mode);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_deleted_model_files_json_forms_and_continued_stages(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);p=model();s=system();data=root/'model.eim';write_model(data,p);params=dict(file=data.name);entries=dict(eim=params) if dictionary else [dict(params,style='eim')];source=root/'run.json';source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(source);source.unlink();data.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
