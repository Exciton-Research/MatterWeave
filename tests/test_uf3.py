"""UF3 counting, independent de Boor splines, complete images and native runs."""

from bisect import bisect_right
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import combinations,combinations_with_replacement,product
import json
from math import fsum,hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import UF3,Cell,State,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from matterweave.uf3 import _Basis,_PairSpline,_TensorSpline

try:
    import numpy as np
except ImportError:
    np=None


def knots(cut,nonuniform=False):
    return (.2,)*4+((.53,.91,1.31) if nonuniform and cut==1.8 else (.61,1.42,2.37) if nonuniform else ())+(cut,)*4


def model(alloy=False,nonuniform=False,body_order=3):
    elements=('A','B') if alloy else ('A',);pairs=[];triplets=[]
    for index,(a,b) in enumerate(combinations_with_replacement(elements,2)):
        t=knots(3.,nonuniform);c=tuple((.1+.03*index)*(i+1) if i<len(t)-7 else 0. for i in range(len(t)-4))
        pairs.append((a,b,3.,t,c))
    if body_order==3:
        for center,a in enumerate(elements):
            for index,(b,c) in enumerate(combinations_with_replacement(elements,2)):
                ts=(knots(1.8,nonuniform),)*2+(knots(3.6,nonuniform),);n,m,l=(len(t)-4 for t in ts);amplitude=.02+.03*center+.01*index
                tensor=tuple(tuple(tuple(amplitude*(i+1)*(j+1)*(k+1)*(1+.17*i if b!=c else 1.) if i<n-3 and j<m-3 and k<l-3 else 0.
                    for k in range(l)) for j in range(m)) for i in range(n))
                triplets.append((a,b,c,(1.8,1.8,3.6),ts,tensor))
    return UF3(elements,tuple(pairs),tuple(triplets),body_order=body_order,units='lj')


def system(alloy=False,cell=None):
    return State(range(4),(1.,1.,1.,1.),((2.,2.,2.),(3.1,2.1,2.),(2.4,3.2,2.3),(4.1,3.,2.8)),
        ((.03,.02,-.01),(-.01,.03,.02),(.02,-.02,.01),(-.03,-.01,-.02)),cell or Cell((9.,10.,11.),(.3,-.2,.4)),types=(1,2,1,2) if alloy else (1,)*4)


def write_model(path,p,spacing=None):
    rows=[]
    def line(row):return ' '.join(str(x) if isinstance(x,str) else format(x,'.17g') for x in row)
    for a,b,cut,t,c in p.pairs:
        tag=spacing or ('nk' if len(set(t))>2 else 'uk')
        rows+=['#UF3 POT UNITS: '+p.units,'2B '+a+' '+b+' 0 3 '+tag,line((cut,len(t))),line(t),str(len(c)),line(c),'#']
    for a,b,c,cuts,ts,tensor in p.triplets:
        tag=spacing or ('nk' if any(len(set(t))>2 for t in ts) else 'uk')
        rows+=['#UF3 POT UNITS: '+p.units,'3B '+a+' '+b+' '+c+' 0 3 '+tag,line(tuple(reversed(cuts))+tuple(len(t) for t in reversed(ts)))]
        rows.extend(line(t) for t in reversed(ts));rows.append(line((len(tensor),len(tensor[0]),len(tensor[0][0]))))
        rows.extend(line(r) for plane in tensor for r in plane);rows.append('#')
    path.write_text('\n'.join(rows)+'\n')


def de_boor(t,c,q,degree=3):
    """Independent 80 digit de Boor evaluation; production uses Cox bases."""
    with localcontext() as ctx:
        ctx.prec=80;t=tuple(Decimal(x) for x in t);c=tuple(Decimal(x) for x in c);q=Decimal(q)
        span=min(len(c)-1,max(degree,bisect_right(t,q)-1));d=list(c[span-degree:span+1])
        for level in range(1,degree+1):
            for j in range(degree,level-1,-1):
                i=j+span-degree;den=t[i+degree-level+1]-t[i];alpha=(q-t[i])/den if den else Decimal(0)
                d[j]=(1-alpha)*d[j-1]+alpha*d[j]
        return +d[degree]


def curve(t,c,q):
    with localcontext() as ctx:
        ctx.prec=80
        d=tuple(3*(Decimal(c[i+1])-Decimal(c[i]))/(Decimal(t[i+4])-Decimal(t[i+1])) if t[i+4]!=t[i+1] else Decimal(0) for i in range(len(c)-1))
        return float(de_boor(t,c,q)),float(de_boor(t[1:-1],d,q,2))


def independent_triplet(row,radii):
    *_,cuts,ts,c=row
    if any(r<t[3] or r>=cut for r,t,cut in zip(radii,ts,cuts)):return 0.,(0.,)*3
    # Contract entire coefficient arrays by de Boor, separately along each axis.
    values=[];derivatives=[]
    for plane in c:
        along=[curve(ts[2],r,radii[2]) for r in plane]
        v,d=curve(ts[1],tuple(r[0] for r in along),radii[1]);dc=curve(ts[1],tuple(r[1] for r in along),radii[1])[0]
        values.append(v);derivatives.append((d,dc))
    v,da=curve(ts[0],values,radii[0]);db=curve(ts[0],tuple(r[0] for r in derivatives),radii[0])[0];dc=curve(ts[0],tuple(r[1] for r in derivatives),radii[0])[0]
    return v,(da,db,dc)


def oracle(p,s,extent=3):
    """Directed real-space lattice sums, independent of production neighbors."""
    mapping=dict(p.type_elements);pairs={(a,b):row for row in p.pairs for a,b in ((row[0],row[1]),(row[1],row[0]))}
    triples={row[:3]:row for row in p.triplets};force=[[0.]*3 for _ in s.ids];virial=[[0.]*3 for _ in range(3)];energies=[]
    ranges=tuple(range(-extent,extent+1) if f else (0,) for f in s.cell.periodic) if s.cell else ((0,),)*3
    def edge(i,j,w,r,d,factor=1.):
        f=tuple(-d*x/r*factor if r else 0. for x in w)
        for axis in range(3):
            if i!=j:force[j][axis]+=f[axis];force[i][axis]-=f[axis]
            for other in range(3):virial[axis][other]+=w[axis]*f[other]
    for i,xi in enumerate(s.positions):
        if mapping[s.types[i]]=='NULL':continue
        a=mapping[s.types[i]];neighbors=[]
        for j,xj in enumerate(s.positions):
            if mapping[s.types[j]]=='NULL':continue
            b=mapping[s.types[j]];row=pairs[a,b]
            for shift in product(*ranges):
                if i==j and shift==(0,0,0):continue
                translation=s.cell.cartesian(shift) if s.cell else (0.,)*3;w=tuple(y+z-x for x,y,z in zip(xi,xj,translation));r=hypot(*w)
                if r<row[2]:
                    v,d=curve(row[3],row[4],r);energies.append(v);edge(i,j,w,r,d)
                if p.body_order==3 and r<p.cutoff:neighbors.append((j,b,w,r))
        for (j,b,wj,rij),(k,c,wk,rik) in combinations(neighbors,2):
            if b>c:j,k=k,j;b,c=c,b;wj,wk=wk,wj;rij,rik=rik,rij
            row=triples[a,b,c];bridge=tuple(y-x for x,y in zip(wj,wk));rjk=hypot(*bridge);v,d=independent_triplet(row,(rij,rik,rjk));energies.append(v)
            edge(i,j,wj,rij,d[0]);edge(i,k,wk,rik,d[1]);edge(j,k,bridge,rjk,d[2])
    return fsum(energies),tuple(map(tuple,force)),tuple(virial[a][b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)))


class UF3Physics(TestCase):
    def test_independent_de_boor_basis_and_bernstein_counting(self):
        for nonuniform in (False,True):
            p=model(nonuniform=nonuniform,body_order=2);_,_,cut,t,c=p.pairs[0];basis=_Basis(t);spline=_PairSpline(cut,basis,c)
            for r in (.2,.21,.61,.7,1.42,2.,2.37,2.999999):
                expected=curve(t,c,r);actual=spline.sample(r,{})
                for a,b in zip(actual,expected):self.assertAlmostEqual(a,b,delta=2e-15)
                self.assertAlmostEqual(sum(v for i,v,d in basis.sample(r,{})),1.,delta=2e-15)
                self.assertAlmostEqual(sum(d for i,v,d in basis.sample(r,{})),0.,delta=4e-15)
                if not nonuniform:
                    v=.1*((3-r)/2.8)**3;d=-.3*(3-r)**2/2.8**3
                    self.assertAlmostEqual(actual[0],v,delta=3e-17);self.assertAlmostEqual(actual[1],d,delta=4e-17)
                    s=State((7,12),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2)
                    a=evaluate(s,(p,));self.assertAlmostEqual(a.energy,2*v,delta=6e-17);self.assertAlmostEqual(a.forces[1][0],-2*d,delta=8e-17)
        self.assertEqual(_Basis((.2,)*4+(3.,)*4).sample(3.,{})[-1][1],1.)

    def test_independent_tensor_alloy_forces_and_all_affine_work(self):
        h=1e-6
        for alloy,nonuniform in product((False,True),repeat=2):
            p=model(alloy,nonuniform);s=system(alloy);a=evaluate(s,(p,),virial=True);energy,forces,virial=oracle(p,replace(s,cell=None))
            self.assertAlmostEqual(a.energy,energy,delta=3e-16)
            for actual,expected in zip(a.forces,forces):
                for x,y in zip(actual,expected):self.assertAlmostEqual(x,y,delta=8e-15)
            for x,y in zip(a.virial,virial):self.assertAlmostEqual(x,y,delta=8e-15)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=2e-9)
            self.affine(p,s,a,h)

    def affine(self,p,s,a,h=1e-6):
        index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for first,second in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                values.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(values[1]-values[0])/(2*h),delta=4e-9)

    def test_primitive_self_images_and_unfolded_triangle_bridges(self):
        p=model();s=State((81,),(1.,),((.3,.4,.2),),((0.,)*3,),Cell((1.5,)*3));a=evaluate(s,(p,),virial=True)
        expected=oracle(p,s)
        self.assertEqual(a.forces,((0.,)*3,))
        self.assertGreater(a.energy,0.)
        self.assertAlmostEqual(a.energy,expected[0],delta=1e-15)
        for x,y in zip(a.virial,expected[2]):self.assertAlmostEqual(x,y,delta=2e-15)
        self.affine(p,s,a)
        for periodic in ((True,True,False),(True,False,False),(False,)*3):
            s=replace(system(),cell=Cell((2.7,3.2,3.6),(.2,-.3,.4),periodic));a=evaluate(s,(p,),virial=True);e,f,v=oracle(p,s)
            self.assertAlmostEqual(a.energy,e,delta=3e-15)
            for x,y in zip(sum(a.forces,()),sum(f,())):self.assertAlmostEqual(x,y,delta=3e-15)
            for x,y in zip(a.virial,v):self.assertAlmostEqual(x,y,delta=4e-15)
            self.affine(p,s,a)

    def test_reordering_aliases_null_winding_and_search_methods(self):
        p=model(True,True);s=system(True);expected=evaluate(s,(p,),virial=True)
        for search in ('auto','all','cell'):
            self.assertEqual(evaluate(s,(replace(p,search=search),),virial=True),expected)
        order=(3,1,0,2);r=replace(s,ids=tuple(s.ids[i]+10 for i in order),masses=tuple(s.masses[i] for i in order),positions=tuple(s.positions[i] for i in order),velocities=tuple(s.velocities[i] for i in order),types=tuple(s.types[i] for i in order));a=evaluate(r,(p,),virial=True)
        self.assertAlmostEqual(a.energy,expected.energy,delta=2e-16)
        for i,row in enumerate(a.forces):
            for x,y in zip(row,expected.forces[order[i]]):self.assertAlmostEqual(x,y,delta=2e-15)
        p=replace(p,type_elements=((4,'A'),(9,'B'),(7,'NULL')));s=replace(s,types=(4,9,4,9))
        self.assertEqual(evaluate(s,(p,),virial=True),expected)
        s=replace(s,ids=(*s.ids,99),masses=(*s.masses,1.),positions=(*s.positions,s.positions[0]),velocities=(*s.velocities,(0.,)*3),types=(*s.types,7),charges=(*s.charges,0.));a=evaluate(s,(p,),virial=True)
        self.assertEqual(a.energy,expected.energy);self.assertEqual(a.forces,(*expected.forces,(0.,)*3))
        x=list(s.positions);x[1]=tuple(a+b for a,b in zip(x[1],s.cell.cartesian((2,-1,1))));a=evaluate(replace(s,positions=x),(p,),virial=True)
        self.assertAlmostEqual(a.energy,expected.energy,delta=2e-14)
        for x,y in zip(sum(a.forces,()),sum((*expected.forces,(0.,)*3),())):self.assertAlmostEqual(x,y,delta=8e-14)

    def test_file_axes_body_order_serde_and_domains(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'model.uf3'
            for alloy,nonuniform,order in product((False,True),(False,True),(2,3)):
                p=model(alloy,nonuniform,order);write_model(path,p)
                self.assertEqual(UF3.from_file(path,body_order=order),p)
                self.assertEqual(potential_from_spec(dict(style='uf3',file=path.name,body_order=order),base_directory=root),p)
                self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
                self.assertEqual(UF3.from_file(path,body_order=2).triplets,())
            valid=path.read_text();path.write_text(valid.replace(' 0 3 nk',' 0 3 uk'))
            with self.assertRaises(ValueError):UF3.from_file(path)
            for text in (valid.replace(' 0 3 nk',' 1 3 nk'),valid+'\n12\n',valid.replace('UNITS: lj','UNITS:',1),'#UF3 POT UNITS: lj\n2B A A 0 3 uk\n1 8\n0 0 0 0 0 0 0 0\n4\n0 0 0 0\n'):
                path.write_text(text)
                with self.assertRaises((ValueError,RuntimeError)):UF3.from_file(path)
        p=model()
        for change in (dict(body_order=True),dict(body_order=2),dict(max_images=0),dict(max_sites=True),dict(pairs=()),dict(triplets=()),dict(type_elements=((1,'unknown'),))):
            with self.assertRaises(ValueError):replace(p,**change)
        for ts in ((0.,)*8,(0.,)*4+(1.,)*5,(1.,)*4+(.5,)*4):
            with self.assertRaises(ValueError):_Basis(ts)
        pair=p.pairs[0]
        with self.assertRaises(ValueError):replace(p,pairs=((*pair[:3],pair[3],pair[4][:-1]),))
        s=system();x=list(s.positions);x[1]=x[0]
        with self.assertRaises(ValueError):evaluate(replace(s,positions=x),(p,))
        with self.assertRaises(ValueError):evaluate(replace(s,types=(2,)*4),(p,))
        primitive=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1.5,)*3))
        for params in (dict(max_images=1),dict(max_sites=1)):
            with self.assertRaises(ValueError):evaluate(primitive,(replace(p,**params),))
        zero=replace(p,pairs=tuple((*row[:4],(0.,)*len(row[4])) for row in p.pairs),triplets=tuple((*row[:5],tuple(tuple((0.,)*len(r) for r in plane) for plane in row[5])) for row in p.triplets))
        self.assertEqual(evaluate(replace(s,positions=x),(zero,)).energy,0.)


@skipUnless(np is not None,'requires arrays extra')
class UF3Runs(TestCase):
    def test_all_orders_baths_finite_particles_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            for order,alloy in product((2,3),(False,True)):
                p=model(alloy,True,order);s=system(alloy,Cell((9.,10.,11.)))
                for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_protocol_file_embedding_deleted_sources_and_scalar_array(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.core import velocity_verlet
        from matterweave.array_md import periodic_md
        p=model(True,True);s=system(True,Cell((9.,10.,11.)))
        scalar=list(velocity_verlet(s,(p,),dt=.0001,steps=5));arrays=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=5))
        for a,b in zip(scalar,arrays):np.testing.assert_allclose(a[0].positions,b.positions,rtol=0.,atol=2e-15)
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'model.uf3';write_model(path,p);source=root/'run.json';params=dict(file=path.name)
                entries=dict(uf3=params) if dictionary else [dict(params,style='uf3')]
                system_spec=dict(ids=s.ids,masses=s.masses,positions=s.positions,velocities=s.velocities,types=s.types,box=s.cell.lengths)
                system_spec.pop('ids')
                source.write_text(json.dumps(dict(system_spec,version=1,potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);self.assertIn(path.resolve(),run.source_paths);path.unlink();source.unlink()
                frames=list(run_protocol(run,pressure=True));saved=root/'saved.npz';save_checkpoint(saved,frames[2])
                for a,b in zip(restart(saved,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)
