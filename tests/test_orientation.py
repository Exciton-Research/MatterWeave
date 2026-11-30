"""Independent Legendre addition, harmonic quadrature and crystal bond order."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import cos,factorial,fsum,hypot,pi,sin,sqrt
from unittest import TestCase,skipUnless

from matterweave import (Cell,State,SpecialBonds,bond_orientational_order,orientational_coordination)
from tests.test_structure import cluster,crystal,brute_neighbors

try:
    import numpy as np
except ImportError:
    np=None


def legendre(l,x):
    # Rodrigues polynomial, evaluated independently of associated-Legendre
    # recurrences and complex spherical harmonic components.
    return sum((-1)**k*Decimal(factorial(2*l-2*k))*(x**(l-2*k) if l-2*k else Decimal(1))/(Decimal(2)**l*factorial(k)*factorial(l-k)*factorial(l-2*k)) for k in range(l//2+1))


def q_oracle(star,l):
    if not star:return 0.
    with localcontext() as ctx:
        ctx.prec=100;vectors=[tuple(map(Decimal,row[2])) for row in star];norms=[sum(v*v for v in row).sqrt() for row in vectors];value=Decimal(0)
        for i,a in enumerate(vectors):
            for j,b in enumerate(vectors):value+=legendre(l,max(Decimal(-1),min(Decimal(1),sum(x*y for x,y in zip(a,b))/(norms[i]*norms[j]))))
        return float(max(Decimal(0),value/len(star)**2).sqrt())


def zero_wigner(l):
    if l%2:return 0.
    with localcontext() as ctx:
        ctx.prec=100;half=l//2;ratio=Decimal(factorial(3*half))/factorial(half)**3;root=(Decimal(factorial(l))**3/factorial(3*l+1)).sqrt()
        return float((-1)**(3*half)*ratio*root)


def w_oracle(star,l):
    """Gauss/azimuth integration of a real Legendre field cubed.

    The Gaunt integral relates this to W_l without evaluating any general
    Wigner 3j coefficients or complex harmonics. Odd invariants vanish.
    """
    if not star or l%2:return 0.
    n=max(2,(3*l+2)//2);nodes=[]
    def polynomial(x):
        a,b=1.,x
        for k in range(2,n+1):a,b=b,((2*k-1)*x*b-(k-1)*a)/k
        return b,n*(x*b-a)/(x*x-1)
    for i in range(1,n+1):
        x=cos(pi*(i-.25)/(n+.5))
        for _ in range(30):
            p,dp=polynomial(x);step=p/dp;x-=step
            if abs(step)<3e-16:break
        p,dp=polynomial(x);nodes.append((x,2/((1-x*x)*dp*dp)))
    vectors=[tuple(v/r for v in row) for r,_,row in star];samples=max(8,3*l+2);integral=[]
    def pl(x):
        return fsum((-1)**k*factorial(2*l-2*k)*x**(l-2*k)/(2**l*factorial(k)*factorial(l-k)*factorial(l-2*k)) for k in range(l//2+1))
    for z,weight in nodes:
        xy=sqrt(1-z*z)
        for k in range(samples):
            phi=2*pi*k/samples;direction=(xy*cos(phi),xy*sin(phi),z);field=(2*l+1)/(4*pi*len(vectors))*fsum(pl(sum(a*b for a,b in zip(row,direction))) for row in vectors);integral.append(field**3*weight*2*pi/samples)
    return fsum(integral)/(sqrt((2*l+1)**3/(4*pi))*zero_wigner(l))


class OrientationalPhysics(TestCase):
    def test_independent_legendre_addition_theorem_and_real_gaunt_integrals(self):
        s=cluster();stars=brute_neighbors(s,2.8);degrees=(0,1,2,3,4,6,8);a=bond_orientational_order(s,2.8,degrees=degrees,neighbors=None,wl=True,wl_hat=True,components=6)
        for row,star,w,hat in zip(a.ql,stars,a.wl,a.wl_hat):
            for l,q,value,normalized in zip(degrees,row,w,hat):
                self.assertAlmostEqual(q,q_oracle(star,l),delta=8e-16)
                if l<=6:
                    expected=w_oracle(star,l);self.assertAlmostEqual(value,expected,delta=3e-15)
                    norm=sqrt((2*l+1)/(4*pi))*q;self.assertAlmostEqual(normalized,expected/norm**3,delta=5e-13)
                if l%2:self.assertEqual(value,0.);self.assertEqual(normalized,0.)

    def test_single_bond_known_wigner_values_and_cartesian_components(self):
        s=State((0,1),(1.,)*2,((0.,0.,0.),(0.,0.,1.)),((0.,)*3,)*2)
        for l in (0,1,2,4,6,12,24):
            a=bond_orientational_order(s,1.1,degrees=(l,),neighbors=1,wl=True,wl_hat=True,components=l);self.assertAlmostEqual(a.ql[0][0],1.,delta=3e-16);expected=zero_wigner(l);self.assertAlmostEqual(a.wl_hat[0][0],expected,delta=3e-16)
            self.assertAlmostEqual(a.wl[0][0],expected*((2*l+1)/(4*pi))**1.5,delta=3e-15)
            self.assertEqual(a.components[0][l],complex((-1)**l));self.assertEqual(a.components[1][l],1.+0.j)
        s=replace(s,positions=((0.,0.,0.),(1.,0.,0.)));a=bond_orientational_order(s,1.1,degrees=(1,),neighbors=1,components=1);self.assertEqual(a.components[0],(-sqrt(.5)+0.j,0.j,sqrt(.5)+0.j))

    def test_fcc_bcc_crystal_values_connections_and_source_reporting(self):
        for kind,n,cutoff in (('fcc',12,1.6),('bcc',8,1.9)):
            s=crystal(kind,cells=2);a=bond_orientational_order(s,cutoff,degrees=(0,2,4,6),neighbors=n,wl=True,wl_hat=True,components=6);self.assertEqual(set(orientational_coordination(s,cutoff,neighbors=n)),{n})
            if kind=='fcc':
                self.assertAlmostEqual(a.ql[0][2],sqrt(7/192),delta=2e-16);self.assertAlmostEqual(a.wl[0][2],-sqrt(14/143)*(49/4096)*pi**-1.5,delta=5e-19);self.assertAlmostEqual(a.wl_hat[0][2],-7/3*sqrt(2/429),delta=3e-16)
            for actual,source,w in zip(a.rows,a.source_rows,a.wl):
                for col,l in enumerate(a.degrees):self.assertAlmostEqual(source[len(a.degrees)+col],w[col]/sqrt(2*l+1),delta=1e-18)
                self.assertEqual(actual[8:],source[8:])
            self.assertEqual(orientational_coordination(s,cutoff,neighbors=n,ids=()),(0,)*len(s.ids))
            self.assertEqual(orientational_coordination(s,cutoff,neighbors=n,order_ids=()),(0,)*len(s.ids))

    def test_rotation_permutation_uniform_scaling_and_weak_order_threshold(self):
        s=replace(cluster(),cell=None);args=dict(degrees=(1,2,3,4,6),neighbors=None,wl=True,wl_hat=True,components=6);a=bond_orientational_order(s,2.8,**args);angle=.37;rotate=lambda row:(cos(angle)*row[0]-sin(angle)*row[1],sin(angle)*row[0]+cos(angle)*row[1],row[2]);b=bond_orientational_order(replace(s,positions=tuple(rotate(row) for row in s.positions)),2.8,**args)
        for field in ('ql','wl','wl_hat'):
            for first,second in zip(getattr(a,field),getattr(b,field)):
                for x,y in zip(first,second):self.assertAlmostEqual(x,y,delta=3e-15)
        for scale in (1e-200,1e-18,1e200):
            b=bond_orientational_order(replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions)),2.8*scale,**args)
            for first,second in zip(a.rows,b.rows):
                for x,y in zip(first,second):self.assertAlmostEqual(x,y,delta=7e-15)
        order=(4,2,0,3,1);t=replace(s,ids=tuple(s.ids[i] for i in order),positions=tuple(s.positions[i] for i in order),types=tuple(s.types[i] for i in order));self.assertEqual(bond_orientational_order(t,2.8,**args).rows,tuple(a.rows[i] for i in order))
        b=bond_orientational_order(s,2.8,**dict(args,normalization_threshold=2.));self.assertEqual(b.components,((0.j,)*13,)*5);self.assertEqual(b.wl_hat,((0.,)*5,)*5);self.assertEqual(b.ql,a.ql);self.assertEqual(b.wl,a.wl)

    def test_periodic_image_harmonics_and_connections(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.,)*3));a=bond_orientational_order(s,1.1,degrees=(0,2,4,6),neighbors=None,components=6,images=True);self.assertEqual(a.neighbor_counts,(6,));self.assertAlmostEqual(a.ql[0][2],sqrt(7/12),delta=3e-16);self.assertEqual(orientational_coordination(s,1.1,neighbors=None,images=True),(6,))
        s=State((0,1),(1.,)*2,((.2,.3,.4),(.9,.8,.7)),((0.,)*3,)*2,Cell((1.7,1.9,2.1),(.2,-.1,.3)),types=(1,2));a=bond_orientational_order(s,2.4,degrees=(2,4,6),neighbors=8,images=True);stars=brute_neighbors(s,2.4,True)
        for row,star in zip(a.ql,stars):
            for l,q in zip(a.degrees,row):self.assertAlmostEqual(q,q_oracle(sorted(star)[:8],l),delta=8e-16)

    def test_groups_exclusions_overlap_and_invalid_inputs(self):
        s=cluster();a=bond_orientational_order(s,2.8,degrees=(4,),neighbors=None,ids=(11,));self.assertEqual(a.ql[1:],((0.,),)*4);self.assertGreater(a.ql[0][0],0.)
        a=bond_orientational_order(s,2.8,neighbors=12,components=6,wl=True,wl_hat=True);self.assertEqual(a.rows,((0.,)*(15+26),)*5)
        overlap=replace(s,positions=(s.positions[0],s.positions[0],*s.positions[2:]))
        with self.assertRaises(ValueError):bond_orientational_order(overlap,2.8,neighbors=None)
        self.assertEqual(bond_orientational_order(overlap,2.8,neighbors=None,ids=()).ql,((0.,)*5,)*5)
        special=SpecialBonds(((11,27),),lj=(0.,1.,1.),coul=(0.,1.,1.));self.assertEqual(bond_orientational_order(overlap,2.8,neighbors=None,special_bonds=special).neighbor_counts,(3,3,4,4,4))
        for kwargs in (dict(degrees=()),dict(degrees=(4,4)),dict(degrees=(-1,)),dict(degrees=(65,)),dict(degrees=(True,)),dict(degrees=4),dict(neighbors=0),dict(wl=1),dict(components=3),dict(normalization_threshold=-1.),dict(max_terms=1)):
            with self.assertRaises(ValueError):bond_orientational_order(s,2.8,**kwargs)
        for threshold in (-1.,1.,True):
            with self.assertRaises(ValueError):orientational_coordination(s,2.8,threshold=threshold)


@skipUnless(np is not None,'requires arrays extra')
class OrientationalContinuation(TestCase):
    def test_snapshot_invariants_and_connections_after_ensemble_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(cluster(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observables(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box))
            return bond_orientational_order(current,2.4,degrees=(2,4,6),neighbors=None,wl=True,wl_hat=True,components=6),orientational_coordination(current,2.4,neighbors=None)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*5),dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[3])
                for a,b in zip(restart(saved,steps=5,pressure=True),frames[3:]):self.assertEqual(observables(a),observables(b))

    def test_strict_connections_invalid_norms_and_scalar_normalization(self):
        s=cluster()
        self.assertEqual(orientational_coordination(s,2.8,neighbors=12,threshold=0.),(0,)*5)
        self.assertEqual(orientational_coordination(s,2.8,neighbors=12,threshold=-.1),(4,)*5)
        a=bond_orientational_order(s,np.float32(2.4),degrees=(np.int64(4),np.int64(6)),neighbors=np.int64(3),components=np.int64(6))
        b=bond_orientational_order(s,float(np.float32(2.4)),degrees=(4,6),neighbors=3,components=6);self.assertEqual(a,b)
