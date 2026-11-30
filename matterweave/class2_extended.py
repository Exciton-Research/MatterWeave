"""Sixth-order Class II bending and dissociation-aware Class II cross terms."""

from dataclasses import dataclass
from math import cos,exp,expm1,sin

from .class2 import _Class2,_add,_angle,_angle_force,_angles,_bond,_length,_positive
from .interactions import _number
from .potentials import _dot,_torsion


def _stretch(radius,reference,alpha):
    """Bounded extension and its radial derivative, accurate at equilibrium."""
    argument=-alpha*(radius-reference)
    try:return -expm1(argument),alpha*exp(argument)
    except OverflowError as exc:raise ValueError('Class II dissociation exponential exceeds the finite range') from exc


class _ExtendedAngles(_Class2):
    def __post_init__(self):
        xe=self._dissociation
        self._initialize('angles',3,(('coefficients',4 if xe else 6),
            ('bond_bond',4 if xe else 3),('bond_angle',6 if xe else 4)))
        for row in self._params['coefficients'].values():_angles(row[:1],'equilibrium angle')
        for name in ('bond_bond','bond_angle'):
            for row in self._params[name].values():
                _positive(row[-2:],'equilibrium length')
                if xe:
                    for a in (row[1:2] if name=='bond_bond' else row[2:4]):
                        _number(a,'Class II dissociation inverse length',nonnegative=True)

    def _interaction(self,x,forces,label):
        theta0,*coefficients=self._params['coefficients'][label]
        geometry=_angle(x[0],x[2]);d=geometry[0]-theta0
        energy=sum(k*d**n for n,k in enumerate(coefficients,2))
        angular=sum(n*k*d**(n-1) for n,k in enumerate(coefficients,2))
        radii=_length(x[0]),_length(x[2]);radial=[0.,0.]
        row=self._params['bond_bond'].get(label)
        if row is not None:
            if self._dissociation:
                amplitude,alpha,r1,r2=row
                a,da=_stretch(radii[0],r1,alpha);b,db=_stretch(radii[1],r2,alpha)
            else:
                amplitude,r1,r2=row;a,b=radii[0]-r1,radii[1]-r2;da,db=1.,1.
            energy+=amplitude*a*b
            radial[0]+=amplitude*da*b;radial[1]+=amplitude*db*a
        row=self._params['bond_angle'].get(label)
        if row is not None:
            if self._dissociation:
                first,second,alpha1,alpha2,r1,r2=row
                a,da=_stretch(radii[0],r1,alpha1);b,db=_stretch(radii[1],r2,alpha2)
            else:
                first,second,r1,r2=row;a,b=radii[0]-r1,radii[1]-r2;da,db=1.,1.
            coupling=first*a+second*b
            energy+=coupling*d;angular+=coupling
            radial[0]+=first*da*d;radial[1]+=second*db*d
        _angle_force(forces,(0,1,2),geometry,angular)
        for i,r,derivative in zip((0,2),radii,radial):_bond(forces,i,1,x[i],r,derivative)
        return energy


@dataclass(frozen=True)
class Class2P6Angles(_ExtendedAngles):
    """Sixth-order bending with ordinary Class II bond-bond/bond-angle terms."""
    angles: tuple
    coefficients: tuple
    bond_bond: tuple = ()
    bond_angle: tuple = ()
    _dissociation = False


@dataclass(frozen=True)
class Class2XEAngles(_ExtendedAngles):
    """Quartic bending with bounded exponential bond cross terms.

    bond_bond: (type,D,alpha,r1,r2).
    bond_angle: (type,D1,D2,alpha1,alpha2,r1,r2).
    """
    angles: tuple
    coefficients: tuple
    bond_bond: tuple = ()
    bond_angle: tuple = ()
    _dissociation = True


@dataclass(frozen=True)
class Class2XEDihedrals(_Class2):
    """Class II torsions with bounded middle/end-bond and bond-bond-13 terms."""
    dihedrals: tuple
    coefficients: tuple
    middle_bond_torsion: tuple = ()
    end_bond_torsion: tuple = ()
    angle_torsion: tuple = ()
    angle_angle_torsion: tuple = ()
    bond_bond13: tuple = ()

    def __post_init__(self):
        self._initialize('dihedrals',4,(('coefficients',6),('middle_bond_torsion',5),
            ('end_bond_torsion',10),('angle_torsion',8),('angle_angle_torsion',3),('bond_bond13',4)))
        for name,count,alpha_indices in (('middle_bond_torsion',1,(0,)),('end_bond_torsion',2,(0,1)),
                                         ('bond_bond13',2,(1,))):
            for row in self._params[name].values():
                _positive(row[-count:],'equilibrium length')
                for i in alpha_indices:_number(row[i],'Class II dissociation inverse length',nonnegative=True)
        for name in ('angle_torsion','angle_angle_torsion'):
            for row in self._params[name].values():_angles(row[-2:],'equilibrium angle')

    def _interaction(self,x,forces,label):
        left,axis=x[0],x[2];right=tuple(a-b for a,b in zip(x[3],axis))
        radii=tuple(_length(v) for v in (left,axis,right))
        geometries=(_angle(left,axis),_angle(tuple(-a for a in axis),right))
        angular,radial=[0.,0.],[0.,0.,0.]
        def law(phi):
            energy,derivative=0.,0.
            coefficients=self._params['coefficients'][label]
            for n,(k,phase) in enumerate(zip(coefficients[::2],coefficients[1::2]),1):
                energy+=k*(1.-cos(n*phi-phase));derivative+=n*k*sin(n*phi-phase)
            cosines=tuple(cos(n*phi) for n in (1,2,3))
            derivatives=tuple(-n*sin(n*phi) for n in (1,2,3))
            def couple(factor,slope,coeffs,target,position):
                nonlocal energy,derivative
                polynomial=_dot(coeffs,cosines)
                energy+=factor*polynomial;derivative+=factor*_dot(coeffs,derivatives)
                target[position]+=slope*polynomial
            row=self._params['middle_bond_torsion'].get(label)
            if row is not None:
                alpha,*coeffs,reference=row
                factor,slope=_stretch(radii[1],reference,alpha)
                couple(factor,slope,coeffs,radial,1)
            row=self._params['end_bond_torsion'].get(label)
            if row is not None:
                alpha1,alpha3=row[:2]
                for k,alpha,coeffs,reference in ((0,alpha1,row[2:5],row[8]),(2,alpha3,row[5:8],row[9])):
                    factor,slope=_stretch(radii[k],reference,alpha)
                    couple(factor,slope,coeffs,radial,k)
            row=self._params['angle_torsion'].get(label)
            if row is not None:
                for k in range(2):couple(geometries[k][0]-row[6+k],1.,row[3*k:3*k+3],angular,k)
            row=self._params['angle_angle_torsion'].get(label)
            if row is not None:
                amplitude,t1,t2=row;a,b=geometries[0][0]-t1,geometries[1][0]-t2
                energy+=amplitude*a*b*cos(phi);derivative-=amplitude*a*b*sin(phi)
                angular[0]+=amplitude*b*cos(phi);angular[1]+=amplitude*a*cos(phi)
            row=self._params['bond_bond13'].get(label)
            if row is not None:
                amplitude,alpha,r1,r3=row
                a,da=_stretch(radii[0],r1,alpha);b,db=_stretch(radii[2],r3,alpha)
                energy+=amplitude*a*b;radial[0]+=amplitude*da*b;radial[2]+=amplitude*db*a
            return energy,-derivative
        energy,additions=_torsion(left,axis,right,(),law=law)
        for i,addition in enumerate(additions):_add(forces,i,addition)
        for i,j,vector,r,d in zip((0,2,3),(1,1,2),(left,axis,right),radii,radial):_bond(forces,i,j,vector,r,d)
        for ids,geometry,derivative in zip(((0,1,2),(1,2,3)),geometries,angular):_angle_force(forces,ids,geometry,derivative)
        return energy
