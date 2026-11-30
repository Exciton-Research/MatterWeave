"""Conservative angle/angle/torsion envelopes for periodic molecular tables."""

from dataclasses import dataclass
from math import atan2,fsum,hypot,isfinite

from .core import Evaluation,particle_type
from .dihedral_tables import TabulatedDihedrals
from .interactions import _number
from .potentials import _VirialPotential,_torsion
from .pressure import _add_outer
from .spherical_dihedrals import _cross,_dot


def _envelope(theta,k,lower,upper):
    if theta<=lower:return k,0.
    d=theta-lower;width=upper-lower;ratio=d/width
    return k*(1-ratio*ratio),-2*k*ratio/width


class _WeightedTorsions(_VirialPotential):
    def __init__(self,dihedrals,curve,parameters):self.dihedrals,self.curve,self.parameters=dihedrals,curve,parameters

    def _evaluate(self,state,tally):
        lookup={pid:i for i,pid in enumerate(state.ids)};forces=[[0.,0.,0.] for _ in state.ids];energies=[]
        for group in self.dihedrals:
            if any(pid not in lookup for pid in group):raise ValueError('unknown bend-weighted dihedral particle ID')
            k,lower,upper=self.parameters
            if not k or self.curve.constant==0.:continue
            i,j,m,l=(lookup[pid] for pid in group);left,axis,right=state.displacement(i,j),state.displacement(m,j),state.displacement(l,m)
            ra,rb,rc=hypot(*left),hypot(*axis),hypot(*right)
            if not min(ra,rb,rc):raise ValueError('active bend-weighted dihedrals require nonzero bond lengths')
            u,v,w=(tuple(x/r for x in arm) for arm,r in zip((left,axis,right),(ra,rb,rc)))
            c1,cw=max(-1.,min(1.,_dot(u,v))),max(-1.,min(1.,_dot(v,w)))
            s1,s2=hypot(*_cross(v,u)),hypot(*_cross(v,w))
            g1,d1=_envelope(atan2(s1,c1),k,lower,upper);g2,d2=_envelope(atan2(s2,-cw),k,lower,upper)
            if not g1 and not g2:continue
            if self.curve.constant is not None:
                base=self.curve.constant;energy=g1*g2*base;additions=[[0.,0.,0.] for _ in range(4)]
            else:
                captured=[]
                def law(phi):
                    value,force=self.curve.sample(phi);captured.append(value)
                    return g1*g2*value,g1*g2*force
                energy,terms=_torsion(left,axis,right,(),law=law);base=captured[0];additions=[list(row) for row in terms]
            energies.append(energy);t1,t2=base*d1*g2,base*g1*d2
            if (t1 and not s1) or (t2 and not s2):raise ValueError('bend-weighted energy has a nonstationary collinear cusp')
            for a in range(3):
                if t1:
                    fi=(t1/ra)*((v[a]-c1*u[a])/s1);fm=(t1/rb)*((u[a]-c1*v[a])/s1)
                    additions[0][a]+=fi;additions[2][a]+=fm;additions[1][a]-=fi+fm
                if t2:
                    fj=(t2/rb)*((w[a]-cw*v[a])/s2);fl=-(t2/rc)*((v[a]-cw*w[a])/s2)
                    additions[1][a]+=fj;additions[3][a]+=fl;additions[2][a]-=fj+fl
            for pid,addition in zip((i,j,m,l),additions):
                for a,value in enumerate(addition):forces[pid][a]+=value
            if tally is not None:
                _add_outer(tally,left,additions[0]);_add_outer(tally,axis,additions[2]);_add_outer(tally,tuple(a+b for a,b in zip(axis,right)),additions[3])
        energy=fsum(energies)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):raise ValueError('bend-weighted dihedral result exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class BendWeightedDihedrals(TabulatedDihedrals):
    """Source table/cut quadratic envelope, U=g(theta1)*g(theta2)*table(phi).

    Envelopes are (type,K,theta_lower,theta_upper), native radians. As in
    the source, the quadratic continues beyond its zero at theta_upper.
    """
    envelopes: tuple = ()

    def __post_init__(self):
        super().__post_init__();parameters={};rows=[]
        for row in self.envelopes:
            if len(row)!=4:raise ValueError('bend-weighted envelopes require type, scale, lower and upper radians')
            label=particle_type(row[0])
            if label in parameters:raise ValueError('duplicate bend-weighted envelope type')
            for value in row[1:]:_number(value,'bend-weighted envelope coefficient')
            k,lower,upper=map(float,row[1:])
            if not isfinite(upper-lower) or upper==lower:raise ValueError('bend-weighted reference angles must have a finite nonzero separation')
            parameters[label]=(k,lower,upper);rows.append((label,k,lower,upper))
        if set(parameters)!={row[0] for row in self.coefficients}:raise ValueError('bend-weighted envelope types must match all table coefficient types')
        terms=tuple(_WeightedTorsions(child.dihedrals,child.curve,parameters[row[0]]) for row,child in zip(self.coefficients,self._terms))
        object.__setattr__(self,'envelopes',tuple(rows));object.__setattr__(self,'_terms',terms)
