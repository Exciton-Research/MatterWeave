"""Integrated RE-squared ellipsoid pairs with analytic reverse derivatives."""

from dataclasses import dataclass,field
from itertools import combinations_with_replacement
from math import fsum,isfinite,pi,prod

from .core import Evaluation,particle_type
from .differentiation import Scalar,dot,reverse,sqrt,value
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .rotation import matrix
from .special_bonds import SpecialBonds,_pair_weight


def _sum(a,b):
    return tuple(tuple(x+y for x,y in zip(ra,rb)) for ra,rb in zip(a,b))


def _det(a):
    return (a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-
            a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])+
            a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]))


def _solve(a,b):
    determinant = _det(a)
    if value(determinant) <= 0:
        raise ValueError('RE-squared shape or well matrix is singular')
    # Cramer's rule on positive 3x3 tensors retains every chain-rule term.
    return tuple(_det(tuple(tuple(b[r] if c == i else a[r][c] for c in range(3))
                            for r in range(3)))/determinant for i in range(3))


def _tensor(rotation,diagonal,angles):
    base = tuple(tuple(fsum(rotation[a][k]*d*rotation[b][k] for k,d in enumerate(diagonal))
                       for b in range(3)) for a in range(3))
    generators = (((0.,0.,0.),(0.,0.,-1.),(0.,1.,0.)),
                  ((0.,0.,1.),(0.,0.,0.),(-1.,0.,0.)),
                  ((0.,-1.,0.),(1.,0.,0.),(0.,0.,0.)))
    # For a laboratory rotation, d(R D R^T)=Omega*T-T*Omega.
    derivative = [tuple(tuple(fsum(g[a][k]*base[k][b]-base[a][k]*g[k][b] for k in range(3))
                              for b in range(3)) for a in range(3)) for g in generators]
    return tuple(tuple(base[a][b]+sum(theta*d[a][b] for theta,d in zip(angles,derivative))
                       for b in range(3)) for a in range(3))


def _pair(delta,first,second,amplitude,sigma):
    tape = []
    position = tuple(Scalar(float(d),tape) for d in delta)
    turns = tuple(Scalar(0.,tape) for _ in range(6))
    radius = sqrt(dot(position,position))
    direction = tuple(d/radius for d in position)
    shapes,inverses,wells = [],[],[]
    axes1,rotation1,well1 = first
    axes2,rotation2,well2 = second
    for axes,rotation,well,angles in ((axes1,rotation1,well1,turns[:3]),(axes2,rotation2,well2,turns[3:])):
        shapes.append(_tensor(rotation,tuple(a*a for a in axes),angles))
        inverses.append(_tensor(rotation,tuple(1/(a*a) for a in axes),angles))
        wells.append(_tensor(rotation,well,angles))
    contact = sqrt(2/dot(direction,_solve(_sum(*shapes),direction)))
    gap = radius-contact
    if value(gap) <= 0:
        raise ValueError('RE-squared surface separation must be positive')
    lengths = tuple(1/sqrt(dot(direction,tuple(dot(row,direction) for row in a))) for a in inverses)
    h = tuple(tuple(shapes[0][a][b]/lengths[0]+shapes[1][a][b]/lengths[1] for b in range(3)) for a in range(3))
    volumes = prod(axes1),prod(axes2)
    eta = sum(v/(s*s) for v,s in zip(volumes,lengths))/sqrt(_det(h)/sum(lengths))
    chi = 2*dot(direction,_solve(_sum(*wells),direction))
    ratio = sigma/gap
    orient = eta*chi*ratio
    attractive = -amplitude/36*(1+3*orient)*prod(volumes)
    repulsive = amplitude/2025*ratio**6*(1+(45/56)*orient)*prod(volumes)
    for axes in (axes1,axes2):
        for a in axes:
            attractive = attractive/(a+gap/2)
            repulsive = repulsive/(a+gap/(60**(1/3)))
    energy = attractive+repulsive
    reverse(energy)
    return value(energy),tuple(-d.gradient for d in position),tuple(-d.gradient for d in turns[:3]),tuple(-d.gradient for d in turns[3:])


def _solvent_pair(delta,ellipsoid,amplitude,sigma):
    tape = []
    position = tuple(Scalar(float(d),tape) for d in delta)
    turns = tuple(Scalar(0.,tape) for _ in range(3))
    radius = sqrt(dot(position,position))
    direction = tuple(d/radius for d in position)
    axes,rotation,well = ellipsoid
    shape = _tensor(rotation,tuple((a+sigma/2)**2 for a in axes),turns)
    contact = 1/sqrt(dot(direction,_solve(shape,direction)))
    gap = radius-contact
    if value(gap) <= 0:
        raise ValueError('RE-squared solvent surface separation must be positive')
    energy_matrix = _sum(_tensor(rotation,well,turns),((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)))
    chi = 2*dot(direction,_solve(energy_matrix,direction))
    ratio = sigma/gap
    energy = 0.
    for m,n,o,p in ((-36.,0,3.,2.),(2025.,6,45/56,60**(1/3))):
        term = 3*sigma**3*p**3/(4*pi*gap**3)*amplitude/m*ratio**n*(1+o*chi*ratio)*prod(axes)
        for a in axes:
            term = term/(a+gap/p)
        energy = energy+term
    reverse(energy)
    return value(energy),tuple(-d.gradient for d in position),tuple(-d.gradient for d in turns)


@dataclass(frozen=True)
class RESquared(_VirialPotential):
    """Finite ellipsoid RE-squared: explicit A/sigma/cutoff and type wells.

    Pair rows are (type_i,type_j,Hamaker_A,sigma,cutoff). All type pairs
    must be specified. Positive semiaxes select integrated bodies; three
    zero axes select ordinary LJ solvent with no rotational degrees of freedom.
    """

    coefficients: tuple
    well_depths: tuple
    special_bonds: object = None
    cutoff: float = field(init=False)
    _parameters: object = field(init=False,repr=False,compare=False)
    _wells: object = field(init=False,repr=False,compare=False)
    mix = 'geometric'
    cutoff_mode: str = 'none'

    def __post_init__(self):
        if self.cutoff_mode not in ('none','energy_shift'):
            raise ValueError('RE-squared cutoff_mode must be none or energy_shift')
        wells,parameters = {},{}
        for row in self.well_depths:
            if len(row) != 4:
                raise ValueError('RE-squared well rows require a type and three positive values')
            label = particle_type(row[0])
            if label in wells:
                raise ValueError('duplicate RE-squared relative well depths')
            for x in row[1:]:
                _number(x,'RE-squared relative well depth',positive=True)
            wells[label] = tuple(map(float,row[1:]))
        if not wells:
            raise ValueError('RE-squared requires relative well depths')
        for row in self.coefficients:
            if len(row) != 5:
                raise ValueError('RE-squared pairs require two types, Hamaker amplitude, sigma and cutoff')
            a,b = sorted(map(particle_type,row[:2]))
            if (a,b) in parameters or a not in wells or b not in wells:
                raise ValueError('duplicate RE-squared pair or unknown well type')
            _number(row[2],'RE-squared Hamaker amplitude',nonnegative=True)
            for x in row[3:]:
                _number(x,'RE-squared sigma/cutoff',positive=True)
            parameters[a,b] = tuple(map(float,row[2:]))
        if set(parameters) != set(combinations_with_replacement(sorted(wells),2)):
            raise ValueError('RE-squared requires explicit coefficients for every type pair')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('expected a SpecialBonds topology')
        object.__setattr__(self,'coefficients',tuple((a,b,*v) for (a,b),v in sorted(parameters.items())))
        object.__setattr__(self,'well_depths',tuple((t,*v) for t,v in sorted(wells.items())))
        object.__setattr__(self,'_parameters',parameters)
        object.__setattr__(self,'_wells',wells)
        object.__setattr__(self,'cutoff',max(row[2] for row in parameters.values()))

    def _evaluate(self,state,tally):
        if state.semiaxes is None:
            raise ValueError('RE-squared requires ellipsoid/point semiaxes and orientations')
        if self.special_bonds is not None:
            self.special_bonds._validate_ids(state.ids)
        geometry,shapes = [],{}
        for label,axes,q in zip(state.types,state.semiaxes,state.quaternions):
            if label not in self._wells:
                raise ValueError('RE-squared is missing a particle type')
            if label in shapes and shapes[label] != axes:
                raise ValueError('RE-squared particles of the same type require the same semiaxes')
            shapes[label] = axes
            geometry.append((axes,matrix(q),self._wells[label]))
        energy,forces,torques = [],[[0.,0.,0.] for _ in state.ids],[[0.,0.,0.] for _ in state.ids]
        lower = [0.,0.,0.] if tally is not None else None
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            amplitude,sigma,cutoff = self._parameters[tuple(sorted((state.types[i],state.types[j])))]
            weight = _pair_weight(state,self.special_bonds,i,j,delta)
            if amplitude == 0 or weight == 0 or squared >= cutoff*cutoff:
                continue
            if squared == 0:
                raise ValueError('RE-squared particle centers overlap')
            first,second = any(geometry[i][0]),any(geometry[j][0])
            if first and second:
                e,f,ti,tj = _pair(delta,geometry[i],geometry[j],amplitude,sigma)
            elif first or second:
                e,f,torque = _solvent_pair(delta,geometry[i] if first else geometry[j],amplitude,sigma)
                ti,tj = (torque,(0.,)*3) if first else ((0.,)*3,torque)
            else:
                ratio6 = (sigma*sigma/squared)**3
                e = 4*amplitude*ratio6*(ratio6-1)
                if self.cutoff_mode == 'energy_shift':
                    edge = (sigma/cutoff)**6
                    e -= 4*amplitude*edge*(edge-1)
                f = tuple(24*amplitude*ratio6*(2*ratio6-1)/squared*d for d in delta)
                ti = tj = (0.,)*3
            energy.append(weight*e)
            force = tuple(weight*v for v in f)
            for a in range(3):
                if i != j:
                    forces[i][a] += force[a]
                    forces[j][a] -= force[a]
                torques[i][a] += weight*ti[a]
                torques[j][a] += weight*tj[a]
            if tally is not None:
                _add_outer(tally,delta,force)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    lower[k] += delta[a]*force[b]
        total = fsum(energy)
        if not isfinite(total) or any(not isfinite(v) for rows in (forces,torques) for row in rows for v in row):
            raise ValueError('RE-squared energy, force or torque exceeds the finite range')
        return Evaluation(total,tuple(map(tuple,forces)),torques=tuple(map(tuple,torques)),
                          virial_lower=tuple(lower) if lower is not None else None)
