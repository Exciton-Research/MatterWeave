"""Gay-Berne ellipsoid pairs with analytic Cartesian forces and space torques."""

from dataclasses import dataclass,field
from math import isfinite,sqrt

from .core import Evaluation,particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import LennardJonesMixture,_VirialPotential
from .pressure import _add_outer
from .rotation import matrix
from .special_bonds import SpecialBonds,_pair_weight


@dataclass(frozen=True)
class GayBerne(_VirialPotential):
    """Pair rows (i,j,epsilon,sigma,cutoff); wells (type,epsilon_a,b,c).

    State semiaxes supply particle geometry; quaternions rotate body to space.
    gamma, nu and mu follow LAMMPS pair_style gayberne. Energy shifting, when
    requested, affects LJ sphere-sphere pairs only, as in LAMMPS.
    """
    coefficients: tuple
    well_depths: tuple
    gamma: float = 1.
    nu: float = 1.
    mu: float = 2.
    mix: str = 'geometric'
    cutoff_mode: str = 'none'
    special_bonds: object = None
    cutoff: float = field(init=False)

    def __post_init__(self):
        for name in ('gamma','mu'):
            _number(getattr(self,name),name,positive=True)
        _number(self.nu,'nu',nonnegative=True)
        if self.cutoff_mode not in ('none','energy_shift'):
            raise ValueError('Gay-Berne cutoff_mode must be none or energy_shift')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('expected a SpecialBonds topology')
        rows = tuple(tuple(row) for row in self.coefficients)
        for row in rows:
            if len(row) != 5:
                raise ValueError('Gay-Berne pair rows require two types, epsilon, sigma and cutoff')
            _number(row[2],'epsilon',nonnegative=True)
            _number(row[3],'sigma',positive=True)
            _number(row[4],'cutoff',positive=True)
        mixture = LennardJonesMixture(rows,mix=self.mix)
        wells = {}
        for row in self.well_depths:
            if len(row) != 4:
                raise ValueError('Gay-Berne well rows require a type and three positive relative well depths')
            label = particle_type(row[0])
            if label in wells:
                raise ValueError('duplicate Gay-Berne relative well depths')
            for value in row[1:]:
                _number(value,'relative well depth',positive=True)
            wells[label] = tuple(map(float,row[1:]))
        labels = {row[0] for row in mixture.coefficients}
        if set(wells) != labels:
            raise ValueError('supply relative well depths for every Gay-Berne particle type')
        object.__setattr__(self,'coefficients',mixture.coefficients)
        object.__setattr__(self,'well_depths',tuple((label,*values) for label,values in sorted(wells.items())))
        object.__setattr__(self,'cutoff',mixture.cutoff)
        object.__setattr__(self,'_mixture',mixture)
        object.__setattr__(self,'_wells',wells)

    def _evaluate(self,state,tally):
        try:
            import numpy as np
        except ImportError as exc:
            raise ValueError('Gay-Berne interactions require the arrays extra') from exc
        if state.semiaxes is None:
            raise ValueError('Gay-Berne interactions require ellipsoid semiaxes and orientations')
        self._mixture._check_types(state.types)
        if self.special_bonds is not None:
            self.special_bonds._validate_ids(state.ids)
        geometry,shapes = [],{}
        for label,axes,q in zip(state.types,state.semiaxes,state.quaternions):
            if label in shapes and shapes[label] != axes:
                raise ValueError('Gay-Berne particles with the same type must have the same semiaxes')
            shapes[label] = axes
            if not any(axes):
                if len(set(self._wells[label])) != 1:
                    raise ValueError('Gay-Berne point particles require isotropic relative well depths')
                # The source's zero-shape solvent convention uses unit radius
                # in mixed contact geometry; solvent-solvent pairs use LJ.
                axes = (1.,1.,1.)
                q = (1.,0.,0.,0.)
            rotation = np.array(matrix(q))
            shape = (rotation*np.square(axes)) @ rotation.T
            depths = self._wells[label]
            energy = (rotation*np.power(depths,-1/self.mu)) @ rotation.T
            a,b,c = axes
            lshape = (a*b+c*c)*sqrt(a*b)
            spherical = a == b == c and depths[0] == depths[1] == depths[2]
            geometry.append((shape,energy,lshape,spherical))
        forces,torques = np.zeros((len(state.ids),3)),np.zeros((len(state.ids),3))
        total = 0.
        lower = [0.,0.,0.] if tally is not None else None
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            params = self._mixture._parameters[state.types[i],state.types[j]]
            epsilon,sigma_squared,cutoff_squared,shift = params
            weight = _pair_weight(state,self.special_bonds,i,j,delta)
            if weight == 0 or epsilon == 0 or squared >= cutoff_squared:
                continue
            if squared == 0:
                raise ValueError('Gay-Berne particle centers overlap')
            radius = sqrt(squared)
            first,second = geometry[i],geometry[j]
            if first[3] and second[3]:
                r6 = (sigma_squared/squared)**3
                value = 4*epsilon*r6*(r6-1)-(shift if self.cutoff_mode == 'energy_shift' else 0.)
                force = np.array(delta)*(24*epsilon*r6*(2*r6-1)/squared)
                torque_i = torque_j = np.zeros(3)
            else:
                direction = -np.array(delta)/radius
                shape = first[0]+second[0]
                inverse = np.linalg.inv(shape)
                k = inverse @ direction
                z = float(direction @ k)
                contact = sqrt(2/z)
                sigma = sqrt(sigma_squared)
                gap = radius-contact+self.gamma*sigma
                if gap <= 0:
                    raise ValueError('Gay-Berne shifted surface separation must be positive')
                rho6 = (sigma/gap)**6
                radial = 4*epsilon*rho6*(rho6-1)
                derivative = -24*epsilon*rho6*(2*rho6-1)/gap
                eta = (2*first[2]*second[2]/float(np.linalg.det(shape)))**(self.nu/2)
                l = np.linalg.solve(first[1]+second[1],direction)
                well = 2*float(direction @ l)
                chi = well**self.mu
                value = radial*eta*chi
                dh = direction+contact/(z*radius)*(k-z*direction)
                dchi = 4*self.mu*well**(self.mu-1)*(l-float(direction @ l)*direction)/radius
                force = eta*(chi*derivative*dh+radial*dchi)
                def torque(item):
                    commutator = item[0] @ inverse-inverse @ item[0]
                    axial = np.array([commutator[2,1],commutator[0,2],commutator[1,0]])
                    return (-eta*chi*derivative*contact/z*np.cross(k,item[0] @ k)-
                            value*self.nu*axial-
                            4*self.mu*radial*eta*well**(self.mu-1)*np.cross(l,item[1] @ l))
                torque_i,torque_j = torque(first),torque(second)
            if not any(state.semiaxes[i]):
                torque_i = np.zeros(3)
            if not any(state.semiaxes[j]):
                torque_j = np.zeros(3)
            total += weight*value
            if i != j:
                forces[i] += weight*force
                forces[j] -= weight*force
            torques[i] += weight*torque_i
            torques[j] += weight*torque_j
            if tally is not None:
                _add_outer(tally,delta,weight*force)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    lower[k] += delta[a]*weight*force[b]
        if not isfinite(total) or not np.isfinite(forces).all() or not np.isfinite(torques).all():
            raise ValueError('Gay-Berne energy, forces or torques exceed the finite range')
        return Evaluation(float(total),tuple(map(tuple,forces)),torques=tuple(map(tuple,torques)),
                          virial_lower=tuple(lower) if lower is not None else None)
