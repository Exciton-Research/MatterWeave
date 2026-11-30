"""Variational mutual point-dipole polarization with body-axis response."""

from dataclasses import dataclass,field as dataclass_field,replace
from math import fsum,isfinite,sqrt
from typing import NamedTuple

from .core import Cell,State,particle_type
from .dipoles import DipoleCut,DipoleField,_dot
from .dipole_ewald import DipoleEwald
from .dipole_mesh import DipolePPPM
from .dipole_response import DipoleResponse
from .dipole_shifted import DipoleShiftedForce,_switches
from .electrostatics import _ewald_geometry,_ewald_state
from .interactions import _number
from .neighbors import neighbor_pairs
from .periodic_images import PeriodicImages,_ImageState
from .potentials import _VirialPotential
from .rotation import to_space
from .special_bonds import _pair_weight


class InducedDipoleSolution(NamedTuple):
    induced_body: tuple
    total_body: tuple
    induced_space: tuple
    total_space: tuple
    residual: float
    self_energy: float


def _state(value):
    if isinstance(value,State):
        return value
    settings = value.settings
    cell = settings.cell or (Cell(settings.box) if settings.box is not None else None)
    try:masses=tuple(settings.masses)
    except TypeError:masses=(float(settings.masses),)*len(value.positions)
    return State(range(len(value.positions)),masses,value.positions,value.velocities,cell,
        types=value.types,charges=value.charges,semiaxes=value.semiaxes,quaternions=value.quaternions,
        angular_momenta=value.angular_momenta,charge_velocities=getattr(value,'charge_velocities',None))


@dataclass(frozen=True)
class InducedDipoles(_VirialPotential):
    """Mutual point polarization, including permanent and periodic multipoles.

    Polarizability rows are (type,alpha) or (type,ax,ay,az), in body axes.
    Zero entries fix that induced component to zero. The complete Hessian
    must be positive definite; unstable point polarization is rejected.
    """

    polarizabilities: tuple
    electrostatics: object
    field: tuple = (0.,0.,0.)
    tolerance: float = 1e-11
    _cache: object = dataclass_field(default=None,init=False,repr=False,compare=False)
    _factor_cache: object = dataclass_field(default=None,init=False,repr=False,compare=False)
    _longrange_cache: object = dataclass_field(default=None,init=False,repr=False,compare=False)
    uses_charges = True
    equilibrates_dipoles = True

    def __post_init__(self):
        model = self.electrostatics.pair if type(self.electrostatics) is PeriodicImages else self.electrostatics
        if type(model) not in (DipoleCut,DipoleShiftedForce,DipoleEwald,DipolePPPM):
            raise ValueError('induced dipoles require a supported dipolar electrostatic model')
        if type(model) is DipolePPPM and model.differentiation != 'analytic':
            raise ValueError('induced dipoles require analytic mesh differentiation')
        rows,seen = [],set()
        for row in self.polarizabilities:
            row = tuple(row)
            if len(row) not in (2,4):
                raise ValueError('polarizability requires type,alpha or type,ax,ay,az rows')
            label = particle_type(row[0])
            if label in seen:
                raise ValueError('polarizability requires one row per particle type')
            values = row[1:]*3 if len(row) == 2 else row[1:]
            for v in values:
                _number(v,'polarizability',nonnegative=True)
                if v and not isfinite(1/v):
                    raise ValueError('inverse polarizability exceeds the finite range')
            rows.append((label,*map(float,values)))
            seen.add(label)
        if not rows:
            raise ValueError('polarizability requires at least one type')
        field_values = tuple(self.field)
        if len(field_values) != 3:
            raise ValueError('polarizing field requires three Cartesian components')
        for v in field_values:
            _number(v,'polarizing field')
        _number(self.tolerance,'polarization residual tolerance',positive=True)
        object.__setattr__(self,'polarizabilities',tuple(sorted(rows)))
        object.__setattr__(self,'field',tuple(map(float,field_values)))

    @property
    def cutoff(self):
        return self.electrostatics.cutoff if type(self.electrostatics) is not PeriodicImages else self.electrostatics.pair.cutoff

    def validate_companions(self,potentials):
        if any(p is not self and getattr(p,'uses_charges',False) for p in potentials):
            raise ValueError('induced dipoles require all electric interactions inside their electrostatic model and field')

    def _oriented(self,state):
        if state.semiaxes is not None and all(any(row) for row in state.semiaxes):
            return state
        model = self.electrostatics.pair if type(self.electrostatics) is PeriodicImages else self.electrostatics
        permanent = {row[0]:row[1:] for row in model.dipoles}
        alpha = {row[0]:row[1:] for row in self.polarizabilities}
        try:
            if any((any(permanent[t]) or len(set(alpha[t])) != 1) for i,t in enumerate(state.types)
                   if state.semiaxes is None or not any(state.semiaxes[i])):
                raise ValueError('anisotropic response or permanent body dipoles require semiaxes and orientations')
        except KeyError as exc:
            raise ValueError('polarization is missing a particle type') from exc
        # Isotropic induced moments have no independent mechanical orientation.
        # These identity axes are a local evaluation view, without adding rotor
        # degrees of freedom to the actual state, thermostat or checkpoint.
        return replace(state,semiaxes=(tuple(row if any(row) else (1.,1.,1.) for row in state.semiaxes)
                                      if state.semiaxes is not None else ((1.,1.,1.),)*len(state.ids)),
            quaternions=(tuple(q if any(axes) else (1.,0.,0.,0.) for q,axes in zip(state.quaternions,state.semiaxes))
                         if state.semiaxes is not None else ((1.,0.,0.,0.),)*len(state.ids)),
            angular_momenta=(state.angular_momenta if state.semiaxes is not None else ((0.,0.,0.),)*len(state.ids)),
            radii=None,angular_velocities=None,contact_history=())

    def solve(self,state):
        state = self._oriented(_state(state))
        key = (state.ids,state.types,state.positions,state.cell,state.quaternions,state.charges)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        model = self.electrostatics
        view = state
        if type(model) is PeriodicImages:
            if model.image_special_bonds is not None:
                model.image_special_bonds._validate_state(state)
            view = _ImageState(state,model.max_images,model.image_special_bonds)
            model = model.pair
        if type(model) not in (DipoleCut,DipoleShiftedForce):
            _ewald_state(_ewald_geometry(view,model.slab_factor),model.neutralizing_background)
        permanent = model.space_dipoles(state)
        lookup = {row[0]:row[1:] for row in self.polarizabilities}
        try:
            alpha = tuple(lookup[t] for t in state.types)
        except KeyError as exc:
            raise ValueError('polarizability is missing a particle type') from exc
        variables,by_site = [],[[] for _ in state.ids]
        for i,(q,values) in enumerate(zip(state.quaternions,alpha)):
            for a,v in enumerate(values):
                if v:
                    axis = to_space(q,tuple(float(c == a) for c in range(3)))
                    by_site[i].append(len(variables))
                    variables.append((i,a,v,axis))
        count = len(variables)
        matrix = [[0.]*count for _ in variables]
        for k,(_,_,v,_) in enumerate(variables):
            matrix[k][k] = 1/v
        electric = [list(self.field) for _ in state.ids]
        if model.special_bonds is not None:
            model.special_bonds._validate_ids(state.ids)
        pairs = neighbor_pairs(view,model.cutoff) if type(model) in (DipoleCut,DipoleShiftedForce) else ()
        for i,j,delta,squared in pairs:
            weight = _pair_weight(view,model.special_bonds,i,j,delta,coul=True)
            if type(model) is DipoleShiftedForce:
                cutoff,pair_scale = model._parameters[state.types[i],state.types[j]]
                if squared >= cutoff*cutoff:
                    continue
                weight *= pair_scale
            if weight == 0:
                continue
            if squared == 0:
                if any(alpha[i]) or any(alpha[j]) or any(permanent[i]) or any(permanent[j]) or (
                        model.include_charge_charge and state.charges[i]*state.charges[j]):
                    raise ValueError('active polarizable centers overlap')
                continue
            inverse = 1/sqrt(squared)
            scale = weight/model.dielectric
            mixed_switch,dipole_switch = 1.,1.
            if type(model) is DipoleShiftedForce:
                _,mixed_switch,dipole_switch = _switches(inverse,cutoff)
            tensor = tuple(tuple(scale*(3*delta[a]*delta[b]*inverse**5-(a == b)*inverse**3)
                                 for b in range(3)) for a in range(3))
            if type(model) is DipoleShiftedForce:
                tensor = tuple(tuple(v*dipole_switch for v in row) for row in tensor)
            for a in range(3):
                if i != j:
                    electric[i][a] += scale*state.charges[j]*delta[a]*inverse**3*mixed_switch+_dot(tensor[a],permanent[j])
                    electric[j][a] += -scale*state.charges[i]*delta[a]*inverse**3*mixed_switch+_dot(tensor[a],permanent[i])
                else:
                    electric[i][a] += _dot(tensor[a],permanent[j])
                    electric[j][a] += _dot(tensor[a],permanent[i])
            for first in by_site[i]:
                for second in by_site[j]:
                    left,right = variables[first][3],variables[second][3]
                    coupling = -fsum(left[a]*tensor[a][b]*right[b] for a in range(3) for b in range(3))
                    matrix[first][second] += coupling
                    matrix[second][first] += coupling
        if type(model) not in (DipoleCut,DipoleShiftedForce):
            geometry = (state.ids,state.types,state.positions,state.cell,state.quaternions)
            if self._longrange_cache is None or self._longrange_cache[0] != geometry:
                response = DipoleResponse(state,self.electrostatics)
                for col,(j,_,_,axis) in enumerate(variables):
                    moments = [(0.,)*3 for _ in state.ids]
                    moments[j] = axis
                    induced_field = response.fields((0.,)*len(state.ids),moments)
                    for row,(i,_,_,direction) in enumerate(variables):
                        matrix[row][col] -= _dot(direction,induced_field[i])
                for i in range(count):
                    for j in range(i):
                        matrix[i][j] = matrix[j][i] = .5*(matrix[i][j]+matrix[j][i])
                object.__setattr__(self,'_longrange_cache',(geometry,response,matrix))
            else:
                _,response,matrix = self._longrange_cache
            electric = [tuple(a+b for a,b in zip(self.field,row))
                        for row in response.fields(state.charges,permanent)]
        rhs = [_dot(axis,electric[i]) for i,_,_,axis in variables]
        # Factor the entire quadratic form even when the applied field is zero.
        # A zero-residual stationary point must not hide a polarization saddle.
        geometry = (state.ids,state.types,state.positions,state.cell,state.quaternions)
        if self._factor_cache is None or self._factor_cache[0] != geometry:
            lower = [[0.]*count for _ in variables]
            for i in range(count):
                for j in range(i+1):
                    value = matrix[i][j]-fsum(lower[i][k]*lower[j][k] for k in range(j))
                    if i == j:
                        if value <= 0 or not isfinite(value):
                            raise ValueError('induced dipoles have no stable polarization minimum')
                        lower[i][j] = sqrt(value)
                    else:
                        lower[i][j] = value/lower[j][j]
            object.__setattr__(self,'_factor_cache',(geometry,lower))
        else:
            lower = self._factor_cache[1]
        forward = []
        for i in range(count):
            forward.append((rhs[i]-fsum(lower[i][j]*forward[j] for j in range(i)))/lower[i][i])
        values = [0.]*count
        for i in reversed(range(count)):
            values[i] = (forward[i]-fsum(lower[j][i]*values[j] for j in range(i+1,count)))/lower[i][i]
        residual = max((abs(fsum(h*x for h,x in zip(row,values))-v) for row,v in zip(matrix,rhs)),default=0.)
        if not isfinite(residual) or not all(map(isfinite,values)) or residual > self.tolerance:
            raise ValueError('induced dipoles exceed their finite residual tolerance')
        induced = [[0.]*3 for _ in state.ids]
        for (i,a,_,_),v in zip(variables,values):
            induced[i][a] = v
        permanent_body = {row[0]:row[1:] for row in model.dipoles}
        total = tuple(tuple(u+p for u,p in zip(row,permanent_body[t])) for row,t in zip(induced,state.types))
        induced = tuple(map(tuple,induced))
        solution = InducedDipoleSolution(induced,total,
            tuple(to_space(q,u) for q,u in zip(state.quaternions,induced)),
            tuple(to_space(q,p) for q,p in zip(state.quaternions,total)),residual,
            fsum(.5*v*v/alpha for (_,_,alpha,_),v in zip(variables,values)))
        object.__setattr__(self,'_cache',(key,solution))
        return solution

    def space_dipoles(self,state):
        return self.solve(state).total_space

    def induced_dipoles(self,state):
        return self.solve(state).induced_space

    def _evaluate(self,state,tally):
        solution = self.solve(state)
        moments = tuple((i,*row) for i,row in enumerate(solution.total_body,1))
        relabeled = replace(self._oriented(state),types=tuple(range(1,len(state.ids)+1)))
        kernel = self.electrostatics
        def site_moments(inner):
            if type(inner) is DipoleShiftedForce:
                coefficients = tuple((i+1,j+1,*inner._parameters[state.types[i],state.types[j]])
                    for i in range(len(state.ids)) for j in range(i,len(state.ids)))
                return replace(inner,dipoles=moments,coefficients=coefficients)
            return replace(inner,dipoles=moments)
        if type(kernel) is PeriodicImages:
            kernel = replace(kernel,pair=site_moments(kernel.pair))
        else:
            kernel = site_moments(kernel)
        applied = DipoleField(self.field,moments,virial_mode='position')
        result = kernel._evaluate(relabeled,tally)
        loading = applied._evaluate(relabeled,tally)
        lower = (tuple(a+b for a,b in zip(result.virial_lower,loading.virial_lower)) if tally is not None else None)
        return replace(result,energy=result.energy+solution.self_energy+loading.energy,
            forces=tuple(tuple(a+b for a,b in zip(x,y)) for x,y in zip(result.forces,loading.forces)),
            torques=(tuple(tuple(a+b for a,b in zip(x,y)) if any(axes) else (0.,0.,0.)
                           for x,y,axes in zip(result.torques,loading.torques,state.semiaxes))
                     if state.semiaxes is not None else None),
            virial_lower=lower)
