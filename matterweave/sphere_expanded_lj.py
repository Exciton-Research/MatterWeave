"""Expanded LJ surface gaps from current spherical radii."""

from dataclasses import dataclass,field,replace
from math import isfinite,sqrt
from types import MappingProxyType

from .core import Evaluation
from .expanded_lj import ExpandedLennardJones,ExpandedLennardJonesMixture
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_bonds import _pair_weight


class _SphereExpansion(_VirialPotential):
    def _state_parameters(self,state):
        if state.radii is None:raise ValueError('sphere-expanded LJ requires actual spherical particle radii')
        radii={}
        for t,r in zip(state.types,state.radii):radii[t]=max(r,radii.get(t,0.))
        if hasattr(self,'_parameters'):
            parameters=self._parameters
            if any((a,b) not in parameters for a in radii for b in radii):
                raise ValueError('sphere-expanded LJ requires coefficients for every evaluated type pair')
        else:parameters={(a,b):self._core for a in radii for b in radii}
        bound=max((parameters[a,b].core_cutoff+(radii[a]+radii[b])
            for a in radii for b in radii if parameters[a,b].epsilon),default=0.)
        _number(bound,'sphere-expanded LJ center cutoff',nonnegative=True)
        return parameters,bound

    def interaction_cutoff(self,state):
        """Current source-style per-type maximum center cutoff."""
        return self._state_parameters(state)[1]

    def _evaluate(self,state,tally):
        parameters,bound=self._state_parameters(state)
        if self.special_bonds is not None:self.special_bonds._validate_ids(state.ids)
        forces,energy=[[0.,0.,0.] for _ in state.ids],0.
        if not bound:return Evaluation(0.,tuple(map(tuple,forces)))
        for i,j,delta,squared in neighbor_pairs(state,bound,self.search):
            child=parameters[state.types[i],state.types[j]]
            weight=_pair_weight(state,self.special_bonds,i,j,delta)
            if not weight or not child.epsilon:continue
            shift=state.radii[i]+state.radii[j];cutoff=child.core_cutoff+shift
            if squared>=cutoff*cutoff:continue
            r=sqrt(squared);gap=r-shift
            value,radial=child.radial(gap)
            if child.cutoff_mode!='none':
                edge,edge_force=child._cutoff_values();value-=edge
                if child.cutoff_mode=='force_shift':value+=(gap-child.core_cutoff)*edge_force;radial-=edge_force
            energy+=weight*value
            addition=tuple(weight*radial*d/r for d in delta)
            if i!=j:
                for axis,f in enumerate(addition):forces[i][axis]+=f;forces[j][axis]-=f
            if tally is not None:_add_outer(tally,delta,addition)
        if (not isfinite(energy) or not all(isfinite(f) for row in forces for f in row)
                or (tally is not None and not all(map(isfinite,tally)))):
            raise ValueError('sphere-expanded LJ energy, force or virial exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class SphereExpandedLennardJones(_SphereExpansion):
    """Uniform LJ in r-radius[i]-radius[j], using live particle radii."""
    epsilon: float = 1.
    sigma: float = 1.
    core_cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)
    _core: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        child=ExpandedLennardJones(self.epsilon,self.sigma,0.,self.core_cutoff,
            cutoff_mode=self.cutoff_mode,search=self.search,special_bonds=self.special_bonds)
        object.__setattr__(self,'_core',child);object.__setattr__(self,'cutoff',self.core_cutoff)


@dataclass(frozen=True)
class SphereExpandedLennardJonesMixture(_SphereExpansion):
    """Rows (i,j,epsilon,sigma,core_cutoff) with source sphere mixing."""
    coefficients: tuple
    mix: str = 'geometric'
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)
    _parameters: object = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        rows=[]
        for row in self.coefficients:
            if len(row)!=5:raise ValueError('sphere-expanded LJ coefficients need two types, epsilon, sigma and core cutoff')
            rows.append((*row[:4],0.,row[4]))
        base=ExpandedLennardJonesMixture(rows,mix=self.mix,cutoff_mode=self.cutoff_mode,
            search=self.search,special_bonds=self.special_bonds)
        explicit={tuple(row[:2]) for row in base.coefficients};parameters={}
        for a,b,child in base._table.pairs:
            # The pinned sphere source passes zero widths to mix_energy;
            # SIXTHPOWER therefore gives zero for an unspecified cross pair.
            if self.mix=='sixthpower' and a!=b and (a,b) not in explicit:child=replace(child,epsilon=0.)
            parameters[a,b]=parameters[b,a]=child
        object.__setattr__(self,'coefficients',tuple((*r[:4],r[5]) for r in base.coefficients))
        object.__setattr__(self,'_parameters',MappingProxyType(parameters));object.__setattr__(self,'cutoff',base.cutoff)
