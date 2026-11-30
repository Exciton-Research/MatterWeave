"""Explicit typed radial pair tables and the Born-Mayer-Huggins ionic law."""

from dataclasses import dataclass,field
from math import exp,hypot,isfinite,sqrt
from types import MappingProxyType

from .core import Evaluation,particle_type
from .mofff import DampedBuckingham
from .special_radial import Beck,Pirani,WangFrenkel
from .nm_pairs import NMPair,SplitNMPair
from .dielectric_correction import DielectricCorrection
from .fluid_radial import BornGaussian,Pedone,UhlenbeckFord,HarmonicRepulsion
from .momb import MOMB
from .softcore_accumulation import _range_radial
from fractions import Fraction
from sys import float_info
from .softcore_lj import SoftCoreLennardJones
from .softcore_coulomb import SoftCoreCoulomb
from .gapsys_coulomb import GapsysCoulomb
from .softcore_morse import SoftCoreMorse
from .softcore_charmm import SoftCoreCharmmLennardJones
from .softcore_ewald_real import SoftCoreEwaldReal
from .gapsys_lj import GapsysLennardJones,GapsysClass2LennardJones
from .softcore_class2 import SoftCoreClass2LennardJones
from .zero_pair import ZeroPair
from .slater_coulomb import SlaterCoulomb
from .gromacs import GromacsLennardJones,GromacsCoulomb
from .relres import RelResLennardJones,RelResPairs
from .interactions import Buckingham,Morse,SoftPair,Yukawa,_number,_RadialPair
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_bonds import SpecialBonds,_pair_weight
from .mie import Mie
from .zbl import ZBL
from .gaussian_pairs import GaussianPair,GaussianBarrier
from .expanded_lj import ExpandedLennardJones
from .cubic_lj import CubicLennardJones
from .cosine_pair import CosineSquaredPair
from .smooth_lj import SmoothLennardJones
from .charmm_coulomb import CharmmCoulomb
from .pair_expression import ExpressionPair,ChargeExpressionPair,SphereExpressionPair


@dataclass(frozen=True)
class BornMayerHuggins(_RadialPair):
    """A*exp((sigma-r)/rho)-C/r^6+D/r^8, without Coulomb or tail terms."""
    amplitude: float = 1.
    rho: float = .3
    sigma: float = 1.
    dispersion: float = .1
    repulsion: float = .01
    cutoff: float = 2.5
    cutoff_mode: str = 'none'
    search: str = 'auto'
    special_bonds: object = None

    def __post_init__(self):
        self._validate()
        _number(self.rho,'Born rho',positive=True)
        for name in ('amplitude','sigma','dispersion','repulsion'):
            _number(getattr(self,name),'Born '+name)

    def radial(self,r):
        if not r and (self.dispersion or self.repulsion):
            raise ValueError('Born inverse-power cores overlap')
        exponential=self.amplitude*exp((self.sigma-r)/self.rho)
        if not r:
            return exponential,exponential/self.rho
        inverse=1/r
        sixth=inverse**6;eighth=sixth*inverse*inverse
        return (exponential-self.dispersion*sixth+self.repulsion*eighth,
            exponential/self.rho-6*self.dispersion*sixth*inverse+8*self.repulsion*eighth*inverse)


_SOFTCORE_LJ_TYPES=(SoftCoreCharmmLennardJones,SoftCoreMorse,SoftCoreLennardJones,SoftCoreClass2LennardJones,GapsysLennardJones,GapsysClass2LennardJones)
_SOFTCORE_COULOMB_TYPES=(SoftCoreEwaldReal,SoftCoreCoulomb,GapsysCoulomb)
_SOFTCORE_TYPES=(*_SOFTCORE_LJ_TYPES,*_SOFTCORE_COULOMB_TYPES)

_RADIAL_TYPES=(SoftCoreCharmmLennardJones,SoftCoreEwaldReal,SoftCoreMorse,GapsysLennardJones,GapsysClass2LennardJones,GapsysCoulomb,SoftCoreClass2LennardJones,SoftCoreCoulomb,SoftCoreLennardJones,NMPair,SplitNMPair,GromacsLennardJones,GromacsCoulomb,RelResLennardJones,SlaterCoulomb,MOMB,BornGaussian,Pedone,UhlenbeckFord,HarmonicRepulsion,DielectricCorrection,Beck,Pirani,WangFrenkel,DampedBuckingham,Morse,Buckingham,Yukawa,SoftPair,BornMayerHuggins,Mie,ZBL,GaussianPair,GaussianBarrier,ExpandedLennardJones,CubicLennardJones,CosineSquaredPair,SmoothLennardJones,CharmmCoulomb,
    ExpressionPair,ChargeExpressionPair,SphereExpressionPair)


@dataclass(frozen=True)
class RadialMixture(_VirialPotential):
    """Rows (type1,type2,pair), each pair a registered uniform radial model.

    Every type pair is explicit. Each child retains its own energy/force
    shift and cutoff; search and molecular weights belong to this table.
    """
    pairs: tuple
    search: str = 'auto'
    special_bonds: object = None
    cutoff: float = field(init=False)

    def __post_init__(self):
        if self.search not in ('auto','all','cell'):
            raise ValueError('radial mixture search must be auto, all or cell')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('radial mixture special_bonds requires a SpecialBonds topology')
        parameters={}
        for row in self.pairs:
            if len(row)!=3:
                raise ValueError('radial mixture rows require two types and a radial pair model')
            key=tuple(sorted(map(particle_type,row[:2])))
            pair=row[2]
            if isinstance(pair,dict):
                if pair.get('style') not in ('softcore_charmm_lj','softcore_ewald_real','softcore_morse','gapsys_lj','gapsys_class2','gapsys_coulomb','softcore_class2','softcore_coulomb','softcore_lj','nm','nm_split','gromacs_lj','gromacs_coulomb','relres_lj','slater_coulomb','momb','born_gaussian','pedone','uhlenbeck_ford','harmonic_repulsion','dielectric_correction','beck','pirani','wang_frenkel','damped_buckingham','morse','buckingham','yukawa','soft','born','mie','zbl','gaussian_pair','gaussian_barrier',
                        'expanded_lj','cubic_lj','cosine_squared_pair','smooth_lj','charmm_coulomb','expression_pair',
                        'charge_expression_pair','sphere_expression_pair'):
                    raise ValueError('radial mixture requires a supported radial pair or expression')
                from .native import potential_from_spec
                pair=potential_from_spec(pair)
            if type(pair) not in _RADIAL_TYPES:
                raise ValueError('radial mixture requires a supported radial pair or expression')
            if pair.special_bonds is not None or pair.search!='auto':
                raise ValueError('set molecular weights and search on the radial mixture, not its child pairs')
            if key in parameters:
                raise ValueError('duplicate radial mixture type pair')
            parameters[key]=pair
        if not parameters:
            raise ValueError('radial mixture requires explicit pair models')
        normalized=tuple((*key,pair) for key,pair in sorted(parameters.items()))
        parameters.update({(b,a):pair for (a,b),pair in tuple(parameters.items())})
        edges={key:pair._cutoff_values() for key,pair in parameters.items()
            if pair.cutoff_mode!='none' and not getattr(pair,'variable_inputs',False) and type(pair) not in _SOFTCORE_TYPES}
        object.__setattr__(self,'pairs',normalized)
        object.__setattr__(self,'_parameters',MappingProxyType(parameters))
        object.__setattr__(self,'_edges',MappingProxyType(edges))
        object.__setattr__(self,'cutoff',max(pair.cutoff for pair in parameters.values()))

    def _evaluate(self,state,tally):
        if self.special_bonds is not None:
            self.special_bonds._validate_ids(state.ids)
        present=set(state.types)
        if any((a,b) not in self._parameters for a in present for b in present):
            raise ValueError('radial mixture requires an explicit model for every evaluated type pair')
        for a,b,pair in self.pairs:
            if hasattr(pair,'validate_state'):pair.validate_state(state)
        forces,energy=[[0.,0.,0.] for _ in state.ids],0.
        softcore=any(type(pair) in _SOFTCORE_TYPES for a,b,pair in self.pairs)
        if softcore:
            max_atoms=min(pair.max_atoms for a,b,pair in self.pairs if type(pair) in _SOFTCORE_TYPES);max_pairs=min(pair.max_pairs for a,b,pair in self.pairs if type(pair) in _SOFTCORE_TYPES)
            if len(state.ids)>max_atoms:raise ValueError('soft-core table owners exceed max_atoms')
        if softcore and not getattr(state,'_sum_periodic_images',False):
            lookup={pid:i for i,pid in enumerate(state.ids)};observer=ZeroPair(self.cutoff,coefficients=tuple((a,b,pair.cutoff) for a,b,pair in self.pairs),search=self.search,max_atoms=max_atoms,max_pairs=max_pairs);neighbors=((lookup[row.first],lookup[row.second],row.displacement,0.) for row in observer.neighbors(state))
        else:neighbors=neighbor_pairs(state,self.cutoff,self.search)
        for number,(i,j,delta,squared) in enumerate(neighbors):
            if softcore and number>=max_pairs:raise ValueError('soft-core table neighbors exceed max_pairs')
            pair=self._parameters[state.types[i],state.types[j]]
            weight=_pair_weight(state,self.special_bonds,i,j,delta,coul=getattr(pair,'coulomb_weights',False))
            r=hypot(*delta) if softcore else sqrt(squared)
            if (not weight and not getattr(pair,'screened_molecular_correction',False)) or (r>=pair.cutoff if softcore else squared>=pair.cutoff*pair.cutoff):
                continue
            if type(pair) in _SOFTCORE_COULOMB_TYPES:val,radial=_range_radial(pair,r,weight,Fraction(float(state.charges[i]))*Fraction(float(state.charges[j])));weight=1.
            elif type(pair) in _SOFTCORE_LJ_TYPES:val,radial=_range_radial(pair,r,weight);weight=1.
            else:val,radial=pair._particle_radial(state,i,j,r)
            if pair.cutoff_mode!='none':
                edge,edge_force=(_range_radial(pair,pair.cutoff,_pair_weight(state,self.special_bonds,i,j,delta,coul=True),Fraction(float(state.charges[i]))*Fraction(float(state.charges[j]))) if type(pair) in _SOFTCORE_COULOMB_TYPES else _range_radial(pair,pair.cutoff,_pair_weight(state,self.special_bonds,i,j,delta)) if type(pair) in _SOFTCORE_LJ_TYPES else pair._particle_cutoff(state,i,j) if getattr(pair,'variable_inputs',False)
                    else self._edges[state.types[i],state.types[j]])
                if isinstance(radial,Fraction) or isinstance(edge_force,Fraction):
                    val=Fraction(val)-Fraction(edge)
                    if pair.cutoff_mode=='force_shift':val+=(Fraction(r)-Fraction(pair.cutoff))*Fraction(edge_force);radial=Fraction(radial)-Fraction(edge_force)
                    from .softcore_lj import _finite
                    val=_finite(val)
                else:
                    val-=edge
                if pair.cutoff_mode=='force_shift' and not (isinstance(radial,Fraction) or isinstance(edge_force,Fraction)):
                    val+=(r-pair.cutoff)*edge_force
                    radial-=edge_force
            if not r and radial:
                raise ValueError('radial mixture force is undefined at overlapping centers')
            energy+=weight*val
            if type(pair) in _SOFTCORE_TYPES:
                from .softcore_lj import _finite
                exact_addition=tuple(Fraction(radial)*Fraction(float(x))/Fraction(r) if r else Fraction(0) for x in delta);addition=tuple(_finite(v) for v in exact_addition)
            else:addition=tuple(weight*radial*x/r if r else 0. for x in delta)
            if i!=j:
                for axis,x in enumerate(addition):
                    forces[i][axis]+=x;forces[j][axis]-=x
            if tally is not None:
                if type(pair) in _SOFTCORE_TYPES and (isinstance(radial,Fraction) or any(v and abs(x)<float_info.min for v,x in zip(exact_addition,addition))):
                    for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):tally[k]+=_finite(Fraction(float(delta[a]))*exact_addition[b])
                else:_add_outer(tally,delta,addition)
        if not isfinite(energy) or not all(isfinite(x) for row in forces for x in row):
            raise ValueError('radial mixture energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))

    @property
    def uses_charges(self):return any(getattr(pair,'uses_charges',False) for a,b,pair in self.pairs)
