"""Thole screening correction for explicitly charged core-Drude particles."""

from dataclasses import dataclass
from math import exp,fsum,isfinite,sqrt

from .core import Evaluation,particle_type
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .special_bonds import DrudeSpecialBonds,SpecialBonds,_drude_pairs,_pair_weight


@dataclass(frozen=True)
class TholeCorrection(_VirialPotential):
    """Add the source Drude charge correction to a separate Coulomb model.

    pairs rows are (core ID,Drude ID). Coefficients are explicit
    (type,type,polarizability[,damping[,cutoff[,scale]]]) rows.
    Only the induced core fraction -q_D is screened, not its full charge.
    """

    cutoff: float
    pairs: tuple
    coefficients: tuple
    damping: float = 2.6
    dielectric: float = 1.
    special_bonds: object = None
    uses_charges = True

    def __post_init__(self):
        for name in ('cutoff','damping','dielectric'):
            _number(getattr(self,name),name,positive=True)
            object.__setattr__(self,name,float(getattr(self,name)))
        pairs = _drude_pairs(self.pairs)
        parameters,rows = {},[]
        for row in self.coefficients:
            if len(row) not in (3,4,5,6):
                raise ValueError('Thole coefficients require type,type,alpha and optional damping,cutoff,scale')
            a,b = sorted(map(particle_type,row[:2]))
            if (a,b) in parameters:
                raise ValueError('Thole coefficients repeat a type pair')
            alpha = row[2]
            damping = row[3] if len(row) > 3 else self.damping
            cutoff = row[4] if len(row) > 4 else self.cutoff
            scale = row[5] if len(row) > 5 else 1.
            for name,value in (('polarizability',alpha),('Thole damping',damping),('Thole cutoff',cutoff)):
                _number(value,name,positive=True)
            _number(scale,'Thole scale')
            screening = damping/alpha**(1./3.)
            if not isfinite(screening) or not 0. < cutoff*cutoff < float('inf'):
                raise ValueError('Thole screening or cutoff exceeds the finite range')
            parameters[a,b] = parameters[b,a] = float(cutoff),float(scale),float(screening)
            rows.append((a,b,*map(float,(alpha,damping,cutoff,scale))))
        if not rows:
            raise ValueError('Thole screening requires explicit pair coefficients')
        special = self.special_bonds
        if special is None:
            special = DrudeSpecialBonds((),(0.,0.,0.),(0.,0.,0.),pairs)
        elif isinstance(special,DrudeSpecialBonds):
            if special.pairs != pairs:
                raise ValueError('Thole screening and exclusions require the same Drude pairs')
        elif type(special) is SpecialBonds:
            special = DrudeSpecialBonds(special.bonds,special.lj,special.coul,pairs)
        else:
            raise ValueError('Thole exclusions require a molecular SpecialBonds topology')
        object.__setattr__(self,'pairs',pairs)
        object.__setattr__(self,'coefficients',tuple(sorted(rows)))
        object.__setattr__(self,'_parameters',parameters)
        object.__setattr__(self,'special_bonds',special)
        object.__setattr__(self,'cutoff',max(row[4] for row in rows))

    def _evaluate(self,state,tally):
        self.special_bonds._validate_ids(state.ids)
        if getattr(state,'_sum_periodic_images',False):
            raise ValueError('Thole screening requires a nearest-image molecular topology')
        index = {pid:i for i,pid in enumerate(state.ids)}
        partner,induced,roles = {},{},{}
        cores = {c for c,_ in self.pairs}
        for c,d in self.pairs:
            core,drude = index[c],index[d]
            partner[core],partner[drude] = drude,core
            induced[core],induced[drude] = -state.charges[drude],state.charges[drude]
        for i,label in enumerate(state.types):
            role = 1 if state.ids[i] in cores else 2 if i in partner else 0
            if roles.setdefault(label,role) != role:
                raise ValueError('each particle type must have one core,Drude or nonpolar role')
        forces,terms = [[0.,0.,0.] for _ in state.ids],[]
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            if i not in partner or j not in partner or partner[i] == j:
                continue
            try:
                cutoff,scale,screening = self._parameters[state.types[i],state.types[j]]
            except KeyError as exc:
                raise ValueError('Thole screening is missing a polarizable type pair') from exc
            if squared >= cutoff*cutoff:
                continue
            charge = induced[i]*induced[j]*scale/self.dielectric
            if charge == 0.:
                continue
            if squared == 0.:
                raise ValueError('screened Drude centers overlap')
            r = sqrt(squared)
            u = screening*r
            # Once exp(-u) underflows the polynomial products also vanish.
            # This branch avoids multiplying zero by an overflowing u^2.
            e = exp(-u) if u < 745. else 0.
            screened_e = (1.+.5*u)*e if e else 0.
            screened_f = (1.+u+.5*u*u)*e if e else 0.
            weight = _pair_weight(state,self.special_bonds,i,j,delta,coul=True)
            terms.append(charge*(1.-weight-screened_e)/r)
            coefficient = charge*(1.-weight-screened_f)/(r*squared)
            force = tuple(coefficient*float(v) for v in delta)
            for a in range(3):
                forces[i][a] += force[a]
                forces[j][a] -= force[a]
            if tally is not None:
                _add_outer(tally,delta,force)
        energy = fsum(terms)
        if not isfinite(energy) or not all(isfinite(v) for row in forces for v in row):
            raise ValueError('Thole energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))
