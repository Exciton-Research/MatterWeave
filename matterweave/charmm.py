"""Native CHARMM energy-switched LJ, Urey-Bradley and weighted 1-4 terms.

Bonded stiffnesses use the native one-half convention. Particle types select
ordinary and 1-4 LJ coefficients independently. Electrostatic conversion is
one, consistently with Ewald/PPPM and the engine's charge units.
"""

from dataclasses import dataclass,field
from math import isfinite,sqrt
from numbers import Integral

from .core import Evaluation,particle_type
from .interactions import HarmonicImpropers,_number,_typed_terms,_Typed,_bonded_evaluate
from .neighbors import _check_box,neighbor_pairs
from .potentials import FourierDihedrals,HarmonicAngles,LennardJonesMixture,_VirialPotential
from .pressure import _add_outer
from .special_bonds import SpecialBonds,_pair_weight


@dataclass(frozen=True)
class CharmmLennardJones(_VirialPotential):
    """Type-pair rows (i,j,epsilon,sigma,epsilon14,sigma14).

    LJ energy switching between inner and cutoff. This class evaluates the
    ordinary pair term; CharmmDihedrals evaluates weighted 1-4 interactions.
    It implements the older CHARMM energy switch, not charmmfsw.
    """
    coefficients: tuple
    inner: float = 8.
    cutoff: float = 10.
    mix: str = 'arithmetic'
    skin: float = .3
    special_bonds: object = None
    _build: object = field(default=None,init=False,repr=False,compare=False)

    def __post_init__(self):
        _number(self.inner,'inner',nonnegative=True)
        _number(self.cutoff,'cutoff',positive=True)
        _number(self.skin,'skin',nonnegative=True)
        _number(self.cutoff+self.skin,'cutoff plus skin',positive=True)
        if self.inner >= self.cutoff:
            raise ValueError('CHARMM switching inner cutoff must be smaller than outer cutoff')
        rows = tuple(tuple(row) for row in self.coefficients)
        if not rows or any(len(row) != 6 for row in rows):
            raise ValueError('CHARMM LJ rows require two types, epsilon, sigma, epsilon14 and sigma14')
        ordinary,fourteen = [],[]
        normalized = []
        for i,j,epsilon,sigma,epsilon14,sigma14 in rows:
            i,j = particle_type(i),particle_type(j)
            for value,name in ((epsilon,'epsilon'),(epsilon14,'epsilon14')):
                _number(value,name,nonnegative=True)
            for value,name in ((sigma,'sigma'),(sigma14,'sigma14')):
                _number(value,name,positive=True)
            ordinary.append((i,j,epsilon,sigma,self.cutoff))
            fourteen.append((i,j,epsilon14,sigma14,self.cutoff))
            normalized.append((i,j,epsilon,sigma,epsilon14,sigma14))
        object.__setattr__(self,'coefficients',tuple(normalized))
        object.__setattr__(self,'_ordinary',LennardJonesMixture(ordinary,mix=self.mix))
        object.__setattr__(self,'_fourteen',LennardJonesMixture(fourteen,mix=self.mix))
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('expected a SpecialBonds topology')

    def _radial(self,squared,epsilon,sigma_squared):
        q = (sigma_squared/squared)**3
        energy = 4*epsilon*q*(q-1)
        scale = 24*epsilon*q*(2*q-1)/squared
        if squared > self.inner**2:
            outer,inner = self.cutoff**2,self.inner**2
            denominator = (outer-inner)**3
            switch = (outer-squared)**2*(outer+2*squared-3*inner)/denominator
            derivative_over_r = 12*(outer-squared)*(inner-squared)/denominator
            scale = scale*switch-energy*derivative_over_r
            energy *= switch
        return energy,scale

    def _evaluate(self,state,tally):
        self._ordinary._check_types(state.types)
        if self.special_bonds is not None:
            self.special_bonds._validate_ids(state.ids)
        try:
            import numpy
        except ImportError:
            numpy = None
        if (numpy is not None and state.cell is not None and not any(state.cell.tilts) and all(state.cell.periodic)
                and not getattr(state,'_sum_periodic_images',False)):
            return self._array(state,tally,numpy)
        return self._scalar(state,tally)

    def _scalar(self,state,tally):
        forces,energy = [[0.,0.,0.] for _ in state.ids],0.
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            epsilon,sigma_squared,_,_ = self._ordinary._parameters[state.types[i],state.types[j]]
            weight = _pair_weight(state,self.special_bonds,i,j,delta)
            if epsilon == 0 or weight == 0:
                continue
            if squared == 0:
                raise ValueError('CHARMM LJ particles overlap')
            value,scale = self._radial(squared,epsilon,sigma_squared)
            energy += weight*value
            addition = tuple(weight*scale*d for d in delta)
            if i != j:
                for axis in range(3):
                    forces[i][axis] += addition[axis]
                    forces[j][axis] -= addition[axis]
            if tally is not None:
                _add_outer(tally,delta,addition)
        return Evaluation(energy,tuple(map(tuple,forces)))

    def _array(self,state,tally,np):
        from .array_md import _Bins,_MixtureKernel,_outer_sum,_weighted_neighbors
        _check_box(state,self.cutoff)
        positions,box = np.array(state.positions,dtype=float),np.array(state.cell.lengths,dtype=float)
        kernel = _MixtureKernel(self._ordinary,np.array(state.types))
        cached = self._build
        rebuild = (cached is None or cached[:3] != (state.cell,state.ids,state.types) or self.skin == 0)
        if not rebuild:
            moved = positions-cached[3]
            rebuild = np.any(np.einsum('ni,ni->n',moved,moved) > (.5*self.skin)**2)
        if rebuild:
            radius = self.cutoff+self.skin
            bins = _Bins(positions,box,radius)
            factors = {}
            if self.special_bonds is not None:
                index = {pid:i for i,pid in enumerate(state.ids)}
                factors = {(index[a],index[b]):w for (a,b),w in self.special_bonds._weights.items()}
            blocks = []
            for start in range(0,len(positions),1024):
                owners = np.arange(start,min(start+1024,len(positions)))
                pairs = bins.neighbors(positions,owners,radius,half=True)
                if factors:
                    pairs = _weighted_neighbors(owners,pairs,factors)
                blocks.append((owners,pairs))
            cached = (state.cell,state.ids,state.types,positions,tuple(blocks))
            object.__setattr__(self,'_build',cached)
        forces,energy = np.zeros_like(positions,dtype=float),0.
        for owners,pairs in cached[4]:
            first,second = owners[pairs[0]],pairs[1]
            delta = positions[first]-positions[second]
            delta -= box*np.rint(delta/box)
            squared = np.einsum('ni,ni->n',delta,delta)
            epsilon,sigma_squared,_,_ = kernel.parameters(first,second)
            keep = (squared < self.cutoff**2) & (epsilon != 0)
            weights = pairs[2][keep] if len(pairs) == 3 else None
            first,second = first[keep],second[keep]
            delta,squared,epsilon,sigma_squared = delta[keep],squared[keep],epsilon[keep],sigma_squared[keep]
            if np.any(squared == 0):
                raise ValueError('CHARMM LJ particles overlap')
            q = (sigma_squared/squared)**3
            value = 4*epsilon*q*(q-1)
            scale = 24*epsilon*q*(2*q-1)/squared
            switched = squared > self.inner**2
            r2,outer,inner = squared[switched],self.cutoff**2,self.inner**2
            denominator = (outer-inner)**3
            switch = (outer-r2)**2*(outer+2*r2-3*inner)/denominator
            derivative = 12*(outer-r2)*(inner-r2)/denominator
            scale[switched] = scale[switched]*switch-value[switched]*derivative
            value[switched] *= switch
            if weights is not None:
                value *= weights
                scale *= weights
            addition = delta*scale[:,None]
            energy += float(value.sum())
            np.add.at(forces,first,addition)
            np.add.at(forces,second,-addition)
            if tally is not None:
                contribution = _outer_sum(delta,addition)
                for i,v in enumerate(contribution):
                    tally[i] += float(v)
        if not isfinite(energy) or not np.isfinite(forces).all():
            raise ValueError('CHARMM LJ energy or force exceeds the finite range')
        return Evaluation(energy,tuple(map(tuple,forces)))


class _UreyAngle(_VirialPotential):
    def __init__(self,angles,stiffness,theta0,urey_stiffness,length):
        self.angles = HarmonicAngles(angles,1.,theta0).angles
        _number(stiffness,'angle stiffness',nonnegative=True)
        _number(urey_stiffness,'Urey-Bradley stiffness',nonnegative=True)
        _number(length,'Urey-Bradley distance',positive=urey_stiffness > 0,nonnegative=True)
        self.angular = HarmonicAngles(angles,stiffness,theta0) if stiffness else None
        self.stiffness,self.length = urey_stiffness,length

    def _evaluate(self,state,tally):
        result = _bonded_evaluate(state,() if self.angular is None else (self.angular,),virial=tally is not None)
        forces,energy = [list(row) for row in result.forces],result.energy
        if tally is not None:
            for i,v in enumerate(result.virial):
                tally[i] += v
        if self.stiffness:
            index = {pid:i for i,pid in enumerate(state.ids)}
            for a,center,b in self.angles:
                i,middle,j = index[a],index[center],index[b]
                left,right = state.displacement(i,middle),state.displacement(j,middle)
                delta = tuple(a-b for a,b in zip(left,right))
                radius = sqrt(sum(d*d for d in delta))
                if radius == 0:
                    raise ValueError('Urey-Bradley endpoints overlap')
                deviation = radius-self.length
                energy += .5*self.stiffness*deviation**2
                addition = tuple(-self.stiffness*deviation*d/radius for d in delta)
                for axis in range(3):
                    forces[i][axis] += addition[axis]
                    forces[j][axis] -= addition[axis]
                if tally is not None:
                    _add_outer(tally,delta,addition)
        return Evaluation(energy,tuple(map(tuple,forces)))


@dataclass(frozen=True)
class UreyBradleyAngles(_Typed):
    """Typed rows (i,j,k,type); coefficients (type,K,theta0,Kub,rub).

    Both stiffnesses include a one-half factor in the energy; angles radians.
    """
    angles: tuple
    coefficients: tuple

    def __post_init__(self):
        topology,coefficients,terms = _typed_terms(self.angles,self.coefficients,3,_UreyAngle)
        object.__setattr__(self,'angles',topology)
        object.__setattr__(self,'coefficients',coefficients)
        object.__setattr__(self,'_terms',terms)


@dataclass(frozen=True)
class TypedImpropers(_Typed):
    """Typed harmonic plane angles, with native K/2 and chi0 in radians."""
    impropers: tuple
    coefficients: tuple

    def __post_init__(self):
        topology,coefficients,terms = _typed_terms(self.impropers,self.coefficients,4,HarmonicImpropers)
        object.__setattr__(self,'impropers',topology)
        object.__setattr__(self,'coefficients',coefficients)
        object.__setattr__(self,'_terms',terms)


@dataclass(frozen=True)
class CharmmDihedrals(_VirialPotential):
    """Typed torsions plus explicit weighted bare 1-4 LJ/Coulomb interactions.

    Coefficient rows (type,amplitude,multiplicity,phase_radians,weight).
    Different types may contribute multiple terms to the same quartet.
    pair_coefficients uses CharmmLennardJones rows; empty means no LJ14.
    """
    uses_charges = True
    dihedrals: tuple
    coefficients: tuple
    pair_coefficients: tuple = ()
    mix: str = 'arithmetic'
    dielectric: float = 1.

    def __post_init__(self):
        _number(self.dielectric,'dielectric',positive=True)
        params,normalized = {},[]
        for row in self.coefficients:
            if len(row) != 5:
                raise ValueError('CHARMM torsion coefficients require type,K,n,phase,weight')
            label,k,n,phase,weight = row
            label = particle_type(label)
            if label in params or isinstance(n,bool) or not isinstance(n,Integral) or n < 0:
                raise ValueError('CHARMM torsion requires distinct types and nonnegative integer multiplicity')
            for value,name in ((k,'amplitude'),(phase,'phase'),(weight,'weight')):
                _number(value,name)
            if not 0 <= weight <= 1:
                raise ValueError('CHARMM 1-4 weight must be between zero and one')
            params[label] = (k,int(n),phase,weight)
            normalized.append((label,k,int(n),phase,weight))
        rows,groups,seen = [],{},set()
        for row in self.dihedrals:
            if len(row) != 5:
                raise ValueError('CHARMM topology requires four particle IDs and a type')
            *ids,label = row
            label = particle_type(label)
            if label not in params or any(isinstance(i,bool) or not isinstance(i,Integral) for i in ids):
                raise ValueError('invalid CHARMM torsion IDs or missing type coefficients')
            ids = FourierDihedrals([ids],[(0.,1,0.)]).dihedrals[0]
            if (ids,label) in seen:
                raise ValueError('duplicate CHARMM torsion for the same type')
            seen.add((ids,label))
            rows.append((*ids,label))
            groups.setdefault(label,[]).append(ids)
        terms = tuple(FourierDihedrals(groups.get(label,()),[(k,n,phase)])
                      for label,k,n,phase,_ in normalized)
        pair = CharmmLennardJones(self.pair_coefficients,mix=self.mix) if self.pair_coefficients else None
        object.__setattr__(self,'dihedrals',tuple(rows))
        object.__setattr__(self,'coefficients',tuple(normalized))
        object.__setattr__(self,'pair_coefficients',pair.coefficients if pair else ())
        object.__setattr__(self,'_terms',terms)
        object.__setattr__(self,'_params',params)
        object.__setattr__(self,'_pair',pair)

    def _charge14(self,charge,radius,squared):
        value=charge/(self.dielectric*radius)
        return value,value/squared

    def _evaluate(self,state,tally):
        result = _bonded_evaluate(state,self._terms,virial=tally is not None)
        forces,energy = [list(row) for row in result.forces],result.energy
        if tally is not None:
            for i,v in enumerate(result.virial):
                tally[i] += v
        index = {pid:i for i,pid in enumerate(state.ids)}
        if self._pair is not None:
            self._pair._fourteen._check_types(state.types)
        for a,middle1,middle2,b,label in self.dihedrals:
            weight = self._params[label][3]
            if weight == 0:
                continue
            i,j = index[a],index[b]
            charge = state.charges[i]*state.charges[j]
            epsilon,sigma_squared = 0.,0.
            if self._pair is not None:
                epsilon,sigma_squared,_,_ = self._pair._fourteen._parameters[state.types[i],state.types[j]]
            if charge == 0 and epsilon == 0:
                continue
            m,n = index[middle1],index[middle2]
            left,axis,right = state.displacement(i,m),state.displacement(n,m),state.displacement(j,n)
            delta = tuple(a-b-c for a,b,c in zip(left,axis,right))
            squared = sum(d*d for d in delta)
            if squared == 0:
                raise ValueError('CHARMM 1-4 endpoints overlap')
            radius = sqrt(squared)
            value,scale = self._charge14(charge,radius,squared)
            if epsilon:
                q = (sigma_squared/squared)**3
                value += 4*epsilon*q*(q-1)
                scale += 24*epsilon*q*(2*q-1)/squared
            energy += weight*value
            addition = tuple(weight*scale*d for d in delta)
            for axis in range(3):
                forces[i][axis] += addition[axis]
                forces[j][axis] -= addition[axis]
            if tally is not None:
                _add_outer(tally,delta,addition)
        return Evaluation(energy,tuple(map(tuple,forces)))
