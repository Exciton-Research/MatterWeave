"""Uniform charge fields and implicit TIP4P/OPC charge-site projection."""

from dataclasses import dataclass,replace
from math import cos,isfinite,pi
from numbers import Integral

from .core import Evaluation
from .electrostatics import Coulomb,Ewald
from .mesh import PPPM
from .charmm_force_switch import CoulombShiftedForce
from .charmm_coulomb import CharmmCoulomb
from .softcore_coulomb import SoftCoreCoulomb
from .softcore_ewald_real import SoftCoreEwaldReal
from .gapsys_coulomb import GapsysCoulomb
from .reciprocal_only import ReciprocalEwald,ReciprocalPPPM
from .radial_mixture import RadialMixture
from .interactions import _number
from .periodic_images import PeriodicImages
from .potentials import _VirialPotential
from .pressure import _add_outer
from .region_geometry import _vector


@dataclass(frozen=True)
class ElectricField(_VirialPotential):
    """Uniform lab-frame electric field: force qE and energy -q E dot r.

    virial_mode position includes all nine moments about the fixed origin.
    The default excludes the external-force virial, as for fix efield.
    """
    field: tuple = (0.,0.,0.)
    particles: tuple = None
    virial_mode: str = 'none'
    uses_charges = True

    def __post_init__(self):
        object.__setattr__(self,'field',_vector(self.field,'electric field'))
        if self.virial_mode not in ('none','position'):
            raise ValueError('electric-field virial mode must be none or position')
        if self.particles is not None:
            ids=tuple(self.particles)
            if not ids or any(isinstance(i,bool) or not isinstance(i,Integral) for i in ids) or len(set(ids))!=len(ids):
                raise ValueError('electric-field particles must be distinct integer IDs')
            object.__setattr__(self,'particles',tuple(map(int,ids)))

    def _evaluate(self,state,tally):
        selected=set(state.ids if self.particles is None else self.particles)
        if not selected.issubset(state.ids):raise ValueError('electric field selects an unknown particle ID')
        energy=0.;forces=[]
        lower=[0.]*3 if tally is not None and self.virial_mode=='position' else None
        for pid,q,x in zip(state.ids,state.charges,state.positions):
            force=tuple(q*v for v in self.field) if pid in selected else (0.,)*3
            forces.append(force);energy-=sum(a*b for a,b in zip(x,force))
            if lower is not None:
                _add_outer(tally,x,force)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):lower[k]+=x[a]*force[b]
        return Evaluation(energy,tuple(forces),virial_lower=tuple(lower) if lower is not None else None)


@dataclass(frozen=True)
class TIP4PCharges(_VirialPotential):
    """Move each oxygen charge to an implicit M site and pull its force back.

    waters contains (oxygen,hydrogen1,hydrogen2) persistent particle IDs.
    alpha=distance/(bond_length*cos(angle/2)) follows the source's linear
    geometry; actual flexible bond lengths do not renormalize alpha.
    Other particles retain their original charge positions and forces.
    """
    waters: tuple
    electrostatics: object
    distance: float = .15
    bond_length: float = .9572
    angle: float = 104.52*pi/180.
    uses_charges = True

    def __post_init__(self):
        _number(self.distance,'TIP4P charge distance',nonnegative=True)
        _number(self.bond_length,'TIP4P equilibrium bond length',positive=True)
        _number(self.angle,'TIP4P equilibrium angle',positive=True)
        if self.angle>=pi:raise ValueError('TIP4P equilibrium angle must be smaller than pi')
        if self.bond_length*cos(self.angle/2.)==0.:
            raise ValueError('TIP4P equilibrium geometry is too small to resolve')
        if not isfinite(self.alpha):raise ValueError('TIP4P charge-site factor must remain finite')
        allowed=(Coulomb,Ewald,PPPM,CoulombShiftedForce,CharmmCoulomb,SoftCoreCoulomb,SoftCoreEwaldReal,GapsysCoulomb,ReciprocalEwald,ReciprocalPPPM)
        def charge_only(kernel):
            return type(kernel) in allowed or (type(kernel) is RadialMixture and all(type(row[2]) in allowed for row in kernel.pairs))
        kernel=self.electrostatics
        if not (charge_only(kernel) or type(kernel) is ElectricField or
                (type(kernel) is PeriodicImages and charge_only(kernel.pair))):
            raise ValueError('TIP4P requires an approved charge-only kernel, complete charge-only table, image or electric-field model')
        waters=[];seen=set()
        for group in self.waters:
            group=tuple(group)
            if (len(group)!=3 or any(isinstance(v,bool) or not isinstance(v,Integral) for v in group)
                    or len(set(group))!=3 or seen.intersection(group)):
                raise ValueError('TIP4P waters require three distinct integer IDs with no shared atoms')
            oxygen,first,second=map(int,group)
            waters.append((oxygen,*sorted((first,second))));seen.update(group)
        if not waters:raise ValueError('TIP4P requires at least one water molecule')
        object.__setattr__(self,'waters',tuple(waters))

    @property
    def alpha(self):return self.distance/(self.bond_length*cos(self.angle/2.))

    def _rows(self,state):
        index={pid:i for i,pid in enumerate(state.ids)}
        try:return tuple(tuple(index[pid] for pid in water) for water in self.waters)
        except KeyError as exc:raise ValueError('unknown TIP4P particle ID') from exc

    def site_positions(self,state):
        """Charge positions in particle storage order; oxygen rows contain M."""
        positions=list(state.positions);half=self.alpha*.5
        for oxygen,first,second in self._rows(state):
            a,b=state.displacement(first,oxygen),state.displacement(second,oxygen)
            positions[oxygen]=tuple(x+half*(v+w) for x,v,w in zip(state.positions[oxygen],a,b))
        return tuple(positions)

    def _evaluate(self,state,tally):
        sites=replace(state,positions=self.site_positions(state))
        kernel=self.electrostatics
        result=kernel.evaluate(sites) if tally is None else kernel.evaluate_with_virial(sites)
        forces=[list(row) for row in result.forces];alpha=self.alpha
        for oxygen,first,second in self._rows(state):
            for axis,value in enumerate(result.forces[oxygen]):
                forces[oxygen][axis]-=alpha*value
                forces[first][axis]+=alpha*.5*value;forces[second][axis]+=alpha*.5*value
        if tally is not None:
            for k,value in enumerate(result.virial):tally[k]+=value
        # The source geometry is linear under simultaneous cell and coordinate
        # strain, so the charge-site virial already is the atomic cell work.
        return Evaluation(result.energy,tuple(map(tuple,forces)),virial_lower=result.virial_lower)
