"""Molecular orientation restraints with conservative force couples and torques."""

from dataclasses import dataclass
from math import cos,hypot
from numbers import Integral

from .core import particle_type
from .dipoles import _moments,_space_dipoles,_cross,_result
from .interactions import _number,_Typed
from .potentials import _VirialPotential
from .pressure import _add_outer


class _DipoleAngleLaw(_VirialPotential):
    def __init__(self,angles,k,target,dipoles):
        self.angles,self.k,self.target,self.dipoles=angles,k,target,dipoles

    def _evaluate(self,state,tally):
        forces,torques=([[0.,0.,0.] for _ in state.ids] for _ in range(2));energy=0.
        lower=[0.,0.,0.] if tally is not None else None
        if not self.k or not self.angles:return _result(energy,forces,torques,lower)
        moments=_space_dipoles(state,self.dipoles);indices={pid:i for i,pid in enumerate(state.ids)}
        for dipole,reference,dummy in self.angles:
            if any(pid not in indices for pid in (dipole,reference,dummy)):raise ValueError('unknown dipole angle particle ID')
            i,j=indices[dipole],indices[reference];w=state.displacement(j,i);r=hypot(*w);magnitude=hypot(*moments[i])
            if not r:raise ValueError('dipole angle reference centers overlap')
            if not magnitude:raise ValueError('dipole angle requires a nonzero restrained dipole')
            u,v=tuple(x/r for x in w),tuple(x/magnitude for x in moments[i])
            c=max(-1.,min(1.,sum(a*b for a,b in zip(u,v))));delta=c-cos(self.target)
            energy+=self.k*delta*delta;derivative=2*self.k*delta
            force=tuple(-derivative*((b-c*a)/r) for a,b in zip(u,v))
            torque=tuple(derivative*x for x in _cross(u,v))
            for axis in range(3):
                forces[j][axis]+=force[axis];forces[i][axis]-=force[axis];torques[i][axis]+=torque[axis]
            if tally is not None:
                _add_outer(tally,w,force)
                for k,(a,b) in enumerate(((1,0),(2,0),(2,1))):lower[k]+=w[a]*force[b]
        return _result(energy,forces,torques,lower)


@dataclass(frozen=True)
class DipoleAngles(_Typed):
    """Source angle rows (dipole,reference,dummy,type), coefficients (type,K,gamma0).

    Gamma0 uses radians. Dipoles are (particle_type,mux,muy,muz) in body axes.
    The dummy is validated but contributes no energy, force or torque.
    """
    angles: tuple
    coefficients: tuple
    dipoles: tuple

    def __post_init__(self):
        dipoles=_moments(self.dipoles);parameters={};rows=[]
        for row in self.coefficients:
            if len(row)!=3:raise ValueError('dipole angle coefficients require type, stiffness and reference radians')
            label=particle_type(row[0])
            if label in parameters:raise ValueError('duplicate dipole angle type coefficients')
            for value in row[1:]:_number(value,'dipole angle coefficient')
            parameters[label]=tuple(map(float,row[1:]));rows.append((label,*parameters[label]))
        topology=[];groups={};seen=set()
        for row in self.angles:
            if len(row)!=4:raise ValueError('dipole angle rows require dipole, reference, dummy and type')
            label=particle_type(row[-1]);ids=row[:3]
            if any(isinstance(pid,bool) or not isinstance(pid,Integral) for pid in ids) or len(set(ids))!=3:
                raise ValueError('dipole angle rows require three distinct integer particle IDs')
            ids=tuple(map(int,ids))
            if ids in seen:raise ValueError('duplicate ordered dipole angle')
            if label not in parameters:raise ValueError('missing dipole angle type coefficients')
            seen.add(ids);groups.setdefault(label,[]).append(ids);topology.append((*ids,label))
        terms=tuple(_DipoleAngleLaw(tuple(groups.get(label,())),*values,dipoles) for label,values in parameters.items())
        object.__setattr__(self,'angles',tuple(topology));object.__setattr__(self,'coefficients',tuple(rows))
        object.__setattr__(self,'dipoles',dipoles);object.__setattr__(self,'_terms',terms)

    def space_dipoles(self,state):return _space_dipoles(state,self.dipoles)
