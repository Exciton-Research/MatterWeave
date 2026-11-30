"""Periodic Ewald sums for permanent charges and body-fixed electric dipoles."""

from dataclasses import dataclass
from itertools import product
from math import cos,erfc,exp,fsum,pi,sin,sqrt
from typing import Optional

from .dipoles import _cross,_dot,_moments,_result,_space_dipoles
from .electrostatics import _ewald_cell,_ewald_geometry,_ewald_state,_validate_slab_factor
from .interactions import _number
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer,_COMPONENTS
from .special_bonds import SpecialBonds


_LOWER = ((1,0),(2,0),(2,1))


def _polar_slab(state,moments,dielectric,include_charge_charge,forces,torques,tally,lower):
    # Fixed-normal slabs. Laboratory moments do not dilate with the
    # cell, unlike the charge-position first moment.
    center = float(state._original.cell.lengths[2])/2
    charge_moment = fsum(q*(float(x[2])-center) for q,x in zip(state.charges,state.positions))
    polarization = tuple(fsum(mu[a] for mu in moments) for a in range(3))
    total = charge_moment+polarization[2]
    c = 2*pi/(state.cell.volume*dielectric)
    qsum = fsum(state.charges)
    if qsum != 0.:
        # The second charge-density moment includes 2*sum(z_i*mu_iz).
        # Omitting it leaves a charged dipolar slab origin-dependent and
        # omits both a center force and a position-dependent torque field.
        z = tuple(float(x[2])-center for x in state.positions)
        second = fsum(q*x*x for q,x in zip(state.charges,z))
        mixed_moment = tuple(fsum(x*mu[a] for x,mu in zip(z,moments)) for a in range(3))
        charge_term = charge_moment**2-qsum*second-qsum*qsum*state.cell.lengths[2]**2/12
        mixed_term = polarization[2]*(polarization[2]+2*charge_moment)-2*qsum*mixed_moment[2]
        energy = c*(mixed_term+charge_term if include_charge_charge else mixed_term)
        for i,(q,mu,x) in enumerate(zip(state.charges,moments,z)):
            drive = q*polarization[2]-qsum*mu[2]
            if include_charge_charge:
                drive += q*(charge_moment-qsum*x)
            forces[i][2] -= 2*c*drive
            field = -2*c*(total-qsum*x)
            torques[i][0] += field*mu[1]
            torques[i][1] -= field*mu[0]
        if tally is not None:
            strain = 2*(charge_moment*polarization[2]-qsum*mixed_moment[2])
            if include_charge_charge:
                strain += 2*charge_term
            tally[0] += energy
            tally[1] += energy
            tally[2] += energy-c*strain
            tally[4] += 2*c*(total*polarization[0]-qsum*mixed_moment[0])
            tally[5] += 2*c*(total*polarization[1]-qsum*mixed_moment[1])
        return energy
    energy = c*(total*total if include_charge_charge else
                polarization[2]*(polarization[2]+2*charge_moment))
    force_moment = total if include_charge_charge else polarization[2]
    for i,(q,mu) in enumerate(zip(state.charges,moments)):
        forces[i][2] -= 2*c*q*force_moment
        torques[i][0] -= 2*c*total*mu[1]
        torques[i][1] += 2*c*total*mu[0]
    if tally is not None:
        tally[0] += energy
        tally[1] += energy
        tally[2] += energy-2*c*charge_moment*force_moment
        # The continuation of the tensor under a co-deforming slab normal
        # supplies the antisymmetric work that balances the body torques.
        tally[4] += 2*c*total*polarization[0]
        tally[5] += 2*c*total*polarization[1]
    return energy


def _pair(delta,qi,qj,mu_i,mu_j,kernels,include_charge_charge):
    b0,b1,b2,b3 = kernels
    first,second = _dot(mu_i,delta),_dot(mu_j,delta)
    mixed = qi*second-qj*first
    angular = _dot(mu_i,mu_j)+mixed
    charge = qi*qj if include_charge_charge else 0.
    radial = charge*b1+angular*b2-first*second*b3
    energy = charge*b0+angular*b1-first*second*b2
    force = tuple(radial*d-b1*(qi*b-qj*a)+b2*(second*a+first*b)
                  for d,a,b in zip(delta,mu_i,mu_j))
    field_i = tuple((qj*b1+b2*second)*d-b1*b for d,b in zip(delta,mu_j))
    field_j = tuple((-qi*b1+b2*first)*d-b1*a for d,a in zip(delta,mu_i))
    return energy,force,_cross(mu_i,field_i),_cross(mu_j,field_j)


def _active(qi,qj,mu_i,mu_j,include_charge_charge):
    return ((include_charge_charge and qi and qj) or (any(mu_i) and any(mu_j))
            or (qi and any(mu_j)) or (qj and any(mu_i)))


@dataclass(frozen=True)
class DipoleEwald(_VirialPotential):
    """Tin-foil Ewald energy including charge-dipole cross correlations.

    dipoles rows contain type,mux,muy,muz in body coordinates. Cutoff and
    alpha select the real sum; kmax bounds each reciprocal integer index.
    Conversion constant is one and dielectric divides the entire energy.
    """

    cutoff: float
    dipoles: tuple
    alpha: float = .8
    kmax: int = 7
    dielectric: float = 1.
    neutralizing_background: bool = False
    include_charge_charge: bool = True
    special_bonds: SpecialBonds = None
    slab_factor: Optional[float] = None
    uses_charges = True

    def __post_init__(self):
        for name in ('cutoff','alpha','dielectric'):
            _number(getattr(self,name),name,positive=True)
            object.__setattr__(self,name,float(getattr(self,name)))
        if not 0. < self.cutoff*self.cutoff < float('inf'):
            raise ValueError('dipole cutoff squared exceeds the finite range')
        if not 0. < self.alpha*self.alpha*self.alpha*self.alpha*self.alpha < float('inf'):
            raise ValueError('dipole Ewald splitting parameter exceeds the finite range')
        if type(self.kmax) is not int or self.kmax < 1:
            raise ValueError('dipole Ewald kmax must be a positive integer')
        for name in ('include_charge_charge','neutralizing_background'):
            if type(getattr(self,name)) is not bool:
                raise ValueError(name+' must be a boolean')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('dipole special_bonds requires a SpecialBonds topology')
        object.__setattr__(self,'dipoles',_moments(self.dipoles))
        _validate_slab_factor(self.slab_factor)

    def space_dipoles(self,state):
        return _space_dipoles(state,self.dipoles)

    def _reciprocal(self,state,moments,forces,torques,tally,lower):
        terms = []
        a,cell = self.alpha,_ewald_cell(state)
        scale = 1./self.dielectric
        fractional = [tuple(f % 1. for f in cell.fractional(x)) for x in state.positions]
        prefactor = 4.*pi*scale/cell.volume
        for indices in product(range(-self.kmax,self.kmax+1),repeat=3):
            if indices == (0,0,0) or next(n for n in indices if n) < 0:
                continue
            k = cell.reciprocal(indices)
            squared = _dot(k,k)
            phase = [2.*pi*_dot(indices,x) for x in fractional]
            cs,ss = [cos(t) for t in phase],[sin(t) for t in phase]
            projection = [_dot(k,mu) for mu in moments]
            zr = [q*c-d*s for q,c,d,s in zip(state.charges,cs,projection,ss)]
            zi = [q*s+d*c for q,s,d,c in zip(state.charges,ss,projection,cs)]
            real,imag = fsum(zr),fsum(zi)
            qr,qi = fsum(q*c for q,c in zip(state.charges,cs)),fsum(q*s for q,s in zip(state.charges,ss))
            coefficient = prefactor*exp(-squared/(4.*a*a))/squared
            contribution = coefficient*(real*real+imag*imag)
            if not self.include_charge_charge:
                mr = fsum(d*c for d,c in zip(projection,cs))
                mi = fsum(d*s for d,s in zip(projection,ss))
                contribution = coefficient*(mr*mr+mi*mi+2.*(qi*mr-qr*mi))
            terms.append(contribution)
            for i,(q,c,s) in enumerate(zip(state.charges,cs,ss)):
                radial = 2.*coefficient*(real*zi[i]-imag*zr[i])
                if not self.include_charge_charge:
                    radial = 2.*coefficient*(projection[i]*((qr-mi)*c+(qi+mr)*s)-q*(mi*s+mr*c))
                field = tuple(2.*coefficient*(real*s-imag*c)*v for v in k)
                torque = _cross(moments[i],field)
                for axis in range(3):
                    forces[i][axis] += radial*k[axis]
                    torques[i][axis] += torque[axis]
            if tally is not None:
                # Phase is invariant under affine cell/position strain. The
                # physical dipoles stay fixed, so k.mu has an additional
                # strain derivative, and the complete tensor is nonsymmetric.
                moment_derivative = [2.*coefficient*(real*fsum(mu[u]*s for mu,s in zip(moments,ss))-
                    imag*fsum(mu[u]*c for mu,c in zip(moments,cs))) for u in range(3)]
                for tensor,components in ((tally,_COMPONENTS),(lower,_LOWER)):
                    for index,(u,v) in enumerate(components):
                        tensor[index] += contribution*((1. if u == v else 0.)-
                            2.*k[u]*k[v]*(1./squared+1./(4.*a*a)))-moment_derivative[u]*k[v]

        return terms

    def _evaluate(self,state,tally):
        state = _ewald_geometry(state,self.slab_factor)
        qsum = _ewald_state(state,self.neutralizing_background)
        moments = self.space_dipoles(state)
        forces,torques = ([[0.,0.,0.] for _ in state.ids] for _ in range(2))
        lower = [0.,0.,0.] if tally is not None else None
        terms = []
        a,cell = self.alpha,_ewald_cell(state)
        scale = 1./self.dielectric

        def accumulate(i,j,delta,kernels,weight=1.):
            qi,qj = state.charges[i],state.charges[j]
            pair = _pair(delta,qi,qj,moments[i],moments[j],kernels,self.include_charge_charge)
            energy,force,first,second = pair
            weight *= scale
            terms.append(weight*energy)
            force = tuple(weight*f for f in force)
            for axis in range(3):
                if i != j:
                    forces[i][axis] += force[axis]
                    forces[j][axis] -= force[axis]
                torques[i][axis] += weight*first[axis]
                torques[j][axis] += weight*second[axis]
            if tally is not None:
                _add_outer(tally,delta,force)
                for index,(u,v) in enumerate(_LOWER):
                    lower[index] += delta[u]*force[v]

        real_state = state._original if self.slab_factor is not None else state
        for i,j,delta,squared in neighbor_pairs(real_state,self.cutoff):
            if not _active(state.charges[i],state.charges[j],moments[i],moments[j],self.include_charge_charge):
                continue
            delta = tuple(map(float,delta))
            squared = _dot(delta,delta)
            if squared == 0.:
                raise ValueError('active electrostatic centers overlap')
            r = sqrt(squared)
            gaussian = exp(-(a*r)**2)/sqrt(pi)
            b0 = erfc(a*r)/r
            b1 = (b0+2.*a*gaussian)/squared
            b2 = (3.*b1+4.*a**3*gaussian)/squared
            b3 = (5.*b2+8.*a**5*gaussian)/squared
            accumulate(i,j,delta,(b0,b1,b2,b3))

        terms.extend(self._reciprocal(state,moments,forces,torques,tally,lower))

        terms.append(-2.*a**3/(3.*sqrt(pi))*scale*fsum(_dot(mu,mu) for mu in moments))
        if self.include_charge_charge:
            terms.append(-a/sqrt(pi)*scale*fsum(q*q for q in state.charges))
            background = -pi*qsum*qsum*scale/(2.*a*a*cell.volume)
            terms.append(background)
            if tally is not None:
                for axis in range(3):
                    tally[axis] += background

        special = self.special_bonds
        if special is not None:
            special._validate_ids(state.ids)
            index = {pid:i for i,pid in enumerate(state.ids)}
            weighted = sorted((index[x],index[y],w) for (x,y),w in special._coul_weights.items() if index[x] < index[y])
            for i,j,weight in weighted:
                if weight == 1. or not _active(state.charges[i],state.charges[j],moments[i],moments[j],self.include_charge_charge):
                    continue
                delta = tuple(map(float,state.displacement(i,j)))
                squared = _dot(delta,delta)
                if squared == 0.:
                    raise ValueError('excluded active electrostatic centers overlap')
                inverse = 1./sqrt(squared)
                accumulate(i,j,delta,(inverse,inverse**3,3.*inverse**5,15.*inverse**7),weight-1.)
        if self.slab_factor is not None:
            terms.append(_polar_slab(state,moments,self.dielectric,self.include_charge_charge,
                                     forces,torques,tally,lower))
        return _result(fsum(terms),forces,torques,lower)
