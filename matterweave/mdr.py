"""Nonlocal mechanically derived elastic-plastic sphere contacts (MDR)."""

from dataclasses import dataclass,replace
from fractions import Fraction
from itertools import combinations
from math import acos,exp,floor,hypot,isfinite,pi,sqrt

from .core import Evaluation,_MDR_MEMORY
from .granular_sds import GranularSDS,GranularSDSPlane,_triple
from .interactions import _number


# The first eighteen values of a particle row are the LAMMPS property/atom
# fields. Each wall adds seven SDS springs and twenty-seven MDR values.
PROPERTIES = ('Ro','Vcaps','Vgeo','Velas','eps_bar','dRnumerator','dRdenominator',
              'Acon0','Acon1','Atot','Atot_sum','ddelta_bar','psi',
              'history_setup_flag','sigmaxx','sigmayy','sigmazz','dRavg')
RO,VCAPS,VGEO,VELAS,EPS,DRNUM,DRDEN,ACON0,ACON1,ATOT,ASUM,DBAR,PSI,SETUP,SXX,SYY,SZZ,DRAVG = range(18)
DELTA,DELTAO,MDR,BULK,MAXMDR,YFLAG,DELTAY,CA,AADH,AC,EPSCONTACT = range(0,22,2)
PENALTY,MAXDELTA,DELTAP0,DELTAP1,DAMP = range(22,27)


def _nonadhesive(displacement,A,B,modulus):
    if displacement <= 0. or A == 0.:
        return 0.
    t = displacement/A
    if not 0. <= t <= 1.:
        raise ValueError('MDR elastic displacement exceeds the elliptical indenter')
    if t < 1e-4:
        shape = t**1.5*(16./3.+t*(-8./5.+t*(-2./7.+t*(-1./9.+t*(-5./88.)))))
    else:
        shape = acos(1.-2.*t)-(2.-4.*t)*sqrt(t-t*t)
    return .25*modulus*A*B*shape


def _adhesion(displacement,A,B,modulus,gamma,previous):
    """Stable adhesive branch; bracket both the critical radius and its root.

    Solving the monotone cubic for the turning point avoids cancellation in
    the closed cubic expression and Newton steps outside the real domain.
    """
    c = 2.*pi*gamma/modulus
    def profile(a):
        # Rationalized ellipse height remains accurate near zero contact.
        s = sqrt(max(0.,B*B*.25-a*a))
        return A*a*a/(B*(B*.5+s))
    def residual(a):
        return displacement-profile(a)+sqrt(c*a)
    a = previous
    shrinking = residual(a) < 0.
    if shrinking:
        lo,hi = 0.,B*.5
        for _ in range(80):
            mid = (lo+hi)*.5
            value = 4.*A*A*mid**3+c*B*B*mid*mid-c*B**4*.25
            if value < 0.:lo=mid
            else:hi=mid
        critical = (lo+hi)*.5
        if a < critical or residual(critical) <= 0.:
            return 0.,0.,True
        lo,hi = critical,a
        for _ in range(80):
            mid = (lo+hi)*.5
            if residual(mid) > 0.:lo=mid
            else:hi=mid
        a = (lo+hi)*.5
    height = profile(a)
    return _nonadhesive(height,A,B,modulus)+2.*modulus*(displacement-height)*a,a,shrinking


def _partition(overlap,maximum,r0,r1,p0,p1):
    if maximum == 0.:
        return 0.,0.
    distance = r0+r1-maximum
    if distance <= 0.:
        raise ValueError('MDR contact centers must remain distinct')
    a = maximum*(2.*r1-maximum)/(2.*distance)
    b = maximum*(2.*r0-maximum)/(2.*distance)
    first,second = (max(a,b),min(a,b)) if r0 < r1 else (min(a,b),max(a,b))
    if first > .95*r0:first,second=.95*r0,maximum-.95*r0
    elif second > .95*r1:first,second=maximum-.95*r1,.95*r1
    denominator = p0+p1-maximum
    if denominator == 0.:
        if overlap == maximum:return first,second
        raise ValueError('MDR rigid-flat displacement partition is singular')
    change = (overlap-maximum)/denominator
    return first+(p0-first)*change,second+(p1-second)*change


class _Adapter:
    """Per-evaluation adapter to the shared SDS friction/torque implementation."""
    _contacts = GranularSDS._contacts

    def __init__(self,model,state,properties,geometry,penalties):
        self.model,self.state,self.properties = model,state,properties
        self.geometry,self.penalties = geometry,penalties

    def __getattr__(self,name):
        return getattr(self.model,name)

    def _geometry(self,state,*,remembered=()):
        for row in self.geometry:
            self.current = row
            yield row

    def _normal_contact(self,overlap,reff,meff,normal_speed,memory,dt):
        history = list(memory[:27])
        i,j = self.current[:2]
        if dt:history[PENALTY] = self.penalties.get(tuple(sorted((i,j))),0.) if j is not None else 0.
        response = self.model._normal(self.state,self.properties,self.current,history,dt,normal_speed)
        padding = self.contact_history_size-35
        return response,tuple(history)+(0.,)*padding+(_MDR_MEMORY,)


@dataclass(frozen=True)
class MDRContact:
    """One homogeneous MDR material with planar and primitive-region walls.

    Walls are (axis, position, side, surface_energy, tangential_velocity).
    Their surface energy defaults to the particle value when it is None.
    region_walls contains (region, surface_energy) pairs; translated regions
    require wall_dt to convert finite per-step motion to wall velocity.
    Particle IDs orient normal memory; the larger ID is contact side zero.
    """
    young: float = 1e4
    poisson: float = .25
    yield_stress: float = 100.
    surface_energy: float = 0.
    bulk_trigger: float = .5
    normal_damping: float = 0.
    damping_type: int = 1
    tangential_stiffness: float = 0.
    tangential_damping: float = 0.
    friction: float = 0.
    tangential: str = 'linear_history'
    rolling: tuple = None
    twisting: object = None
    walls: tuple = ()
    region_walls: tuple = ()
    wall_dt: float = None
    history = True
    particle_memory = True
    velocity_dependent = True
    requires_spheres = True

    def __post_init__(self):
        _number(self.young,'MDR Young modulus',positive=True)
        _number(self.yield_stress,'MDR yield stress',positive=True)
        for name in ('poisson','surface_energy','bulk_trigger','normal_damping',
                     'tangential_stiffness','tangential_damping','friction'):
            _number(getattr(self,name),'MDR '+name,nonnegative=True)
        if self.poisson >= .5 or self.bulk_trigger > 1.:
            raise ValueError('MDR needs Poisson ratio below 0.5 and bulk trigger at most one')
        if type(self.damping_type) is not int or self.damping_type not in (1,2):
            raise ValueError('MDR damping type must be integer one or two')
        if self.tangential not in ('linear_history','mindlin'):
            raise ValueError('MDR tangential law must be linear_history or mindlin')
        if self.rolling is not None:object.__setattr__(self,'rolling',_triple(self.rolling,'MDR rolling SDS'))
        if self.twisting is not None and self.twisting != 'marshall':
            object.__setattr__(self,'twisting',_triple(self.twisting,'MDR twisting SDS'))
        walls = []
        for row in self.walls:
            if len(row) != 5:
                raise ValueError('MDR wall needs axis, position, side, surface energy and tangential velocity')
            axis,position,side,gamma,velocity = row
            plane = GranularSDSPlane(axis=axis,position=position,side=side,wall_velocity=velocity)
            gamma = self.surface_energy if gamma is None else gamma
            _number(gamma,'MDR wall surface energy',nonnegative=True)
            walls.append((axis,float(position),side,float(gamma),plane.wall_velocity))
        if len(set(walls)) != len(walls):
            raise ValueError('MDR walls must be distinct')
        object.__setattr__(self,'walls',tuple(walls))
        from .regions import MovingRegion,BreathingRegion,region_from_spec
        regions=[]
        for region,gamma in self.region_walls:
            if isinstance(region,dict):region=region_from_spec(region)
            self._region_leaves(region)
            gamma=self.surface_energy if gamma is None else gamma;_number(gamma,'MDR region surface energy',nonnegative=True)
            regions.append((region,float(gamma)))
        if len(set(regions))!=len(regions):raise ValueError('MDR region walls must be distinct')
        object.__setattr__(self,'region_walls',tuple(regions))
        if self.wall_dt is not None:
            _number(self.wall_dt,'MDR wall timestep',positive=True);value=float(self.wall_dt);_number(value,'MDR wall timestep',positive=True);object.__setattr__(self,'wall_dt',value)
        if any(type(leaf) in (MovingRegion,BreathingRegion) for region,gamma in regions for path,leaf in self._region_leaves(region)) and self.wall_dt is None:raise ValueError('moving MDR regions require wall_dt')

        if not all(isfinite(v) and v > 0. for v in (self.modulus,self.shear,self.bulk)):
            raise ValueError('MDR elastic moduli must remain finite and positive')

    @property
    def modulus(self):return self.young/(1.-self.poisson*self.poisson)
    @property
    def shear(self):return self.young/(2.*(1.+self.poisson))
    @property
    def bulk(self):return self.young/(3.*(1.-2.*self.poisson))
    @property
    def contact_history_size(self):return max(35,19+34*self.wall_count)
    @staticmethod
    def _region_leaves(region,prefix=()):
        from .regions import PlaneRegion,SphereRegion,CylinderRegion,BlockRegion,PrismRegion,MovingRegion,BreathingRegion,UnionRegion,IntersectionRegion
        if type(region) in (UnionRegion,IntersectionRegion):
            if region.side!='in':raise ValueError('MDR Boolean regions require the inside operation')
            return tuple(row for i,child in enumerate(region.regions) for row in MDRContact._region_leaves(child,prefix+(i,)))
        base=region.region if type(region) is MovingRegion else region
        if type(base) is BreathingRegion:base=base.region
        if type(base) not in (PlaneRegion,SphereRegion,CylinderRegion,BlockRegion,PrismRegion):raise ValueError('MDR leaves require supported primitives; move individual Boolean children')
        if type(base) in (BlockRegion,PrismRegion) and base.side!='in':raise ValueError('MDR blocks and prisms require the inside region')
        if type(base) is CylinderRegion and base.side=='out' and (base.lower is not None or base.upper is not None):raise ValueError('MDR outside cylinders must have no end caps')
        return ((prefix,region),)

    @staticmethod
    def _region_faces(region):
        from .regions import CylinderRegion,BlockRegion,PrismRegion,MovingRegion,BreathingRegion
        base=region.region if type(region) is MovingRegion else region
        if type(base) is BreathingRegion:base=base.region
        if type(base) in (BlockRegion,PrismRegion):return 6
        if type(base) is CylinderRegion and base.side=='in':return 1+int(base.lower is not None)+int(base.upper is not None)
        return 1

    @property
    def _region_facets(self):return tuple((region,gamma,path+(face,) if path else face) for region,gamma in self.region_walls for path,leaf in self._region_leaves(region) for face in range(self._region_faces(leaf)))

    @property
    def wall_count(self):return len(self.walls)+len(self._region_facets)

    def _pad(self,payload):
        return tuple(payload)+(0.,)*(self.contact_history_size-len(payload)-1)+(_MDR_MEMORY,)

    def _validate_memory(self,previous):
        for (first,second),values in previous.items():
            if first == second:
                if (any(values[k] <= 0. for k in (RO,VGEO,VELAS,ATOT)) or values[SETUP] != 1.
                        or any(values[k] < 0. for k in (VCAPS,ACON0,ACON1,DRAVG))):
                    raise ValueError('MDR particle memory needs positive volumes, radius and area')
                contacts=[values[18+34*w+7:18+34*w+34] for w in range(self.wall_count)]
            else:
                contacts=[values[7:34]]
            for h in contacts:
                if (any(h[k] < 0. for k in (BULK,BULK+1,MAXMDR,MAXMDR+1,AADH,AADH+1,AC,AC+1,PENALTY,MAXDELTA,DAMP))
                        or h[YFLAG] not in (0.,1.) or h[YFLAG+1] not in (0.,1.)):
                    raise ValueError('MDR contact memory needs nonnegative maxima, areas and valid yield flags')

    def prepare_contact(self,state,*,dt,index):
        if state.radii is None:
            raise ValueError('MDR contacts require sphere radii and angular velocities')
        if self.region_walls and self.wall_dt is not None and dt and dt!=self.wall_dt:raise ValueError('MDR contact timestep must match wall_dt')
        previous = {(row[1],row[2]):row[3:] for row in state.contact_history if row[0] == index}
        self._validate_memory(previous)
        rows = [row for row in state.contact_history if row[0] != index or row[1] != row[2]]
        radii = list(state.radii)
        for i,pid in enumerate(state.ids):
            old = previous.get((pid,pid))
            if old is None:
                p = [0.]*(self.contact_history_size-1)
                p[RO] = radii[i]
                p[VGEO] = p[VELAS] = 4.*pi*radii[i]**3/3.
                p[ATOT],p[PSI],p[SETUP] = 4.*pi*radii[i]**2,1.,1.
            else:
                p = list(old[:-1])
            if dt:
                radius = radii[i]
                volume = 4.*pi*p[RO]**3/3.
                p[VGEO] = min(4.*pi*radius**3/3.-p[VCAPS],volume)
                p[VELAS] = volume*(1.+p[EPS])
                p[ATOT] = 4.*pi*radius*radius+p[ASUM]
                if min(p[VGEO],p[VELAS],p[ATOT]) <= 0.:
                    raise ValueError('MDR particle volume and surface area must remain positive')
                p[PSI] = (p[ATOT]-p[ACON1])/p[ATOT]
                if self.bulk_trigger < p[PSI]:
                    weight = 1./(1.+exp(-75.*(p[PSI]-.2))) if p[PSI] > .1 else 0.
                    denominator = p[DRDEN]-4.*pi*radius*radius
                    if denominator == 0.:
                        raise ValueError('MDR radius growth denominator is zero')
                    growth = max(p[DRNUM]/denominator*weight,0.)
                    if growth > 0.:
                        p[DRAVG] += (growth-p[DRAVG])/10.
                        if radius+growth < 1.5*p[RO]:radii[i]+=p[DRAVG]
                p[ACON0] = p[ACON1]
                for k in (VCAPS,EPS,DRNUM,DRDEN,ACON1,ASUM,DBAR,SXX,SYY,SZZ):p[k]=0.
            rows.append((index,pid,pid)+self._pad(p))
        return replace(state,radii=tuple(radii),contact_history=tuple(rows))

    def _geometries(self,state):
        pair = list(GranularSDS(normal_stiffness=1.)._geometry(state))
        walls = [list(GranularSDSPlane(axis=axis,position=position,side=side,
                                     wall_velocity=velocity)._geometry(state))
                 for axis,position,side,gamma,velocity in self.walls]
        walls.extend(self._region_geometry(state,region,face=face) for region,gamma,face in self._region_facets)
        for geometry in walls:
            if any(row[4] > state.radii[row[0]] for row in geometry):
                raise ValueError('MDR particle centers must remain inside every confining wall')
        return pair,walls

    def _region_geometry(self,state,region,*,face=0):
        if isinstance(face,tuple):return self._boolean_geometry(state,region,face)
        from .regions import PlaneRegion,SphereRegion,CylinderRegion,MovingRegion,BreathingRegion
        moving=type(region) is MovingRegion;base=region.region if moving else region
        breathing=base if type(base) is BreathingRegion else None
        if breathing is not None:base=breathing.at_step(state.step)
        from .region_motion import _multiply
        rotation,translation=(region.pose(state.step)[:2] if moving else (((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)),(0.,)*3))
        if state.cell is not None:
            for periodic,lattice in zip(state.cell.periodic,state.cell.vectors):
                if not periodic:continue
                if type(base) is PlaneRegion:
                    normal=_multiply(rotation,base._unit) if moving else base._unit
                    if sum(Fraction(float(x))*Fraction(n) for x,n in zip(lattice,normal))!=0:raise ValueError('periodic translations must be tangent to MDR region planes')
                elif type(base) is CylinderRegion and base.lower is None and base.upper is None:
                    axis='xyz'.index(base.axis);direction=tuple(row[axis] for row in rotation)
                    if any(Fraction(float(lattice[a]))*Fraction(direction[b])-Fraction(float(lattice[b]))*Fraction(direction[a]) for a,b in ((0,1),(0,2),(1,2))):raise ValueError('periodic translations must follow the MDR cylinder axis')
                else:raise ValueError('bounded MDR region walls require a nonperiodic cell')
        wall_velocity=(0.,)*3;angular_speed=Fraction(0);omega=(Fraction(0),)*3;translation_velocity=(Fraction(0),)*3
        if moving and state.step>0:
            current=region._sample(state.step);previous=region._sample(state.step-1)
            translation_velocity=tuple((Fraction(a)-Fraction(b))/Fraction(self.wall_dt) for a,b in zip(current[0],previous[0]));angular_speed=(Fraction(current[2])-Fraction(previous[2]))/Fraction(self.wall_dt);omega=tuple(angular_speed*Fraction(n) for n in region._unit)
            if not angular_speed:
                try:wall_velocity=tuple(map(float,translation_velocity))
                except OverflowError as exc:raise ValueError('MDR region velocity exceeds finite range') from exc
        radial_speed=Fraction(0)
        if breathing is not None and state.step>0 and face==0:
            radial_speed=(Fraction(base.radius)-Fraction(breathing.sample(state.step-1)[0]))/Fraction(self.wall_dt)
            if base.side=='in':radial_speed=-radial_speed
        rows=[]
        for i,point in enumerate(state.positions):
            point=tuple(map(float,point))
            if state.cell is not None and any(state.cell.periodic):
                fractional=state.cell.fractional(point);images=tuple(floor(x) if periodic else 0 for x,periodic in zip(fractional,state.cell.periodic))
                if any(images):point=state.cell.cartesian(tuple(x-image for x,image in zip(fractional,images)))
            contacts=region.contacts(point,step=state.step)
            if len(contacts)!=self._region_faces(region):raise ValueError('MDR region surface count changed')
            distance,normal=contacts[face];radius=state.radii[i];overlap=radius-distance
            if overlap<=0.:continue
            if normal is None:raise ValueError('active MDR region normal is undefined')
            reff=radius
            if type(base) is SphereRegion or (type(base) is CylinderRegion and face==0):
                curvature=(radius/base.radius)*(.5 if type(base) is CylinderRegion else 1.)
                denominator=1.+(curvature if base.side=='out' else -curvature)
                if denominator<=0.:raise ValueError('curved MDR contact requires a positive effective radius')
                reff=radius/denominator
                if not isfinite(reff):raise ValueError('MDR curved effective radius exceeds finite range')
            if angular_speed or radial_speed:
                cross=(Fraction(0),)*3
                if angular_speed:
                    arm=tuple(Fraction(float(x))-Fraction(float(distance))*Fraction(float(n))-Fraction(o)-Fraction(t) for x,n,o,t in zip(point,normal,region.origin,translation));cross=(omega[1]*arm[2]-omega[2]*arm[1],omega[2]*arm[0]-omega[0]*arm[2],omega[0]*arm[1]-omega[1]*arm[0])
                try:relative=tuple(float(Fraction(float(v))-u-w-radial_speed*Fraction(float(n))) for v,u,w,n in zip(state.velocities[i],translation_velocity,cross,normal))
                except OverflowError as exc:raise ValueError('rotating MDR surface velocity exceeds finite range') from exc
            else:relative=tuple(v-u for v,u in zip(state.velocities[i],wall_velocity))
            spin=tuple(radius*w for w in state.angular_velocities[i])
            rows.append((i,None,None,normal,overlap,reff,state.masses[i],relative,spin,state.angular_velocities[i],(radius,0.),1.))
        return rows

    def _boolean_geometry(self,state,region,path):
        from types import SimpleNamespace
        from .region_boolean import _contact_sites,region_contains
        from .region_geometry import _outside
        if state.cell is not None and any(state.cell.periodic):raise ValueError('MDR Boolean walls require a nonperiodic cell')
        leaf=region
        for index in path[:-1]:leaf=leaf.regions[index]
        result=[]
        for i,point in enumerate(state.positions):
            point=tuple(map(float,point))
            if not region_contains(region,point,step=state.step):_outside()
            sites=_contact_sites(region,point,step=state.step,velocities=False)
            if any(distance<=0. for distance,normal,velocity,site in sites):_outside()
            event=next((row for row in sites if row[3]==path),None)
            if event is None or event[0]>=state.radii[i]:continue
            single=SimpleNamespace(positions=(point,),velocities=(state.velocities[i],),masses=(state.masses[i],),radii=(state.radii[i],),angular_velocities=(state.angular_velocities[i],),cell=state.cell,step=state.step)
            for row in self._region_geometry(single,leaf,face=path[-1]):result.append((i,)+row[1:])
        return result

    def _penalties(self,state,geometry):
        edges = {tuple(sorted(row[:2])):row for row in geometry}
        penalties = dict.fromkeys(edges,0.)
        adjacent = {i:set() for i in range(len(state.ids))}
        for i,j in edges:adjacent[i].add(j);adjacent[j].add(i)
        for i in adjacent:
            for j,k in combinations(sorted(v for v in adjacent[i] if v > i),2):
                if k not in adjacent[j]:continue
                pairs = ((i,j),(i,k),(j,k))
                # A loop winding around the periodic cell is not an obstructing
                # triangle. Use one coherent image of all three centers, as
                # the source does with its central particle's ghost neighbors.
                def displacement(key):
                    row=edges[key]
                    return row[2] if row[0]==key[0] else tuple(-x for x in row[2])
                ij,ik,jk=map(displacement,pairs)
                scale=max(1.,*(hypot(*edges[key][2]) for key in pairs))
                if any(abs(b-a-c)>1.5e-14*scale for a,b,c in zip(ij,ik,jk)):
                    continue
                # The source uses largest separation, including unequal radii.
                a,b = max(pairs,key=lambda key:hypot(*edges[key][2]))
                c = next(v for v in (i,j,k) if v not in (a,b))
                arms = []
                for v in (a,b):
                    key = tuple(sorted((v,c)))
                    row = edges[key]
                    sign = 1. if row[0] == v else -1.
                    arms.append(tuple(sign*x for x in row[3]))
                cosine = max(-1.,min(1.,sum(x*y for x,y in zip(*arms))))
                angle = acos(cosine)
                penalties[(a,b)] += 1./(1.+exp(-50.*(angle/pi-.5)))
        return penalties

    def _normal(self,state,properties,row,h,dt,normal_speed):
        i,j,delta_vector,normal,overlap,reff,meff = row[:7]
        h[MAXDELTA] = max(overlap,h[MAXDELTA])
        if j is None:
            sides,parts = (i,),(overlap,)
        else:
            sides = tuple(sorted((i,j),key=lambda k:state.ids[k],reverse=True))
            parts = _partition(overlap,h[MAXDELTA],*(state.radii[k] for k in sides),h[DELTAP0],h[DELTAP1])
        gamma = self.surface_energy
        weight = max(1.-h[PENALTY],0.)
        forces,a_damp = [],0.
        for side,(k,delta) in enumerate(zip(sides,parts)):
            p = properties[k]
            radius,original = state.radii[k],p[RO]
            change = delta-h[DELTA+side]
            deltao = delta-(radius-original)
            changeo = deltao-h[DELTAO+side]
            mean = p[DBAR] if dt else 0.
            dmdr,dbulk = (min(change-mean,delta-h[MDR+side]),mean) if p[PSI] < self.bulk_trigger else (change,0.)
            displacement = h[MDR+side]+dmdr
            bulk = max(0.,h[BULK+side]+dbulk)
            maximum = max(displacement,h[MAXMDR+side])
            h[MAXMDR+side] = maximum
            pressure = self.yield_stress*(1.75*exp(-4.4*maximum/radius)+1.)
            if dt:
                h[DELTA+side],h[DELTAO+side],h[MDR+side],h[BULK+side] = delta,deltao,displacement,bulk
                if not h[YFLAG+side] and displacement >= maximum and displacement > 0.:
                    hertz = 4.*self.modulus*sqrt(displacement)/(3.*pi*sqrt(radius))
                    if hertz > pressure:
                        h[YFLAG+side],h[DELTAY+side] = 1.,displacement
                        h[CA+side] = pi*(displacement**2-displacement*radius)
            intercept = h[CA+side]
            if h[YFLAG+side]:
                amax = sqrt(max(0.,2.*maximum*radius-maximum**2+intercept/pi))
                A,B = 4.*pressure/self.modulus*amax,2.*amax
                if A and amax:
                    elastic_max = A*.5
                    fmax = self.modulus*A*B*pi/8.
                    z = radius-(maximum-elastic_max)
                    length = hypot(amax,z)
                    correction = (2.*amax**2*(self.poisson-1.)-(2.*self.poisson-1.)*z*(-z+length))*fmax/(2.*pi*amax**2*self.shear*length)
                    elastic = (displacement-maximum+elastic_max+correction)/(1.+correction/elastic_max)
                    if dt:h[DELTAP0+side]=maximum-(elastic_max+correction)
                else:
                    elastic = 0.
                    if dt:h[DELTAP0+side]=maximum
            else:
                A,B,elastic,amax = 4.*radius,2.*radius,displacement,sqrt(max(0.,maximum*radius))
            a_na = B*sqrt(max(0.,A-elastic))*sqrt(elastic)/A if elastic > 0. and A else 0.
            a_adh = min(h[AADH+side],.99*amax)
            if gamma and A and a_adh > 0. and displacement != maximum and a_na < a_adh:
                force,a_adh,shrinking = _adhesion(elastic,A,B,self.modulus,gamma,a_adh)
                if dt and shrinking:h[AADH+side]=a_adh
            else:
                force = _nonadhesive(elastic,A,B,self.modulus)
                if dt:h[AADH+side]=(.99 if gamma else 1.)*a_na
            a_damp += a_adh if gamma else a_na
            area = max(0.,pi*delta*radius if not h[YFLAG+side] else pi*(2.*delta*radius-delta**2)+intercept)
            bulk_force = p[ACON0]*bulk*self.bulk*area/p[VGEO] if bulk > 0. else 0.
            forces.append(force+bulk_force)
            if dt:
                p[ASUM] += weight*(area-2.*pi*radius*(maximum+bulk))
                p[ACON1] += weight*area
                h[AC+side] = weight*area
                p[VCAPS] += pi/3.*delta**2*(3.*radius-delta)
                branch = -(original-deltao)
                eps = weight*(force+bulk_force)*branch/(3.*self.bulk*p[VELAS])
                p[EPS] += eps
                if displacement == maximum and h[YFLAG+side] and force > 0.:
                    volume = 4.*pi*original**3/3.
                    p[DRNUM] -= volume*(eps-h[EPSCONTACT+side])
                    p[DRNUM] -= weight*pi*changeo*(2.*deltao*original-deltao**2+radius**2-original**2)
                    p[DRDEN] += weight*2.*pi*radius*(deltao+radius-original)
                h[EPSCONTACT+side] = eps
                for axis in range(3):
                    p[SXX+axis] += weight*(force+bulk_force)*branch*normal[axis]**2/p[VELAS]
        if j is None:
            a_damp *= .5
            force = weight*forces[0]*(exp(10.7*(parts[0]-(state.radii[i]-properties[i][RO]))/properties[i][RO]-10.)+1.)
            stiffness = self.modulus*a_damp
        else:
            force = weight*sum(forces)*.5
            stiffness = 2.*self.modulus*a_damp
        if dt:h[DAMP]=sqrt(meff*stiffness) if a_damp > 0. else 0.
        prefactor = self.normal_damping*(h[DAMP] if self.damping_type == 1 else float(h[DAMP] != 0.))
        force -= prefactor*normal_speed
        return sqrt(max(0.,overlap*reff)),force,0.,abs(force),prefactor

    def evaluate_contact(self,state,*,dt,index,virial=False):
        previous = {(r[1],r[2]):r[3:] for r in state.contact_history if r[0] == index}
        properties = [list(previous[(pid,pid)][:-1]) for pid in state.ids]
        pair,walls = self._geometries(state)
        penalties = self._penalties(state,pair) if dt else {}
        if dt:
            for wall_index,geometry in enumerate([pair]+walls):
                for row in geometry:
                    i,j,delta_vector,normal,overlap = row[:5]
                    if j is None:
                        offset=18+34*(wall_index-1)
                        h=properties[i][offset+7:offset+34]
                        sides,parts=(i,),(overlap,)
                    else:
                        key=tuple(sorted((state.ids[i],state.ids[j])))
                        h=previous.get(key,(0.,)*self.contact_history_size)[7:34]
                        sides=tuple(sorted((i,j),key=lambda k:state.ids[k],reverse=True))
                        parts=_partition(overlap,max(overlap,h[MAXDELTA]),*(state.radii[k] for k in sides),h[DELTAP0],h[DELTAP1])
                    for side,(k,part) in enumerate(zip(sides,parts)):
                        p=properties[k]
                        if p[ACON0]:p[DBAR]+=h[AC+side]/p[ACON0]*(part-h[DELTA+side])
        tally = [0.]*6 if virial else None
        adapter = _Adapter(self,state,properties,pair,penalties)
        result = adapter._contacts(state,tally,dt,index)
        history = list(result.contact_history)
        forces,torques = [list(row) for row in result.forces],[list(row) for row in result.torques]
        for w,geometry in enumerate(walls):
            offset = 18+34*w
            memory = tuple((index,pid,pid)+self._pad(properties[i][offset:offset+34]) for i,pid in enumerate(state.ids))
            wall_state = replace(state,contact_history=memory)
            # The adapter owns this evaluation's wall coefficient; no model state
            # or cached geometry is mutated, including during nested evaluations.
            gamma=self.walls[w][3] if w<len(self.walls) else self._region_facets[w-len(self.walls)][1]
            wall_model = replace(self,surface_energy=gamma)
            adapter = _Adapter(wall_model,wall_state,properties,geometry,{})
            wall_result = adapter._contacts(wall_state,tally,dt,index)
            updated = {row[1]:row[3:37] for row in wall_result.contact_history}
            for i,pid in enumerate(state.ids):
                properties[i][offset:offset+34] = updated.get(pid,(0.,)*34)
                for axis in range(3):
                    forces[i][axis]+=wall_result.forces[i][axis]
                    torques[i][axis]+=wall_result.torques[i][axis]
        for i,pid in enumerate(state.ids):history.append((index,pid,pid)+self._pad(properties[i]))
        # MDR has no conservative potential: LAMMPS reports zero pair energy.
        if not all(isfinite(v) for rows in (forces,torques) for row in rows for v in row):
            raise ValueError('MDR forces and torques exceed the finite range')
        return Evaluation(0.,tuple(map(tuple,forces)),tuple(tally) if virial else None,
                          torques=tuple(map(tuple,torques)),contact_history=tuple(sorted(history)),
                          virial_lower=result.virial_lower)

    def evaluate(self,state):
        from .core import evaluate
        return evaluate(state,(self,))

    def evaluate_with_virial(self,state):
        from .core import evaluate
        return evaluate(state,(self,),virial=True)

    def particle_properties(self,state,*,index=0):
        """Return saved particle properties keyed by persistent particle ID."""
        return {row[1]:dict(zip(PROPERTIES,row[3:21])) for row in state.contact_history
                if row[0] == index and row[1] == row[2]}
