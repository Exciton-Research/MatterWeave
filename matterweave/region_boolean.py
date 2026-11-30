"""Boolean region volumes and exposed child-surface wall contacts."""

from dataclasses import dataclass,field,replace
from math import fsum,hypot

from .region_geometry import _vector,_outside,_OutsideRegion


def _levels(region,point):
    """Closed and strictly interior membership of a primitive's geometry."""
    from .regions import SphereRegion,PlaneRegion,BlockRegion,CylinderRegion,ConeRegion,PrismRegion,EllipsoidRegion
    if type(region) is SphereRegion:
        rho=hypot(*(x-c for x,c in zip(point,region.center)))
        return rho<=region.radius,rho<region.radius
    if type(region) is PlaneRegion:
        value=fsum((x-o)*n for x,o,n in zip(point,region.origin,region._unit))
        return value>=0.,value>0.
    if type(region) is BlockRegion:
        values=tuple(zip(point,region.bounds[::2],region.bounds[1::2]))
        return all(lo<=x<=hi for x,lo,hi in values),all(lo<x<hi for x,lo,hi in values)
    if type(region) is PrismRegion:
        delta=tuple(x-lo for x,lo in zip(point,region.bounds[::2]))
        values=region._cell.fractional(delta)
        return all(0<=x<=1 for x in values),all(0<x<1 for x in values)
    if type(region) is EllipsoidRegion:
        rho=hypot(*((x-c)/a for x,c,a in zip(point,region.center,region.semiaxes)))
        return rho<=1.,rho<1.
    if type(region) in (CylinderRegion,ConeRegion):
        axis='xyz'.index(region.axis);z=point[axis]
        rho=hypot(*(x-c for i,(x,c) in enumerate(zip(point,region.center)) if i!=axis))
        radius=(region.radius if type(region) is CylinderRegion else
            region.radii[0]+(z-region.lower)/(region.upper-region.lower)*(region.radii[1]-region.radii[0]))
        closed=rho<=radius and (region.lower is None or z>=region.lower) and (region.upper is None or z<=region.upper)
        strict=rho<radius and (region.lower is None or z>region.lower) and (region.upper is None or z<region.upper)
        return closed,strict
    raise ValueError('membership requires a supported primitive region')


def _local(region,point,step):
    from .region_motion import _multiply
    rotation,translation,_,_=region.pose(step)
    relative=tuple(x-o-d for x,o,d in zip(point,region.origin,translation))
    body=_multiply(tuple(zip(*rotation)),relative)
    return tuple(x+o for x,o in zip(body,region.origin)),rotation


def region_contains(region,point,*,step=0):
    """Source-style volume membership: side-in boundaries are included."""
    from .region_open import OpenRegion
    from .region_motion import MovingRegion
    from .region_breathing import BreathingRegion
    point=_vector(point,'region membership point')
    if type(region) is OpenRegion:return region_contains(region.region,point,step=step)
    if type(region) is MovingRegion:return region_contains(region.region,_local(region,point,step)[0],step=step)
    if type(region) is BreathingRegion:return region_contains(region.at_step(step),point,step=step)
    if isinstance(region,_BooleanRegion):
        values=(region_contains(child,point,step=step) for child in region.regions)
        inside=any(values) if region._operation=='union' else all(values)
    else:inside=_levels(region,point)[0]
    return inside if region.side=='in' else not inside


def _complement(region):
    from .region_open import OpenRegion
    from .region_motion import MovingRegion
    from .region_breathing import BreathingRegion
    if type(region) in (OpenRegion,MovingRegion,BreathingRegion):return replace(region,region=_complement(region.region))
    return replace(region,side='out' if region.side=='in' else 'in')


def _open(region):
    from .region_motion import MovingRegion
    from .region_open import OpenRegion
    return _open(region.region) if type(region) is MovingRegion else type(region) is OpenRegion


def _boundary_contacts(region,point):
    """Retain zero child distances until Boolean exposure is decided."""
    from .regions import SphereRegion,PlaneRegion,BlockRegion,CylinderRegion,ConeRegion,PrismRegion,EllipsoidRegion
    if region.side=='out':return ((0.,None),)
    if type(region) is SphereRegion:
        return ((0.,tuple((c-x)/region.radius for x,c in zip(point,region.center))),)
    if type(region) is PlaneRegion:return ((0.,region._unit),)
    if type(region) is BlockRegion:
        return tuple((distance,tuple(sign if a==axis else 0. for a in range(3)))
            for axis,(x,lo,hi) in enumerate(zip(point,region.bounds[::2],region.bounds[1::2]))
            for distance,sign in ((x-lo,1.),(hi-x,-1.)))
    if type(region) is PrismRegion:
        values=region._cell.fractional(tuple(x-lo for x,lo in zip(point,region.bounds[::2])))
        return tuple(contact for x,width,n in zip(values,region._widths,region._normals)
            for contact in ((x*width,n),((1-x)*width,tuple(-v for v in n))))
    if type(region) is EllipsoidRegion:
        scale=min(region.semiaxes)
        gradient=tuple(((c-x)/a)*(scale/a) for x,c,a in zip(point,region.center,region.semiaxes))
        norm=hypot(*gradient)
        return ((0.,tuple(x/norm for x in gradient)),)
    axis='xyz'.index(region.axis);z=point[axis]
    delta=tuple(x-c if i!=axis else 0. for i,(x,c) in enumerate(zip(point,region.center)))
    rho=hypot(*delta);radial=tuple(x/rho for x in delta) if rho else None
    if type(region) is CylinderRegion:
        contacts=[(region.radius-rho,tuple(-x for x in radial) if radial is not None else None)]
        for end,sign in ((region.lower,1.),(region.upper,-1.)):
            if end is not None:contacts.append((sign*(z-end),tuple(sign if i==axis else 0. for i in range(3))))
        return tuple(contacts)
    from .region_shapes import _segment
    near=_segment((rho,z),(region.radii[0],region.lower),(region.radii[1],region.upper))
    contacts=[]
    for qr,qz in (near,(rho,region.lower),(rho,region.upper)):
        dr,dz=rho-qr,z-qz;distance=hypot(dr,dz)
        normal=(None if not distance or (radial is None and dr) else
            tuple(dz/distance if i==axis else (dr*radial[i]/distance if radial is not None else 0.) for i in range(3)))
        contacts.append((distance,normal))
    return tuple(contacts)


def _contact_sites(region,point,*,step=0,velocities=True):
    """Contact events with stable child/face paths; optionally omit velocities."""
    from .region_open import OpenRegion
    from .region_motion import MovingRegion,_multiply
    from .region_breathing import BreathingRegion
    if isinstance(region,_BooleanRegion):return region._events(point,step,_paths=True,_velocities=velocities)
    if type(region) is BreathingRegion:
        events=_contact_sites(region.at_step(step),point,step=step,velocities=False);rate=region.sample(step)[1] if velocities else 0.;sign=-1. if region.side=='in' else 1.
        return tuple((distance,normal,tuple(sign*rate*n for n in normal) if normal is not None and path==(0,) else (0.,0.,0.),path) for distance,normal,velocity,path in events)
    if type(region) is MovingRegion:
        local,rotation=_local(region,point,step);velocity=region.velocity_per_step(point,step) if velocities else (0.,0.,0.)
        events=[]
        for distance,normal,local_velocity,path in _contact_sites(region.region,local,step=step,velocities=velocities):
            moved=_multiply(rotation,local_velocity)
            events.append((distance,_multiply(rotation,normal) if normal is not None else None,
                tuple(a+b for a,b in zip(velocity,moved)),path))
        return tuple(events)
    if type(region) is OpenRegion:contacts=region.contacts(point,step=step)
    else:
        try:contacts=region.contacts(point,step=step)
        except _OutsideRegion:
            closed,strict=_levels(region,point)
            contacts=_boundary_contacts(region,point) if closed and not strict else ()
    return tuple((distance,normal,(0.,0.,0.),(face,)) for face,(distance,normal) in enumerate(contacts))



def contact_events(region,point,*,step=0):
    """Distance, allowed-side normal and boundary velocity per step."""
    return tuple(event[:3] for event in _contact_sites(region,point,step=step))

def has_motion(region):
    from .region_motion import MovingRegion
    from .region_breathing import BreathingRegion
    return type(region) in (MovingRegion,BreathingRegion) or (isinstance(region,_BooleanRegion) and any(map(has_motion,region.regions)))


@dataclass(frozen=True)
class _BooleanRegion:
    regions: tuple
    side: str = 'in'
    _query_regions: tuple = field(init=False,repr=False,compare=False)
    _query_operation: str = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        from .regions import REGIONS,region_from_spec
        from .region_geometry import _side
        _side(self.side)
        children=tuple(region_from_spec(child) if isinstance(child,dict) else child for child in self.regions)
        if len(children)<2 or any(type(child) not in tuple(REGIONS.values()) for child in children):
            raise ValueError('Boolean regions require at least two supported child regions')
        if any(child in children[:i] for i,child in enumerate(children)):
            raise ValueError('Boolean child region definitions must be distinct')
        object.__setattr__(self,'regions',children)
        operation=self._operation
        if self.side=='out':
            children=tuple(map(_complement,children));operation='intersect' if operation=='union' else 'union'
        object.__setattr__(self,'_query_regions',children)
        object.__setattr__(self,'_query_operation',operation)

    def contains(self,point,*,step=0):return region_contains(self,point,step=step)

    def _events(self,point,step,*,_paths=False,_velocities=True):
        point=_vector(point,'Boolean region contact point')
        if not self.contains(point,step=step):return ()
        events=[];children=self._query_regions
        for i,child in enumerate(children):
            for distance,normal,velocity,path in _contact_sites(child,point,step=step,velocities=_velocities):
                near=point if normal is None else tuple(x-distance*n for x,n in zip(point,normal))
                others=[other for j,other in enumerate(children) if j!=i]
                if normal is not None or distance==0.:
                    if self._query_operation=='union':
                        if any(not _open(other) and region_contains(other,near,step=step) for other in others):continue
                    elif not all(region_contains(other,near,step=step) for other in others):continue
                event=(distance,normal,velocity)
                events.append(event+((i,)+path,) if _paths else event)
        return tuple(events)

    def contacts(self,point,*,step=0):
        point=_vector(point,'Boolean region contact point')
        if not self.contains(point,step=step):_outside()
        result=tuple((distance,normal) for distance,normal,_ in self._events(point,step))
        if any(distance<=0. for distance,_ in result):_outside()
        return result


@dataclass(frozen=True)
class UnionRegion(_BooleanRegion):
    """Union of child allowed volumes with exposed child-surface contacts."""
    _operation='union'


@dataclass(frozen=True)
class IntersectionRegion(_BooleanRegion):
    """Intersection of child allowed volumes with exposed child surfaces."""
    _operation='intersect'
