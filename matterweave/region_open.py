"""Open primitive containers with reference or additive surface contacts."""

from dataclasses import dataclass,field,replace
from itertools import product
from math import fsum,hypot

from .region_geometry import _vector,_direction
from .region_shapes import _segment,_least_squares


@dataclass(frozen=True)
class OpenRegion:
    region: object
    open_faces: tuple
    mode: str = 'reference'
    _inside: object = field(init=False,repr=False,compare=False)
    _indices: tuple = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        from .regions import BlockRegion,CylinderRegion,ConeRegion,PrismRegion,region_from_spec
        if isinstance(self.region,dict):
            object.__setattr__(self,'region',region_from_spec(self.region))
        if type(self.region) not in (BlockRegion,PrismRegion,CylinderRegion,ConeRegion):
            raise ValueError('open regions need a block, prism, cylinder or cone')
        faces = tuple(self.open_faces)
        count = 6 if type(self.region) in (BlockRegion,PrismRegion) else 3
        if not faces or len(set(faces)) != len(faces) or any(type(i) is not int or not 1 <= i <= count for i in faces):
            raise ValueError('open_faces must select distinct integer face numbers in the primitive range')
        object.__setattr__(self,'open_faces',tuple(sorted(faces)))
        if self.mode not in ('reference','sum'):
            raise ValueError('open region mode must be reference or sum')
        inside = replace(self.region,side='in')
        object.__setattr__(self,'_inside',inside)
        indices = tuple(range(1,7)) if count == 6 else (3,1,2)
        if type(self.region) is CylinderRegion:
            indices = (3,)+((1,) if self.region.lower is not None else ())+((2,) if self.region.upper is not None else ())
        object.__setattr__(self,'_indices',indices)

    def _interior(self,point):
        from .regions import BlockRegion,PrismRegion,CylinderRegion
        r = self.region
        if type(r) is BlockRegion:
            return all(lo < x < hi for x,lo,hi in zip(point,r.bounds[::2],r.bounds[1::2]))
        if type(r) is PrismRegion:
            p = tuple(x-lo for x,lo in zip(point,r.bounds[::2]))
            return all(0. < x < 1. for x in r._cell.fractional(p))
        axis = 'xyz'.index(r.axis)
        z = point[axis]
        rho = hypot(*(x-c for i,(x,c) in enumerate(zip(point,r.center)) if i != axis))
        if type(r) is CylinderRegion:
            return (rho < r.radius and (r.lower is None or z > r.lower) and (r.upper is None or z < r.upper))
        radius = r.radii[0]+(z-r.lower)/(r.upper-r.lower)*(r.radii[1]-r.radii[0])
        return r.lower < z < r.upper and rho < radius

    def _finite_faces(self,point):
        from .regions import BlockRegion,PrismRegion,CylinderRegion
        r = self.region
        closed = [i for i in self._indices if i not in self.open_faces]
        result = []
        if type(r) is BlockRegion:
            for face in closed:
                axis,bound = (face-1)//2,r.bounds[face-1]
                nearest = tuple(bound if i == axis else max(lo,min(hi,x))
                    for i,(x,lo,hi) in enumerate(zip(point,r.bounds[::2],r.bounds[1::2])))
                result.append(_direction(tuple(x-q for x,q in zip(point,nearest))))
        elif type(r) is PrismRegion:
            delta = tuple(x-lo for x,lo in zip(point,r.bounds[::2]))
            vectors = r._cell.vectors
            for face in closed:
                axis,bound = (face-1)//2,float((face-1)%2)
                others = [i for i in range(3) if i != axis]
                best = None
                best_distance = float('inf')
                for labels in product((0.,1.,None),repeat=2):
                    active = {axis:bound,**dict(zip(others,labels))}
                    free = [i for i in others if active[i] is None]
                    fixed = tuple(fsum(a*vectors[i][j] for i,a in active.items() if a is not None) for j in range(3))
                    weights = _least_squares([vectors[i] for i in free],tuple(x-q for x,q in zip(delta,fixed)))
                    if any(not 0. <= a <= 1. for a in weights):
                        continue
                    q = tuple(fixed[j]+fsum(a*vectors[i][j] for i,a in zip(free,weights)) for j in range(3))
                    displacement = tuple(x-y for x,y in zip(delta,q))
                    distance = hypot(*displacement)
                    if distance < best_distance:
                        best_distance,best = distance,displacement
                result.append(_direction(best))
        else:
            axis = 'xyz'.index(r.axis)
            rho,radial = _direction(tuple(x-c if i != axis else 0. for i,(x,c) in enumerate(zip(point,r.center))))
            z = point[axis]
            for face in closed:
                if face in (1,2):
                    end = r.lower if face == 1 else r.upper
                    radius = r.radius if type(r) is CylinderRegion else r.radii[face-1]
                    qrad,qz = min(rho,radius),end
                elif type(r) is CylinderRegion:
                    qrad,qz = r.radius,z
                    if r.lower is not None:
                        qz = max(r.lower,qz)
                    if r.upper is not None:
                        qz = min(r.upper,qz)
                else:
                    qrad,qz = _segment((rho,z),(r.radii[0],r.lower),(r.radii[1],r.upper))
                dr,dz = rho-qrad,z-qz
                distance = hypot(dr,dz)
                normal = (None if (radial is None and dr != 0.) or distance == 0. else
                    tuple(dz/distance if i == axis else (dr*radial[i]/distance if radial is not None else 0.) for i in range(3)))
                result.append((distance,normal))
        return tuple(result)

    def contacts(self,point,*,step=0):
        point = _vector(point,'region contact point')
        if self.mode == 'reference' and self._interior(point):
            return tuple(contact for face,contact in zip(self._indices,self._inside.contacts(point)) if face not in self.open_faces)
        contacts = self._finite_faces(point)
        if self.mode == 'sum' or not contacts:
            return contacts
        return (min(contacts,key=lambda c:c[0]),)
