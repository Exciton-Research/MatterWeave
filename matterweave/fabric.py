"""Contact, branch and force fabric tensors from explicit physical contact samples."""

from dataclasses import dataclass
from math import frexp,fsum,hypot,isfinite,ldexp
from numbers import Real

from .contact_analysis import _settings,_cutoff_definition
from .core import vector
from .interactions import _number
from .structure import _edges,_group,_types,_positive_integer


_AXES=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))
_ATTRIBUTES=('contact','branch','force/normal','force/tangential')


def _unit(branch):
    scale=max(map(abs,branch))
    if not scale:raise ValueError('fabric contact direction is undefined at overlap')
    scaled=tuple(v/scale for v in branch);length=hypot(*scaled)
    return tuple(v/length for v in scaled),(scale,length)


def _attributes(attributes):
    try:attributes=(attributes,) if isinstance(attributes,str) else tuple(attributes)
    except TypeError as exc:raise ValueError('fabric requires requested tensor attributes') from exc
    if not attributes or any(name not in _ATTRIBUTES for name in attributes):raise ValueError('fabric attributes must be contact, branch, force/normal or force/tangential')
    return attributes


def _forces(values,count,name,nonnegative=False):
    if values is None:return None
    result=[]
    for value in values:
        if len(result)>=count:raise ValueError('fabric force count does not match its contacts')
        _number(value,name,nonnegative=nonnegative);result.append(float(value))
    if len(result)!=count:raise ValueError('fabric force count does not match its contacts')
    return tuple(result)


def _weighted_tensor(directions,numerators,denominators):
    coefficients=[]
    for factors,denominator in zip(numerators,denominators):
        mantissa,exponent=1.,0
        for factor in factors:
            part,power=frexp(factor);mantissa*=part;exponent+=power;mantissa,power=frexp(mantissa);exponent+=power
        part,power=frexp(denominator);mantissa/=part;exponent-=power;mantissa,power=frexp(mantissa);coefficients.append((mantissa,exponent+power))
    exponent=max((power for value,power in coefficients if value),default=0);weights=tuple(ldexp(value,power-exponent) if value else 0. for value,power in coefficients);tensor=tuple(fsum((weight*row[a])*row[b] for weight,row in zip(weights,directions)) for a,b in _AXES);scale=max(map(abs,tensor))
    if not scale:return (0.,)*6,0
    mantissa,power=frexp(scale)
    return tuple(ldexp(v,-power) for v in tensor),exponent+power


def _divide(value,denominator,coefficient,exponent=0):
    if not value:return 0.
    first,p1=frexp(value);second,p2=frexp(denominator)
    try:result=ldexp(coefficient*first/second,exponent+p1-p2)
    except OverflowError as exc:raise ValueError('fabric tensor is not representable') from exc
    if not isfinite(result):raise ValueError('fabric tensor is not finite')
    return result


def _deviator(tensor,denominator,coefficient,exponent=0):
    if not denominator:raise ValueError('fabric normalization has zero weighted trace')
    trace=fsum(tensor[:3]);mean=trace/3
    return tuple(_divide(fsum((value,-mean)) if k<3 else value,denominator,coefficient,exponent) for k,value in enumerate(tensor))


@dataclass(frozen=True)
class FabricTensors:
    """Requested dimensionless symmetric tensors and directional denominators."""
    count: int
    attributes: tuple
    tensors: tuple
    contact_tensor: tuple
    denominators: tuple

    @property
    def vector(self):
        return tuple(value for tensor in self.tensors for value in tensor)


def fabric_tensors(branches,*,attributes=('contact','branch'),normal_forces=None,
                   tangential_forces=None,max_contacts=1000000):
    """Normalized source fabric tensors from branch vectors and force samples.

    Normal forces are signed scalars along each branch; tangential inputs
    are nonnegative magnitudes. Output component order is xx,yy,zz,xy,xz,yz.
    No contact geometry or force model is inferred from these data arrays.
    """
    attributes=_attributes(attributes);max_contacts=_positive_integer(max_contacts,'max_contacts');directions=[];radii=[]
    for branch in branches:
        if len(directions)>=max_contacts:raise ValueError('fabric contacts exceed max_contacts')
        direction,factors=_unit(tuple(map(float,vector(branch))));directions.append(direction);radii.append(factors)
    count=len(directions);normal=_forces(normal_forces,count,'fabric normal force');tangent=_forces(tangential_forces,count,'fabric tangential magnitude',True)
    if not count:return FabricTensors(0,attributes,((0.,)*6,)*len(attributes),(0.,)*6,())
    phi=tuple(fsum(row[a]*row[b] for row in directions)/count for a,b in _AXES);trace=fsum(phi[:3]);contact=tuple(fsum((7.5*value,-2.5*trace)) if k<3 else 7.5*value for k,value in enumerate(phi));results={'contact':contact};denominators=()
    if any(name!='contact' for name in attributes):
        denominators=tuple(fsum((1.,*(contact[k]*row[a]*row[b]*(1 if a==b else 2) for k,(a,b) in enumerate(_AXES)))) for row in directions)
        if any(not isfinite(value) or not value for value in denominators):raise ValueError('fabric directional denominator is zero or not finite')
    if 'branch' in attributes:
        tensor,exponent=_weighted_tensor(directions,radii,denominators);results['branch']=_deviator(tensor,fsum(tensor[:3]),7.5)
    if 'force/normal' in attributes or 'force/tangential' in attributes:
        if normal is None:raise ValueError('force fabric requires a normal-force sample per contact')
        tensor,normal_exponent=_weighted_tensor(directions,((value,) for value in normal),denominators);normal_trace=fsum(tensor[:3])
        if not normal_trace:raise ValueError('force fabric normalization has zero weighted normal force')
        if 'force/normal' in attributes:results['force/normal']=_deviator(tensor,normal_trace,7.5)
        if 'force/tangential' in attributes:
            if tangent is None:raise ValueError('tangential fabric requires a tangential magnitude per contact')
            tensor,tangent_exponent=_weighted_tensor(directions,((value,) for value in tangent),denominators);results['force/tangential']=_deviator(tensor,normal_trace,5.,tangent_exponent-normal_exponent)
    return FabricTensors(count,attributes,tuple(results[name] for name in attributes),contact,denominators)


@dataclass(frozen=True)
class FabricContact:
    """One physical pair, including the translation of its second owner."""
    ids: tuple
    indices: tuple
    types: tuple
    displacement: tuple
    distance: float
    shift: tuple
    normal: tuple

    def components(self,force):
        force=tuple(map(float,vector(force)));normal=fsum(a*b for a,b in zip(force,self.normal));tangent=hypot(*(v-normal*n for v,n in zip(force,self.normal)))
        if not isfinite(normal) or not isfinite(tangent):raise ValueError('fabric force components are not representable')
        return normal,tangent


@dataclass(frozen=True)
class FabricAnalysis:
    """Measured contacts, sampled forces and their fabric tensors."""
    contacts: tuple
    fabric: FabricTensors
    normal_forces: object = None
    tangential_forces: object = None

    @property
    def count(self):return self.fabric.count

    @property
    def vector(self):return self.fabric.vector


def _selection_types(state,selection):
    if not isinstance(selection,str) or ',' not in selection:return _types(state,selection)
    result=set()
    for token in selection.split(','):
        if not token:raise ValueError('fabric type ranges must not contain empty entries')
        result.update(_types(state,int(token) if token.isdigit() else token))
    return frozenset(result)


def contact_fabric(state,*,cutoff=None,type_cutoffs=None,ids=None,type_pairs=None,
                   attributes=('contact','branch'),force_provider=None,images=False,
                   special_bonds=None,search='auto',max_images=100000,max_pairs=1000000,
                   max_contacts=1000000,max_terms=1000000):
    """Fabric of selected strict radius/uniform/typed contact pairs.

    type_pairs is a union of symmetric type-selection pairs. A force
    provider receives a FabricContact and returns a signed normal force,
    or (normal force,tangential magnitude). Geometry-only attributes never
    invoke it. Forces are sampled without advancing contact memory.
    """
    attributes=_attributes(attributes);_settings(state,images,special_bonds,search,max_images,max_pairs);max_contacts=_positive_integer(max_contacts,'max_contacts');max_terms=_positive_integer(max_terms,'max_terms');selected=_group(state,ids);indices=tuple(i for i,pid in enumerate(state.ids) if pid in selected);bound,table=_cutoff_definition(state,cutoff,type_cutoffs,indices)
    if force_provider is not None and not callable(force_provider):raise ValueError('fabric force provider must be callable')
    pairs=((None,None),) if type_pairs is None else tuple(type_pairs);selections=[]
    for pair in pairs:
        if len(pair)!=2:raise ValueError('fabric type filters require two selections')
        selections.append(tuple(_selection_types(state,value) for value in pair))
    contacts=[];work=0
    for i,j,delta,length in _edges(state,bound,images,special_bonds,search,max_images,max_pairs) if bound else ():
        if state.ids[i] not in selected or state.ids[j] not in selected:continue
        distance=table[tuple(sorted((state.types[i],state.types[j])))] if table is not None else bound if cutoff is not None else state.radii[i]+state.radii[j]
        if length>=distance:continue
        included=False
        for first,second in selections:
            work+=1
            if work>max_terms:raise ValueError('fabric type filtering exceeds max_terms')
            if state.types[i] in first and state.types[j] in second or state.types[i] in second and state.types[j] in first:included=True;break
        if not included:continue
        if len(contacts)>=max_contacts:raise ValueError('fabric contacts exceed max_contacts')
        direction,factors=_unit(delta);shift=(0,0,0)
        if state.cell:
            image=state.cell.fractional(tuple(a-b-d for a,b,d in zip(state.positions[i],state.positions[j],delta)));shift=tuple(int(round(value)) if periodic else 0 for value,periodic in zip(image,state.cell.periodic))
        contacts.append(FabricContact((state.ids[i],state.ids[j]),(i,j),(state.types[i],state.types[j]),tuple(delta),length,shift,direction))
    normal=tangent=None
    if any(name.startswith('force/') for name in attributes) and contacts:
        if force_provider is None:raise ValueError('force fabric requires a force provider')
        normal=[];tangent=[]
        for contact in contacts:
            value=force_provider(contact)
            if isinstance(value,Real):first,second=value,0.
            else:
                if len(value)!=2:raise ValueError('fabric force provider must return a normal force or two components')
                first,second=value
            _number(first,'fabric normal force');_number(second,'fabric tangential magnitude',nonnegative=True);normal.append(float(first));tangent.append(float(second))
        normal=tuple(normal);tangent=tuple(tangent)
    result=fabric_tensors((row.displacement for row in contacts),attributes=attributes,normal_forces=normal,tangential_forces=tangent,max_contacts=max_contacts)
    return FabricAnalysis(tuple(contacts),result,normal,tangent)
