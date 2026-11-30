"""Native LAMMPS data-file import for point particles, spheres, ellipsoids and molecular topology."""

from dataclasses import dataclass,field
from math import isfinite,pi
from pathlib import Path
import re
import shlex
from types import MappingProxyType

from .core import Cell,State
from .cell_basis import canonical_cell,rotate,rotation_quaternion
from .rotation import multiply,quaternion


_ARITY = {'Bonds':2,'Angles':3,'Dihedrals':4,'Impropers':4,'CMAP':5}
_COEFFICIENTS = {'Pair Coeffs','PairIJ Coeffs','Bond Coeffs','Angle Coeffs','Dihedral Coeffs','Improper Coeffs',
    'BondBond Coeffs','BondAngle Coeffs','MiddleBondTorsion Coeffs','EndBondTorsion Coeffs',
    'AngleTorsion Coeffs','AngleAngleTorsion Coeffs','BondBond13 Coeffs','AngleAngle Coeffs'}
_LABEL_SECTIONS = {kind.title()+' Type Labels':kind for kind in ('atom','bond','angle','dihedral','improper')}
_COEFFICIENT_KINDS = dict.fromkeys(('Pair Coeffs','PairIJ Coeffs'),'atom')
_COEFFICIENT_KINDS.update(dict.fromkeys(('Bond Coeffs',),'bond'))
_COEFFICIENT_KINDS.update(dict.fromkeys(('Angle Coeffs','BondBond Coeffs','BondAngle Coeffs'),'angle'))
_COEFFICIENT_KINDS.update(dict.fromkeys(('Dihedral Coeffs','MiddleBondTorsion Coeffs','EndBondTorsion Coeffs',
    'AngleTorsion Coeffs','AngleAngleTorsion Coeffs','BondBond13 Coeffs'),'dihedral'))
_COEFFICIENT_KINDS.update(dict.fromkeys(('Improper Coeffs','AngleAngle Coeffs'),'improper'))
_SECTIONS = set(_ARITY) | _COEFFICIENTS | set(_LABEL_SECTIONS) | {'Atoms','Masses','Velocities','Ellipsoids'}
_STYLES = {'atomic':5,'charge':6,'molecular':6,'full':7,'bond':6,'angle':6,'sphere':7,'ellipsoid':7}


def _integer(value,minimum=1):
    if not re.fullmatch(r'[+-]?[0-9]+',value):
        raise ValueError(f'expected an integer, found {value!r}')
    result = int(value)
    if result < minimum:
        raise ValueError(f'integer must be at least {minimum}')
    return result


def _floats(values):
    result = tuple(float(value) for value in values)
    if not all(map(isfinite,result)):
        raise ValueError('data file requires finite numeric values')
    return result


def _type_number(value,kind,maps):
    if isinstance(value,str) and value in maps.get(kind,{}):
        return maps[kind][value]
    try:
        return _integer(value)
    except ValueError as exc:
        raise ValueError('unknown '+kind+' type label '+repr(value)) from exc


@dataclass(frozen=True)
class LammpsData:
    """Imported State and typed topology using original atom IDs.

    Coordinates are unwrapped, with the source origin subtracted. Coefficient
    lines remain strings until a caller explicitly selects their force style.
    """
    state: State
    topology: object
    coefficients: object
    molecule_ids: tuple
    origin: tuple
    atom_style: str
    type_labels: object = field(default_factory=lambda:MappingProxyType({}),init=False)
    source_to_native: tuple = field(default=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)),init=False)

    def run_fields(self):
        state = self.state
        result = dict(positions=[list(p) for p in state.positions],velocities=[list(v) for v in state.velocities],
                    masses=list(state.masses),types=list(state.types),charges=list(state.charges))
        if state.cell is not None:
            result.update(box=state.cell.lengths,tilts=state.cell.tilts,periodic=state.cell.periodic)
        if state.radii is not None:
            result.update(radii=list(state.radii),angular_velocities=[list(v) for v in state.angular_velocities])
        if state.semiaxes is not None:
            result.update(semiaxes=[list(a) for a in state.semiaxes],quaternions=[list(q) for q in state.quaternions],
                          angular_momenta=[list(l) for l in state.angular_momenta])
        return result

    def rows(self,kind,types=None):
        """Return zero-based particle rows and an interaction type per row."""
        index = {pid:i for i,pid in enumerate(self.state.ids)}
        if kind not in _ARITY:
            raise ValueError('unknown molecular topology kind')
        selected = None if types is None else {self.type_number('cmap' if kind=='CMAP' else kind[:-1].lower(),t) for t in types}
        return tuple(tuple(index[i] for i in row[:-1])+(row[-1],)
                     for row in self.topology.get(kind,()) if selected is None or row[-1] in selected)

    def type_number(self,kind,value):
        """Resolve a case-sensitive imported type label or positive integer."""
        if kind=='cmap':
            if type(value) is int and value>=0:return value
            raise ValueError('CMAP types must be nonnegative integers')
        if kind not in _LABEL_SECTIONS.values():
            raise ValueError('type kind must be atom, bond, angle, dihedral or improper')
        if type(value) is int and value>0:
            return value
        if isinstance(value,str):
            for number,label in self.type_labels.get(kind,{}).items():
                if label==value:return number
        raise ValueError('unknown '+kind+' type label or invalid positive integer: '+repr(value))

    def typed_coefficients(self,kind,style):
        """Convert explicitly selected LAMMPS coefficients to native units."""
        section = {'Bonds':'Bond Coeffs','Angles':'Angle Coeffs','Dihedrals':'Dihedral Coeffs',
                   'Impropers':'Improper Coeffs'}.get(kind)
        rows = self.coefficients.get(section,())
        if not rows:
            raise ValueError(f'data file has no {section or kind}')
        result = []
        for row in rows:
            label = _integer(row[0])
            if style in ('zero','zero/nocoeff'):
                values=() if style=='zero/nocoeff' else _floats(row[1:])
                if len(values)>(1 if kind in ('Bonds','Angles') else 0):raise ValueError('zero bonded coefficients contain too many reference values')
                result.append((label,*(v*pi/180 if kind=='Angles' else v for v in values)));continue
            if style=='table' and kind in ('Bonds','Angles','Dihedrals'):
                try:tokens=shlex.split(' '.join(row[1:]))
                except ValueError as exc:raise ValueError('invalid quoted bonded table filename') from exc
                if len(tokens)!=2:raise ValueError('bonded table coefficients require a filename and section')
                result.append((label,*tokens));continue
            if style=='table/cut' and kind=='Dihedrals':
                try:tokens=shlex.split(' '.join(row[1:]))
                except ValueError as exc:raise ValueError('invalid quoted bend-weighted table filename') from exc
                if len(tokens)!=6 or tokens[0]!='aat':raise ValueError('table/cut requires aat, scale, lower/upper degrees, filename and section')
                k,lower,upper=_floats(tokens[1:4]);result.append((label,k,lower*pi/180,upper*pi/180,tokens[4],tokens[5]));continue
            if style=='lepton' and kind in ('Bonds','Angles','Dihedrals'):
                try:tokens=shlex.split(' '.join(row[1:]))
                except ValueError as exc:raise ValueError('invalid quoted bonded expression') from exc
                if len(tokens)!=(1 if kind=='Dihedrals' else 2):
                    raise ValueError('Lepton coefficients require a quoted expression and reference coordinate for bonds/angles')
                if kind=='Dihedrals':result.append((label,tokens[0]))
                else:
                    reference=_floats(tokens[:1])[0]
                    result.append((label,reference*pi/180 if kind=='Angles' else reference,tokens[1]))
                continue
            if style=='cosine/buck6d' and kind=='Angles':
                values=_floats(row[1:])
                if len(values)!=3 or values[1]<=0 or not values[1].is_integer():raise ValueError('cosine/buck6d requires strength, positive integer multiplicity and phase')
                result.append((label,values[0],int(values[1]),values[2]*pi/180));continue
            if style in ('spica','sdk') and kind=='Angles':
                raw=row[1:]
                if len(raw) not in (2,3,5):raise ValueError('SPICA angles require strength, target and optional repulsive scale or legacy parameters')
                k,target=_floats(raw[:2]);scale=1.
                if len(raw)==3:scale=_floats(raw[2:])[0]
                elif len(raw)==5:
                    from .spica import POWERS
                    if raw[2] not in POWERS:raise ValueError('unknown legacy SPICA LJ kind')
                    epsilon,_=_floats(raw[3:]);scale=1. if epsilon>0 else 0.
                result.append((label,k,target*pi/180,scale));continue
            values = _floats(row[1:])
            if style in ('class2','class2xe','class2/p6'):
                if (style=='class2xe' and kind not in ('Angles','Dihedrals')) or (style=='class2/p6' and kind!='Angles'):
                    raise ValueError('Class II extension coefficient style does not match topology')
                count,angles = {'Bonds':(4,()),'Angles':(4,(0,)),
                                'Dihedrals':(6,(1,3,5)),'Impropers':(2,(1,))}[kind]
                if style=='class2/p6':count=6
                if len(values) != count:
                    raise ValueError(f'invalid Class II {kind} coefficient count')
                result.append((label,*(v*pi/180 if i in angles else v for i,v in enumerate(values))))
            elif style == 'harmonic' and kind in ('Bonds','Angles','Impropers') and len(values) == 2:
                k,target = values
                result.append((label,2*k,target if kind == 'Bonds' else target*pi/180))
            elif style == 'charmm' and kind == 'Angles' and len(values) == 4:
                k,target,kub,rub = values
                result.append((label,2*k,target*pi/180,2*kub,rub))
            elif style in ('charmm','charmmfsw') and kind == 'Dihedrals' and len(values) == 4:
                k,n,phase,weight = values
                if n != int(n) or n < 0:
                    raise ValueError('CHARMM multiplicity must be a nonnegative integer')
                result.append((label,k,int(n),phase*pi/180,weight))
            elif style == 'opls' and kind == 'Dihedrals' and len(values) == 4:
                result.append((label,tuple((k/2,n,0. if n%2 else pi) for n,k in enumerate(values,1))))
            elif style=='harmonic/restrain' and kind=='Bonds':
                if len(values)!=1:raise ValueError('initial bond restraints require a single stiffness')
                result.append((label,*values))
            elif style in ('mm3','gromos','quartic/exp') and kind=='Bonds':
                if len(values)!=(6 if style=='quartic/exp' else 2):raise ValueError('invalid polynomial bond coefficient count')
                result.append((label,*values))
            elif style=='spherical' and kind=='Dihedrals':
                if not values or values[0]!=int(values[0]) or values[0]<1 or len(values)!=1+10*int(values[0]):
                    raise ValueError('spherical dihedrals require a positive term count and ten values per term')
                terms=[]
                for start in range(1,len(values),10):
                    term=list(values[start:start+10])
                    for angle in (2,5,8):term[angle]*=pi/180
                    terms.append(tuple(term))
                result.append((label,tuple(terms)))
            elif style=='cross' and kind=='Angles':
                if len(values)!=6:raise ValueError('cross angles require three couplings, two lengths and an equilibrium angle')
                result.append((label,*values[:5],values[5]*pi/180))
            elif style in ('quartic','mm3','fourier/simple') and kind=='Angles':
                count={'quartic':4,'mm3':2,'fourier/simple':3}[style]
                if len(values)!=count:raise ValueError('invalid '+style+' angle coefficient count')
                target=0 if style=='quartic' else 1 if style=='mm3' else None
                result.append((label,*(v*pi/180 if i==target else v for i,v in enumerate(values))))
            elif style=='mwlc' and kind=='Angles':
                if len(values)!=4:raise ValueError('meltable angles require k1, k2, melting energy and temperature')
                result.append((label,*values))
            elif style=='gaussian' and kind=='Angles':
                if len(values)<5 or values[1]!=int(values[1]) or values[1]<1 or len(values)!=2+3*int(values[1]):
                    raise ValueError('Gaussian angles require temperature, positive count and amplitude/width/center triples')
                result.append((label,values[0],tuple((a,w,center*pi/180) for a,w,center in zip(values[2::3],values[3::3],values[4::3]))))
            elif style in ('cosine/squared','cosine/delta','dipole') and kind == 'Angles' and len(values) == 2:
                result.append((label,values[0],values[1]*pi/180))
            elif style == 'fourier' and kind == 'Angles' and len(values) == 4:
                result.append((label,*values))
            elif kind=='Angles' and style in ('cosine/periodic','cosine/shift','cosine/shift/exp','cosine/squared/restricted'):
                count=3 if style in ('cosine/periodic','cosine/shift/exp') else 2
                if len(values)!=count:raise ValueError('invalid '+style+' angle coefficient count')
                if style=='cosine/periodic':
                    strength,b,n=values
                    if b not in (-1.,1.) or n!=int(n) or n<1:raise ValueError('periodic angles require integer sign and positive multiplicity')
                    result.append((label,strength,int(b),int(n)))
                else:result.append((label,values[0],values[1]*pi/180,*values[2:]))
            elif style=='cvff' and kind=='Impropers' and len(values)==3:
                k,sign,n=values
                if sign not in (-1.,1.) or n!=int(n) or not 0<=n<=6:
                    raise ValueError('CVFF improper import requires sign -1/+1 and multiplicity 0 through 6')
                result.append((label,k,int(sign),int(n)))
            elif style in ('umbrella','cossq','ring') and kind=='Impropers' and len(values)==2:
                result.append((label,values[0],values[1]*pi/180))
            elif style in ('distance','sqdistharm') and kind=='Impropers' and len(values)==2:
                result.append((label,*values))
            elif style=='fourier' and kind=='Impropers' and len(values) in (4,5):
                if len(values)==5 and values[-1] not in (0.,1.):
                    raise ValueError('Fourier improper all flag must be zero or one')
                result.append((label,*values[:4],int(values[4]) if len(values)==5 else 1))
            elif style == 'fene/expand' and kind == 'Bonds' and len(values) == 5:
                result.append((label,*values))
            elif kind=='Bonds' and style in ('fene/nm','nonlinear','harmonic/shift','harmonic/shift/cut','gaussian'):
                if style=='gaussian':
                    if len(values)<2 or values[1]!=int(values[1]) or values[1]<1 or len(values)!=2+3*int(values[1]):
                        raise ValueError('Gaussian bonds require thermal energy, a positive count and that many component triples')
                    result.append((label,values[0],tuple(tuple(values[i:i+3]) for i in range(2,len(values),3))))
                else:
                    count=6 if style=='fene/nm' else 3
                    if len(values)!=count:raise ValueError('invalid '+style+' bond coefficient count')
                    result.append((label,*values))
            elif style == 'harmonic' and kind == 'Dihedrals' and len(values) == 3:
                k,sign,n = values
                if sign not in (-1.,1.) or n != int(n):
                    raise ValueError('invalid harmonic dihedral sign or multiplicity')
                result.append((label,((k,int(n),0. if sign == 1 else pi),)))
            elif kind=='Dihedrals' and style in ('multi/harmonic','nharmonic','quadratic','helix',
                    'cosine/squared/restricted','cosine/shift/exp'):
                if style=='nharmonic':
                    if not values or values[0]!=int(values[0]) or values[0]<1 or len(values)!=1+int(values[0]):
                        raise ValueError('nharmonic requires a positive count followed by that many coefficients')
                    result.append((label,*values[1:]))
                else:
                    counts={'multi/harmonic':5,'quadratic':2,'helix':3,'cosine/squared/restricted':2,'cosine/shift/exp':3}
                    if len(values)!=counts[style]:raise ValueError('invalid '+style+' dihedral coefficient count')
                    angles=(1,) if style in ('quadratic','cosine/squared/restricted','cosine/shift/exp') else ()
                    result.append((label,*(v*pi/180 if i in angles else v for i,v in enumerate(values))))
            elif style == 'fourier' and kind == 'Dihedrals' and values and values[0] == int(values[0]):
                n = int(values[0])
                if len(values) != 1+3*n:
                    raise ValueError('invalid Fourier dihedral coefficient count')
                terms = []
                for k,m,phase in zip(values[1::3],values[2::3],values[3::3]):
                    if m != int(m):
                        raise ValueError('Fourier multiplicity must be an integer')
                    terms.append((k,int(m),phase*pi/180))
                result.append((label,tuple(terms)))
            else:
                raise ValueError(f'unsupported {kind} coefficient style or row: {style}')
        return tuple(result)

    def class2_parameters(self,kind,style='class2'):
        """Main and cross coefficients for an explicitly selected Class II style."""
        if style not in ('class2','class2xe','class2/p6'):
            raise ValueError('unknown Class II coefficient style')
        result = dict(coefficients=self.typed_coefficients(kind,style))
        groups = {
            'Bonds':(),
            'Angles':(('bond_bond','BondBond',3,()),('bond_angle','BondAngle',4,())),
            'Dihedrals':(('middle_bond_torsion','MiddleBondTorsion',4,()),
                ('end_bond_torsion','EndBondTorsion',8,()),('angle_torsion','AngleTorsion',8,(6,7)),
                ('angle_angle_torsion','AngleAngleTorsion',3,(1,2)),('bond_bond13','BondBond13',3,())),
            'Impropers':(('angle_angle','AngleAngle',6,(3,4,5)),)}
        if style=='class2xe':
            groups['Angles']=(('bond_bond','BondBond',4,()),('bond_angle','BondAngle',6,()))
            groups['Dihedrals']=(('middle_bond_torsion','MiddleBondTorsion',5,()),
                ('end_bond_torsion','EndBondTorsion',10,()),('angle_torsion','AngleTorsion',8,(6,7)),
                ('angle_angle_torsion','AngleAngleTorsion',3,(1,2)),('bond_bond13','BondBond13',4,()))
        for name,section,count,angles in groups[kind]:
            rows = []
            for row in self.coefficients.get(section+' Coeffs',()):
                if len(row) != count+1:
                    raise ValueError(f'invalid Class II {section} coefficient count')
                values = _floats(row[1:])
                rows.append((_integer(row[0]),*(v*pi/180 if i in angles else v for i,v in enumerate(values))))
            if rows:
                result[name] = tuple(rows)
        return result

    def pair_coefficients(self,style,cutoff=None,*,inner=None):
        """Import LJ, CHARMM, Class II, colloid, Mie, ZBL or Gaussian rows."""
        if inner is not None and style not in ('lj/smooth','lj/mdf','lennard/mdf','buck/mdf'):
            raise ValueError('an inner cutoff applies only to smooth LJ or MDF coefficient import')
        if style in ('zero','zero/nocoeff'):
            diagonal,pairs=self.coefficients.get('Pair Coeffs',()),self.coefficients.get('PairIJ Coeffs',())
            if bool(diagonal)==bool(pairs):raise ValueError('choose one nonempty Pair Coeffs or PairIJ Coeffs section')
            result=[]
            for row in diagonal or pairs:
                offset=1 if diagonal else 2;labels=tuple(_integer(value) for value in row[:offset]);values=() if style=='zero/nocoeff' else _floats(row[offset:])
                if len(values)>1:raise ValueError('zero pair coefficients allow only an optional cutoff')
                radius=values[0] if values else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:raise ValueError('zero pair coefficient import requires a positive cutoff')
                result.append((*(labels*2 if diagonal else labels),float(radius)))
            return tuple(result)
        if style not in ('lj/cut/sphere','bondval','bondval/vec','lj/mdf','lennard/mdf','buck/mdf','lj/switch3/coulgauss/long','mm3/switch3/coulgauss/long','buck6d/coul/gauss/dsf','buck6d/coul/gauss/long','lj/cut','lj/smooth/linear','lj/charmm','lj/charmmfsw','lj/class2','colloid','yukawa/colloid','mie/cut','zbl','gauss','gauss/cut',
                'lj/expand','lj/expand/coul/long','lj/expand/sphere','lj/cubic','lj/smooth','cosine/squared',
                'lj/charmm/coul/charmm','lj/charmm/coul/charmm/implicit'):
            raise ValueError('unsupported source pair coefficient style')
        diagonal,pairs = self.coefficients.get('Pair Coeffs',()),self.coefficients.get('PairIJ Coeffs',())
        if bool(diagonal) == bool(pairs):
            raise ValueError('choose one nonempty Pair Coeffs or PairIJ Coeffs section')
        result = []
        for row in diagonal or pairs:
            offset = 1 if diagonal else 2
            labels = tuple(_integer(value) for value in row[:offset])
            if style=='cosine/squared':
                raw=row[offset:];wca=bool(raw and raw[-1]=='wca');values=_floats(raw[:-1] if wca else raw)
                if len(values) not in (2,3):raise ValueError('cosine-squared source rows require epsilon, sigma, optional cutoff and optional wca')
                radius=values[2] if len(values)==3 else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:
                    raise ValueError('supply a positive cosine-squared cutoff for coefficient import')
                result.append((*(labels*2 if diagonal else labels),*values[:2],radius,wca));continue
            values = _floats(row[offset:])
            if style=='lj/cut/sphere':
                if len(values) not in (1,2):raise ValueError('sphere LJ coefficients require epsilon and optional cutoff ratio')
                ratio=values[1] if len(values)==2 else cutoff
                if ratio is None or isinstance(ratio,bool) or not isfinite(ratio) or ratio<=0:raise ValueError('supply a positive sphere LJ cutoff ratio')
                result.append((*(labels*2 if diagonal else labels),values[0],ratio));continue
            if style in ('bondval','bondval/vec'):
                if len(values) not in (4,5):raise ValueError('bond-valence coefficients require r0, alpha, penalty, target and optional cutoff')
                radius=values[4] if len(values)==5 else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:raise ValueError('supply a positive bond-valence cutoff')
                result.append((*(labels*2 if diagonal else labels),*values[:4],radius));continue
            if style in ('lj/mdf','lennard/mdf','buck/mdf'):
                count=3 if style=='buck/mdf' else 2
                if len(values) not in (count,count+2):raise ValueError('MDF coefficients require model parameters and optional inner/outer cutoffs')
                lower,upper=values[-2:] if len(values)==count+2 else (inner,cutoff)
                if any(v is None or isinstance(v,bool) or not isfinite(v) for v in (lower,upper)) or lower<0 or upper<=0 or lower>upper:
                    raise ValueError('supply ordered nonnegative inner and positive outer MDF cutoffs')
                result.append((*(labels*2 if diagonal else labels),*values[:count],lower,upper));continue
            if style in ('lj/switch3/coulgauss/long','mm3/switch3/coulgauss/long'):
                if len(values) not in (3,4):raise ValueError('YAFF source rows require epsilon, sigma, Gaussian radius and optional cutoff')
                radius=values[3] if len(values)==4 else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:raise ValueError('supply a positive YAFF pair cutoff')
                result.append((*(labels*2 if diagonal else labels),*values[:3],radius));continue
            if style in ('buck6d/coul/gauss/dsf','buck6d/coul/gauss/long'):
                if len(values) not in (5,6):raise ValueError('MOF-FF source rows require A, decay, C, D, Gaussian width and optional cutoff')
                radius=values[5] if len(values)==6 else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:raise ValueError('supply a positive MOF-FF pair cutoff')
                result.append((*(labels*2 if diagonal else labels),*values[:5],radius));continue
            if style=='lj/smooth':
                if len(values) not in (2,4):
                    raise ValueError('smooth LJ coefficients require epsilon, sigma and optional inner/outer cutoffs')
                lower,upper = values[2:] if len(values)==4 else (inner,cutoff)
                if any(v is None or isinstance(v,bool) or not isfinite(v) or v<=0 for v in (lower,upper)) or lower>upper:
                    raise ValueError('supply positive ordered inner/outer cutoffs for smooth LJ import')
                result.append((*(labels*2 if diagonal else labels),*values[:2],lower,upper));continue
            if style=='lj/cubic':
                if len(values)!=2 or cutoff is not None:raise ValueError('cubic LJ coefficients require epsilon and sigma with no independent cutoff')
                result.append((*(labels*2 if diagonal else labels),*values));continue
            if style=='lj/expand/sphere':
                if len(values) not in (2,3):raise ValueError('sphere-expanded LJ coefficients require epsilon, sigma and optional core cutoff')
                radius=values[2] if len(values)==3 else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:
                    raise ValueError('supply a positive core cutoff for sphere-expanded LJ coefficient import')
                result.append((*(labels*2 if diagonal else labels),*values[:2],radius));continue
            if style in ('lj/expand','lj/expand/coul/long'):
                if len(values) not in (3,4):raise ValueError('expanded LJ coefficients require epsilon, sigma, shift and optional core cutoff')
                radius=values[3] if len(values)==4 else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:
                    raise ValueError('supply a positive core cutoff for expanded LJ coefficient import')
                result.append((*(labels*2 if diagonal else labels),*values[:3],radius));continue
            if style in ('gauss','gauss/cut'):
                count=2 if style=='gauss' else 3
                if len(values) not in (count,count+1):raise ValueError('invalid Gaussian coefficient count')
                radius=values[count] if len(values)>count else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:
                    raise ValueError('supply a positive cutoff for Gaussian coefficient import')
                result.append((*(labels*2 if diagonal else labels),*values[:count],radius));continue
            if style=='zbl':
                if len(values)!=2:raise ValueError('ZBL coefficients require two nuclear charges')
                result.append((*(labels*2 if diagonal else labels),*values));continue
            if style=='mie/cut':
                if len(values) not in (4,5):raise ValueError('Mie coefficients require epsilon, sigma, two powers and optional cutoff')
                radius=values[4] if len(values)==5 else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:
                    raise ValueError('supply a positive cutoff for Mie coefficient import')
                result.append((*(labels*2 if diagonal else labels),*values[:4],radius))
                continue
            if style == 'yukawa/colloid':
                if len(values) not in (1,2):
                    raise ValueError('surface screening coefficients require A and optional cutoff')
                radius = values[1] if len(values)==2 else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:
                    raise ValueError('supply a positive cutoff for surface screening coefficient import')
                result.append((*(labels*2 if diagonal else labels),values[0],radius))
                continue
            if style == 'colloid':
                if len(values) not in (4,5):
                    raise ValueError('colloid coefficients require A, sigma, two diameters and optional cutoff')
                radius = values[4] if len(values) == 5 else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius <= 0:
                    raise ValueError('supply a positive cutoff for colloid coefficient import')
                result.append((*(labels*2 if diagonal else labels),*values[:4],radius))
                continue
            if style in ('lj/charmm','lj/charmmfsw','lj/charmm/coul/charmm','lj/charmm/coul/charmm/implicit'):
                if len(values) not in (2,4):
                    raise ValueError('lj/charmm coefficients require epsilon, sigma and optional epsilon14, sigma14')
                result.append((*(labels*2 if diagonal else labels),*(values*2 if len(values) == 2 else values)))
                continue
            if len(values) not in (2,3):
                raise ValueError('lj/cut coefficients require epsilon, sigma and optional cutoff')
            epsilon,sigma = values[:2]
            radius = values[2] if len(values) == 3 else cutoff
            if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius <= 0:
                raise ValueError('supply a positive cutoff for lj/cut coefficient import')
            result.append((*(labels*2 if diagonal else labels),epsilon,sigma,radius))
        return tuple(result)

    def relres_coefficients(self,fine_inner=None,fine_outer=None,coarse_inner=None,cutoff=None):
        """Source fine/coarse LJ parameters and their four ordered cutoffs."""
        diagonal,pairs=self.coefficients.get('Pair Coeffs',()),self.coefficients.get('PairIJ Coeffs',())
        if bool(diagonal)==bool(pairs):raise ValueError('choose one nonempty Pair Coeffs or PairIJ Coeffs section')
        rows=[]
        for row in diagonal or pairs:
            width=1 if diagonal else 2;types=tuple(_integer(v) for v in row[:width]);values=_floats(row[width:])
            if len(values) not in (4,8):raise ValueError('RelRes source coefficients require four LJ values and optional four cutoffs')
            cuts=values[4:] if len(values)==8 else (fine_inner,fine_outer,coarse_inner,cutoff)
            if any(v is None or isinstance(v,bool) or not isfinite(v) or v<=0 for v in cuts) or any(a>b for a,b in zip(cuts,cuts[1:])):
                raise ValueError('supply four positive ordered RelRes cutoffs')
            rows.append((*(types*2 if diagonal else types),*values[:4],*cuts))
        return tuple(rows)

    def radial_pairs(self,style,cutoff=None,*,cutoff_mode=None,kappa=None,dielectric=None,mixing=None,scale=None,damping=None,decay_length=None,inner=None):
        """Explicit source radial coefficient rows as native mixture children."""
        names={'nm/cut':('nm',('epsilon','length','repulsive','attractive')),
            'nm/cut/split':('nm_split',('epsilon','length','repulsive','attractive')),
            'lj/gromacs':('gromacs_lj',('epsilon','sigma','inner')),
            'lj/gromacs/coul/gromacs':('gromacs_lj',('epsilon','sigma','inner')),
            'coul/slater/cut':('slater_coulomb',()),
            'momb':('momb',('depth','alpha','length','dispersion','radius')),
            'born/gauss':('born_gaussian',('amplitude','alpha','attraction','beta','center')),
            'pedone':('pedone',('depth','alpha','length','repulsion')),
            'ufm':('uhlenbeck_ford',('epsilon','sigma')),
            'harmonic/cut':('harmonic_repulsion',('stiffness',)),
            'coul/diel':('dielectric_correction',('bulk','center','width')),
            'beck':('beck',('amplitude','dispersion','core','alpha','beta')),
            'lj/pirani':('pirani',('alpha','beta','gamma','length','epsilon')),
            'wf/cut':('wang_frenkel',('epsilon','sigma','nu','mu')),
            'morse':('morse',('depth','alpha','length')),
            'morse/smooth/linear':('morse',('depth','alpha','length')),
            'buck':('buckingham',('amplitude','rho','dispersion')),
            'yukawa':('yukawa',('amplitude',)),'soft':('soft',('amplitude',)),
            'born':('born',('amplitude','rho','sigma','dispersion','repulsion')),
            'lepton':('expression_pair',('expression',)),
            'lepton/coul':('charge_expression_pair',('expression',)),
            'lepton/sphere':('sphere_expression_pair',('expression',))}
        if style not in names:
            raise ValueError('radial pair import requires a supported source radial style')
        if cutoff_mode is None:
            cutoff_mode='force_shift' if style=='morse/smooth/linear' else 'none'
        if style=='morse/smooth/linear' and cutoff_mode!='force_shift':
            raise ValueError('morse/smooth/linear import requires force_shift')
        if cutoff_mode not in ('none','energy_shift','force_shift'):
            raise ValueError('radial pair import requires a supported cutoff_mode')
        if style=='yukawa':
            from .interactions import _number
            _number(kappa,'imported Yukawa kappa',nonnegative=True)
        elif kappa is not None:
            raise ValueError('kappa is only used by imported Yukawa pairs')
        if dielectric is not None:
            from .interactions import _number
            if style not in ('lepton/coul','coul/diel','coul/slater/cut'):raise ValueError('dielectric applies only to imported charge expressions, dielectric corrections or Slater pairs')
            _number(dielectric,'imported charge-pair dielectric',positive=True)
        if any(value is not None for value in (scale,damping)):
            if style!='momb':raise ValueError('scale and damping apply only to imported MOMB pairs')
            from .interactions import _number
            for name,value in (('scale',scale),('damping',damping)):
                if value is not None:_number(value,'imported MOMB '+name,nonnegative=True)
        if decay_length is not None:
            if style!='coul/slater/cut':raise ValueError('decay_length applies only to imported Slater pairs')
            from .interactions import _number
            _number(decay_length,'imported Slater decay length',positive=True)
        if inner is not None and style not in ('lj/gromacs','lj/gromacs/coul/gromacs'):
            raise ValueError('inner applies only to GROMACS LJ radial imports')
        diagonal,pairs=self.coefficients.get('Pair Coeffs',()),self.coefficients.get('PairIJ Coeffs',())
        if bool(diagonal)==bool(pairs):
            raise ValueError('choose one nonempty Pair Coeffs or PairIJ Coeffs section')
        if mixing is not None and style not in ('ufm','harmonic/cut','coul/slater/cut','lj/gromacs','lj/gromacs/coul/gromacs'):
            raise ValueError('radial import mixing applies only to supported fluid, Slater and GROMACS pairs')
        native,fields=names[style]
        result=[]
        for row in diagonal or pairs:
            offset=1 if diagonal else 2
            labels=tuple(_integer(x) for x in row[:offset])
            if style in ('lepton','lepton/coul','lepton/sphere'):
                try:tokens=shlex.split(' '.join(row[offset:]))
                except ValueError as exc:raise ValueError('invalid quoted pair expression') from exc
                if len(tokens) not in (1,2):raise ValueError('Lepton pair coefficients require expression and optional cutoff')
                radius=_floats(tokens[1:])[0] if len(tokens)==2 else cutoff
                if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:
                    raise ValueError('supply a positive cutoff for pair expression import')
                spec=dict(style=native,expression=tokens[0],cutoff=radius,cutoff_mode=cutoff_mode)
                if dielectric is not None:spec['dielectric']=dielectric
                result.append((*(labels*2 if diagonal else labels),spec));continue
            if style in ('lj/gromacs','lj/gromacs/coul/gromacs'):
                values=_floats(row[offset:]);allowed=(2,4) if style=='lj/gromacs' else (2,)
                if len(values) not in allowed:raise ValueError('invalid source GROMACS LJ coefficient count')
                onset,radius=values[2:] if len(values)==4 else (inner,cutoff)
                if any(v is None or isinstance(v,bool) or not isfinite(v) or v<=0 for v in (onset,radius)) or onset>radius:raise ValueError('supply positive ordered GROMACS LJ inner/outer cutoffs')
                spec=dict(style='gromacs_lj',epsilon=values[0],sigma=values[1],inner=onset,cutoff=radius,cutoff_mode=cutoff_mode)
                result.append((*(labels*2 if diagonal else labels),spec));continue
            values=_floats(row[offset:])
            if len(values) not in (len(fields),len(fields)+1):
                raise ValueError('invalid '+style+' pair coefficient count')
            radius=values[-1] if len(values)>len(fields) else cutoff
            if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius<=0:
                raise ValueError('supply a positive cutoff for radial pair import')
            spec=dict(zip(fields,values[:len(fields)]),style=native,cutoff=radius,cutoff_mode=cutoff_mode)
            if style=='momb':
                if scale is not None:spec['scale']=scale
                if damping is not None:spec['damping']=damping
            if style in ('coul/diel','coul/slater/cut') and dielectric is not None:spec['dielectric']=dielectric
            if style=='coul/slater/cut' and decay_length is not None:spec['decay_length']=decay_length
            if style=='wf/cut':
                spec['nu']=_integer(row[offset+2]);spec['mu']=_integer(row[offset+3])
            if style=='yukawa':spec['kappa']=kappa
            result.append((*(labels*2 if diagonal else labels),spec))
        if style in ('lj/gromacs','lj/gromacs/coul/gromacs'):
            from .gromacs import GromacsLennardJones
            from .native import potential_spec
            rows=tuple((a,b,spec['epsilon'],spec['sigma'],spec['inner'],spec['cutoff']) for a,b,spec in result)
            table=GromacsLennardJones.mixture(rows,mixing=mixing or 'geometric',cutoff_mode=cutoff_mode)
            return tuple((a,b,potential_spec(child)) for a,b,child in table.pairs)
        if style=='coul/slater/cut':
            from .slater_coulomb import SlaterCoulomb
            from .native import potential_spec
            rows=tuple((a,b,spec['cutoff']) for a,b,spec in result)
            table=SlaterCoulomb.mixture(rows,decay_length=1. if decay_length is None else decay_length,dielectric=1. if dielectric is None else dielectric,mixing=mixing or 'geometric',cutoff_mode=cutoff_mode)
            return tuple((a,b,potential_spec(child)) for a,b,child in table.pairs)
        if style in ('ufm','harmonic/cut'):
            from .fluid_radial import UhlenbeckFord,HarmonicRepulsion
            cls=UhlenbeckFord if style=='ufm' else HarmonicRepulsion
            rows=tuple((a,b,*(spec[field] for field in fields),spec['cutoff']) for a,b,spec in result)
            from .native import potential_spec
            return tuple((a,b,potential_spec(child)) for a,b,child in cls.mixture(rows,mixing=mixing or 'geometric',cutoff_mode=cutoff_mode).pairs)
        return tuple(result)

    def gayberne_parameters(self,cutoff=None):
        """Read pair coefficients and consistent per-type relative well depths."""
        diagonal,pairs = self.coefficients.get('Pair Coeffs',()),self.coefficients.get('PairIJ Coeffs',())
        if bool(diagonal) == bool(pairs):
            raise ValueError('choose one nonempty Pair Coeffs or PairIJ Coeffs section')
        coefficients,wells = [],{}
        for row in diagonal or pairs:
            offset = 1 if diagonal else 2
            labels = tuple(_integer(v) for v in row[:offset])
            a,b = labels*2 if diagonal else labels
            values = _floats(row[offset:])
            if len(values) not in (8,9):
                raise ValueError('Gay-Berne coefficients require epsilon, sigma, six relative well depths and optional cutoff')
            radius = values[8] if len(values) == 9 else cutoff
            if radius is None or isinstance(radius,bool) or not isfinite(radius) or radius <= 0:
                raise ValueError('supply a positive cutoff for Gay-Berne coefficient import')
            coefficients.append((a,b,*values[:2],radius))
            for label,depths in ((a,values[2:5]),(b,values[5:8])):
                if not any(depths):
                    continue
                if min(depths) <= 0 or (label in wells and wells[label] != depths):
                    raise ValueError('Gay-Berne relative well depths must be positive and consistent for each type')
                wells[label] = depths
        return dict(coefficients=tuple(coefficients),well_depths=tuple((label,*depths) for label,depths in sorted(wells.items())))


def read_lammps_data(path,*,atom_style=None,periodic=(True,True,True),mass_by_type=()):
    """Read point-particle, molecular, sphere or finite-size ellipsoid data.

    Boundary flags and units are external to the file and must match the
    intended simulation. Unknown sections/fields are rejected. Masses may be
    supplied as (type,mass) overrides when absent from the file.
    """
    try:
        return _read(Path(path),atom_style,periodic,mass_by_type)
    except (TypeError,ValueError,OverflowError,IndexError) as exc:
        raise ValueError(f'{path}: {exc}') from exc


def _read(path,atom_style,periodic,mass_by_type):
    sections,comments,header = {},{},{}
    section = None
    lines = path.read_text(encoding='ascii').splitlines()
    if not lines:
        raise ValueError('empty LAMMPS data file')
    for line_number,raw in enumerate(lines[1:],2):
        # Atom, mass, topology and label rows terminate a comment only at
        # a token beginning with '#'. Internal hash/quote characters are
        # literal label characters. Coefficient/header readers instead
        # retain the source's unconditional hash-comment convention.
        if section is not None and section not in _COEFFICIENTS:
            match=re.search(r'(?<!\S)#',raw)
            body,comment=(raw[:match.start()],raw[match.end():]) if match else (raw,'')
        else:
            body,_,comment=raw.partition('#')
        body = body.strip()
        if not body:
            continue
        if body in _SECTIONS:
            if body in sections:
                raise ValueError(f'duplicate {body} section')
            if body in _LABEL_SECTIONS:
                kind=_LABEL_SECTIONS[body]
                uses='Atoms' if kind=='atom' else kind.title()+'s'
                if uses in sections or any(name in sections for name in _COEFFICIENTS|{'Masses'}):
                    raise ValueError('Type Labels must precede their type rows and every mass/coefficient section')
            section = body
            sections[body] = []
            comments[body] = comment.strip().split()
        elif re.match(r'[A-Za-z]',body) and section not in _COEFFICIENTS|{'Masses'}:
            raise ValueError(f'unsupported data section at line {line_number}: {body}')
        elif section is not None:
            sections[section].append(tuple(body.split()))
        else:
            fields = body.split()
            if len(fields) < 2:
                raise ValueError(f'invalid data header at line {line_number}')
            if fields[-2:] in (['xlo','xhi'],['ylo','yhi'],['zlo','zhi']):
                name,values = ' '.join(fields[-2:]),_floats(fields[:-2])
                if len(values) != 2:
                    raise ValueError('cell bounds require two values')
            elif fields[-3:] == ['xy','xz','yz']:
                name,values = 'tilts',_floats(fields[:-3])
                if len(values) != 3:
                    raise ValueError('cell tilts require three values')
            elif fields[-1] in ('avec','bvec','cvec') or fields[-2:] == ['abc','origin']:
                name = fields[-1] if fields[-1] != 'origin' else 'abc origin'
                values = _floats(fields[:-1] if name != 'abc origin' else fields[:-2])
                if len(values) != 3:
                    raise ValueError('general cell vectors and origin require three values')
            elif ' '.join(fields[1:]) in ('atoms','bonds','angles','dihedrals','impropers','ellipsoids','crossterms','cmap crossterms',
                    'atom types','bond types','angle types','dihedral types','improper types'):
                name,values = ' '.join(fields[1:]),_integer(fields[0],0)
                if name=='cmap crossterms':name='crossterms'
            else:
                raise ValueError(f'unsupported data header at line {line_number}: {body}')
            if name in header:
                raise ValueError(f'duplicate data header {name}')
            header[name] = values
    labels,maps={},{}
    for name,kind in _LABEL_SECTIONS.items():
        if name not in sections:
            continue
        expected=header.get(kind+' types',0)
        table,reverse={},{}
        for row in sections[name]:
            if len(row)!=2:
                raise ValueError('Type Labels rows require a numeric type and one label')
            number=_integer(row[0]);label=row[1]
            if label[0].isdigit() or label[0] in '#*' or any(ord(c)<33 or ord(c)>126 for c in label):
                raise ValueError('invalid '+kind+' type label '+repr(label))
            if number>expected or number in table or label in reverse:
                raise ValueError('Type Labels require distinct declared types and unique labels within each kind')
            table[number]=label;reverse[label]=number
        if not expected or set(table)!=set(range(1,expected+1)):
            raise ValueError(kind+' Type Labels map must contain every declared type')
        labels[kind]=MappingProxyType(dict(sorted(table.items())));maps[kind]=reverse
    bounds = [header.get(f'{a}lo {a}hi') for a in 'xyz']
    general = any(name in header for name in ('avec','bvec','cvec','abc origin'))
    if (not general and any(b is None for b in bounds)) or header.get('atoms',0) < 1 or header.get('atom types',0) < 1:
        raise ValueError('data file requires atoms, atom types and all three cell bounds')
    rotation = None
    if general:
        if any(b is not None for b in bounds) or 'tilts' in header:
            raise ValueError('choose general cell vectors or restricted cell bounds/tilts')
        cell,rotation = canonical_cell(tuple(header.get(name,default) for name,default in
            zip(('avec','bvec','cvec'),((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)))),periodic)
        origin = header.get('abc origin',(0.,0.,0.))
    else:
        origin = tuple(b[0] for b in bounds)
        cell = Cell([b[1]-b[0] for b in bounds],header.get('tilts',(0,0,0)),periodic)
    comment_style = comments.get('Atoms',[])
    if atom_style is None:
        atom_style = comment_style[0] if comment_style else None
    elif comment_style and atom_style != comment_style[0]:
        raise ValueError('atom_style conflicts with the Atoms section comment')
    if atom_style not in _STYLES:
        raise ValueError('select supported atom_style: atomic, charge, molecular, full, bond, angle, sphere or ellipsoid')
    expected = _STYLES[atom_style]
    atoms = {}
    radii,particle_masses = {},{}
    densities,ellipsoid_flags = {},{}
    image_sizes = set()
    for row in sections.get('Atoms',[]):
        if len(row) not in (expected,expected+3):
            raise ValueError(f'invalid {atom_style} atom row length')
        image_sizes.add(len(row)-expected)
        pid = _integer(row[0])
        if pid in atoms:
            raise ValueError('duplicate atom ID')
        molecular = atom_style in ('full','molecular','bond','angle')
        molecule = _integer(row[1],0) if molecular else 0
        label = _type_number(row[2] if molecular else row[1],'atom',maps)
        if label > header['atom types']:
            raise ValueError('atom type exceeds declared type count')
        charged = atom_style in ('full','charge')
        charge = _floats([row[3] if molecular else row[2]])[0] if charged else 0.
        if atom_style == 'sphere':
            diameter,density = _floats(row[2:4])
            if diameter <= 0 or density <= 0:
                raise ValueError('sphere diameter and density must be positive')
            radii[pid] = diameter/2
            particle_masses[pid] = density*pi*diameter**3/6
        if atom_style == 'ellipsoid':
            flag = _integer(row[2],0)
            if flag not in (0,1):
                raise ValueError('ellipsoidflag must be zero for a point or one for a finite-size particle')
            ellipsoid_flags[pid] = flag
            density = _floats([row[3]])[0]
            if density <= 0:
                raise ValueError('ellipsoid density must be positive')
            densities[pid] = density
            if not flag:
                particle_masses[pid] = density
        x = _floats(row[expected-3:expected])
        images = tuple(_integer(v,-2**63) for v in row[expected:]) if len(row) > expected else (0,0,0)
        if any(image and not p for image,p in zip(images,cell.periodic)):
            raise ValueError('nonperiodic directions cannot have nonzero image flags')
        shift = cell.cartesian(images)
        relative = tuple(a-o for a,o in zip(x,origin))
        if rotation is not None:
            relative = rotate(rotation,relative)
        atoms[pid] = (label,charge,tuple(a+b for a,b in zip(relative,shift)),molecule)
    if len(atoms) != header['atoms'] or len(image_sizes) > 1:
        raise ValueError('atom count or image-flag columns do not match the data header')
    semiaxes,orientations = {},{}
    if 'Ellipsoids' in sections and atom_style != 'ellipsoid':
        raise ValueError('Ellipsoids section requires atom_style ellipsoid')
    for row in sections.get('Ellipsoids',()):
        if atom_style != 'ellipsoid' or len(row) != 8:
            raise ValueError('Ellipsoids rows require atom ID, three diameters and four quaternion components')
        pid = _integer(row[0])
        if pid not in atoms or pid in semiaxes or not ellipsoid_flags[pid]:
            raise ValueError('unknown or duplicate ellipsoid atom ID')
        values = _floats(row[1:])
        a,b,c = (v/2 for v in values[:3])
        if min(a,b,c) <= 0:
            raise ValueError('ellipsoid diameters must be positive')
        orientation = values[3:]
        if rotation is not None:
            orientation = multiply(rotation_quaternion(rotation),quaternion(orientation))
        semiaxes[pid],orientations[pid] = (a,b,c),orientation
        particle_masses[pid] = densities[pid]*(4*pi/3)*a*b*c
    if atom_style == 'ellipsoid' and (header.get('ellipsoids',0) != sum(ellipsoid_flags.values()) or len(semiaxes) != sum(ellipsoid_flags.values())):
        raise ValueError('ellipsoid header and shape section must contain every finite-size particle')
    if atom_style == 'ellipsoid':
        for pid,flag in ellipsoid_flags.items():
            if not flag:
                semiaxes[pid],orientations[pid] = (0.,0.,0.),(1.,0.,0.,0.)
    if atom_style != 'ellipsoid' and header.get('ellipsoids',0):
        raise ValueError('ellipsoid counts require atom_style ellipsoid')
    masses = {}
    for row in sections.get('Masses',[]):
        if len(row) != 2:
            raise ValueError('Masses rows require a type and mass')
        label = _type_number(row[0],'atom',maps)
        if label in masses or label > header['atom types']:
            raise ValueError('duplicate or unknown mass type')
        masses[label] = _floats(row[1:])[0]
    overrides = {}
    for label,mass in mass_by_type:
        if isinstance(label,str):label=_type_number(label,'atom',maps)
        if type(label) is not int or not 1 <= label <= header['atom types'] or label in overrides:
            raise ValueError('mass overrides require distinct declared integer types')
        if isinstance(mass,bool) or not isfinite(mass) or mass <= 0:
            raise ValueError('mass overrides must be finite and positive')
        overrides[label] = mass
    masses.update(overrides)
    if atom_style in ('sphere','ellipsoid') and sections.get('Masses'):
        raise ValueError('sphere and ellipsoid data uses per-particle shape and density rather than a Masses section')
    if (atom_style not in ('sphere','ellipsoid') and any(row[0] not in masses for row in atoms.values())) or any(m <= 0 for m in masses.values()):
        raise ValueError('supply positive Masses or mass_by_type for every used atom type')
    velocities = {}
    angular = {}
    for row in sections.get('Velocities',[]):
        if len(row) != (7 if atom_style in ('sphere','ellipsoid') else 4):
            raise ValueError('velocity rows require ID, three velocities and three spin components for extended particles')
        pid = _integer(row[0])
        if pid not in atoms or pid in velocities:
            raise ValueError('unknown or duplicate velocity atom ID')
        values = _floats(row[1:])
        velocities[pid] = rotate(rotation,values[:3]) if rotation is not None else values[:3]
        if atom_style in ('sphere','ellipsoid'):
            angular[pid] = rotate(rotation,values[3:]) if rotation is not None else values[3:]
    if 'Velocities' in sections and len(velocities) != len(atoms):
        raise ValueError('Velocities section must contain every atom')
    topology = {}
    for kind,arity in _ARITY.items():
        if kind=='CMAP' and kind not in sections and 'crossterms' not in header:continue
        rows,seen = [],set()
        for row in sections.get(kind,[]):
            if len(row) != arity+2:
                raise ValueError(f'invalid {kind} row length')
            number=_integer(row[0]);label=_integer(row[1],0) if kind=='CMAP' else _type_number(row[1],kind[:-1].lower(),maps)
            ids=tuple(map(_integer,row[2:]))
            if number in seen or any(pid not in atoms for pid in ids) or len(set(ids)) != len(ids):
                raise ValueError(f'duplicate ID, unknown atom, or repeated atom in {kind}')
            if kind!='CMAP' and label > header.get(kind[:-1].lower()+' types',0):
                raise ValueError(f'{kind} type exceeds declared count')
            seen.add(number)
            rows.append((*ids,label))
        if len(rows) != header.get('crossterms' if kind=='CMAP' else kind.lower(),0):
            raise ValueError(f'{kind} count does not match the data header')
        topology[kind] = tuple(rows)
    if atom_style in ('atomic','charge','sphere','ellipsoid') and any(topology.values()):
        raise ValueError('molecular topology requires a molecular atom style')
    coefficients = {}
    for name in _COEFFICIENTS:
        if name not in sections:continue
        kind=_COEFFICIENT_KINDS[name];width=2 if name=='PairIJ Coeffs' else 1
        converted=[]
        for row in sections[name]:
            if len(row)<width or (len(row)==width and name not in ('Pair Coeffs','PairIJ Coeffs','Bond Coeffs','Angle Coeffs','Dihedral Coeffs','Improper Coeffs')):raise ValueError('coefficient rows require type fields and coefficient values')
            numbers=tuple(_type_number(v,kind,maps) for v in row[:width])
            if any(n>header.get(kind+' types',0) for n in numbers):
                raise ValueError('coefficient type exceeds declared '+kind+' type count')
            converted.append(tuple(map(str,numbers))+row[width:])
        coefficients[name]=tuple(converted)
    ids = tuple(sorted(atoms))
    state = State(ids,[(overrides.get(atoms[i][0],particle_masses[i]) if atom_style in ('sphere','ellipsoid') else masses[atoms[i][0]])
                      for i in ids],[atoms[i][2] for i in ids],
                  [velocities.get(i,(0,0,0)) for i in ids],cell,
                  types=[atoms[i][0] for i in ids],charges=[atoms[i][1] for i in ids],
                  radii=[radii[i] for i in ids] if atom_style == 'sphere' else None,
                  angular_velocities=[angular.get(i,(0.,0.,0.)) for i in ids] if atom_style == 'sphere' else None,
                  semiaxes=[semiaxes[i] for i in ids] if atom_style == 'ellipsoid' else None,
                  quaternions=[orientations[i] for i in ids] if atom_style == 'ellipsoid' else None,
                  angular_momenta=[angular.get(i,(0.,0.,0.)) for i in ids] if atom_style == 'ellipsoid' else None)
    imported = LammpsData(state,MappingProxyType(topology),MappingProxyType(coefficients),
                         tuple(atoms[i][3] for i in ids),origin,atom_style)
    object.__setattr__(imported,'type_labels',MappingProxyType(labels))
    if rotation is not None:
        object.__setattr__(imported,'source_to_native',rotation)
    return imported
