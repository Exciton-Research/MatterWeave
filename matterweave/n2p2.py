"""Import short-range n2p2 descriptors, scaling and dense connection files."""

from itertools import combinations_with_replacement,product
from math import isfinite
from pathlib import Path

from .core import particle_type
from .interactions import _number


_ELEMENTS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn '
             'Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce '
             'Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At '
             'Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn '
             'Nh Fl Mc Lv Ts Og').split()
_ATOMIC_NUMBER = {name:i for i,name in enumerate(_ELEMENTS,1)}
_ACTIVATIONS = dict(l='linear',t='tanh',s='sigmoid',p='softplus',r='relu',g='gaussian',
                    c='cosine',S='reverse_sigmoid',e='negative_exp',h='square')
_CUTOFFS = ('hard','cosine','tanh','tanh_normalized','exponential','poly1','poly2','poly3','poly4')


def _lines(path):
    return [line.split('#',1)[0].split() for line in Path(path).read_text().splitlines()
            if line.split('#',1)[0].strip()]


def _float(token):
    result = float(token)
    if not isfinite(result):
        raise ValueError('n2p2 coefficients and statistics must be finite')
    return result


def _int(token,minimum=0):
    result = int(token)
    if result < minimum:
        raise ValueError('n2p2 count or index is below its permitted range')
    return result


def _sort_key(row):
    if row[0] == 12:
        kind,eta,shift,cutoff = row
        return (kind,cutoff,eta,shift)
    if row[0] == 13:
        kind,eta,shift,lam,zeta,cutoff = row
        return (kind,cutoff,eta,shift,zeta,lam)
    if row[0] in (23,24,25):
        kind,left,right,*rest = row
        return (kind,rest[-1],right,left,*rest[:-1])
    if row[0] == 20:
        kind,element,left,right,subtype = row
        return (kind,subtype,_ATOMIC_NUMBER[element],right,left)
    if row[0] in (21,22):
        kind,a,b,left,right,al,ar,subtype = row
        return (kind,subtype,_ATOMIC_NUMBER[a],_ATOMIC_NUMBER[b],right,left,al,ar)
    if row[0] == 2:
        _,element,eta,shift,cutoff = row
        return (2,cutoff,eta,shift,_ATOMIC_NUMBER[element])
    kind,a,b,eta,lam,zeta,cutoff,shift = row
    return (kind,cutoff,eta,shift,zeta,lam,_ATOMIC_NUMBER[a],_ATOMIC_NUMBER[b])


def _unweighted(row,aliases,length):
    if row[0] == 20:
        kind,element,left,right,subtype = row
        return tuple((kind,t,left/length,right/length,subtype) for t in aliases.get(element,()))
    if row[0] in (21,22):
        kind,a,b,left,right,al,ar,subtype = row
        return tuple(sorted({(kind,*sorted((i,j)),left/length,right/length,al,ar,subtype)
                             for i,j in product(aliases.get(a,()),aliases.get(b,()))}))
    if row[0] == 2:
        _,element,eta,shift,cutoff = row
        return tuple((2,t,eta*length*length,shift/length,cutoff/length) for t in aliases.get(element,()))
    kind,a,b,eta,lam,zeta,cutoff,shift = row
    return tuple(sorted({(kind,*sorted((i,j)),eta*length*length,lam,zeta,cutoff/length,shift/length)
                         for i,j in product(aliases.get(a,()),aliases.get(b,()))}))


def _expand(row,aliases,length):
    kind = row[0]
    elements = sorted(aliases,key=_ATOMIC_NUMBER.__getitem__)
    if kind in (12,23):
        # Weighted symmetry functions are exact linear combinations of the
        # resolved-species features. Fold atomic numbers into layer one.
        specs = [((2,e,*row[1:]) if kind == 12 else (20,e,*row[1:]),_ATOMIC_NUMBER[e])
                 for e in elements]
    elif kind in (13,24,25):
        specs = []
        for a,b in combinations_with_replacement(elements,2):
            if kind == 13:
                _,eta,shift,lam,zeta,cutoff = row
                spec = (3,a,b,eta,lam,zeta,cutoff,shift)
            else:
                spec = (21 if kind == 24 else 22,a,b,*row[1:])
            specs.append((spec,_ATOMIC_NUMBER[a]*_ATOMIC_NUMBER[b]))
    else:
        specs = [(row,1.)]
    return tuple((descriptor,coefficient) for spec,coefficient in specs
                 for descriptor in _unweighted(spec,aliases,length))


def _weights(path,widths):
    rows = _lines(path)
    expected = sum(widths[i]*(widths[i-1]+1) for i in range(1,len(widths)))
    if len(rows) != expected:
        raise ValueError('n2p2 connection count does not match the network topology')
    cursor,layers = 0,[]

    def read(metadata):
        nonlocal cursor
        row = rows[cursor]
        cursor += 1
        if len(row) != 1:
            if tuple(row[1:2])+tuple(_int(v) for v in row[2:]) != (metadata[0],cursor,*metadata[1:]):
                raise ValueError('n2p2 connection metadata is inconsistent or out of order')
        return _float(row[0])

    for level in range(1,len(widths)):
        weights = [[0.]*widths[level-1] for _ in range(widths[level])]
        for i in range(widths[level-1]):
            for j in range(widths[level]):
                weights[j][i] = read(('a',level-1,i+1,level,j+1))
        biases = [read(('b',level,j+1)) for j in range(widths[level])]
        layers.append((weights,biases))
    return layers


def read_n2p2(path,*,type_elements=(),cflength=1.,cfenergy=1.):
    """Return native constructor fields with scaling folded into layer one."""
    for v,name in ((cflength,'cflength'),(cfenergy,'cfenergy')):
        _number(v,name,positive=True)
    path = Path(path)
    settings_path = path/'input.nn' if path.is_dir() else path
    directory = settings_path.parent
    settings = {}
    for row in _lines(settings_path):
        settings.setdefault(row[0],[]).append(row[1:])

    def one(name,default=None):
        rows = settings.get(name)
        if rows is None:
            if default is None:
                raise ValueError('n2p2 settings are missing '+name)
            return default
        if len(rows) != 1:
            raise ValueError('n2p2 settings repeat '+name)
        return rows[0]

    model_type = one('nnp_type',['0'])
    if len(model_type) != 1 or _int(model_type[0]) != 0:
        raise ValueError('n2p2 import supports short-range nnp_type 0, without charge networks')
    elements = one('elements')
    if len(set(elements)) != len(elements) or any(e not in _ATOMIC_NUMBER for e in elements):
        raise ValueError('n2p2 elements must be distinct standard element symbols')
    if len(one('number_of_elements')) != 1 or _int(one('number_of_elements')[0],1) != len(elements):
        raise ValueError('n2p2 element count does not match its element list')
    elements = sorted(elements,key=_ATOMIC_NUMBER.__getitem__)
    mapping = {}
    rows = type_elements.items() if isinstance(type_elements,dict) else type_elements
    for label,element in rows:
        label = particle_type(label)
        if label in mapping or (element is not None and element not in elements):
            raise ValueError('duplicate n2p2 type mapping or unknown element')
        mapping[label] = element
    if not mapping:
        mapping = dict(enumerate(elements,1))
    aliases = {e:tuple(sorted(t for t,s in mapping.items() if s == e)) for e in elements}
    if not any(aliases.values()):
        raise ValueError('n2p2 mapping must include an active element')
    cutoff = one('cutoff_type')
    if len(cutoff) not in (1,2) or not 0 <= _int(cutoff[0]) <= 8:
        raise ValueError('n2p2 cutoff type must be 0 through 8 with optional alpha')
    cutoff_function = _CUTOFFS[int(cutoff[0])]
    cutoff_alpha = _float(cutoff[1]) if len(cutoff) == 2 else 0.
    functions = {e:[] for e in elements}
    for row in settings.get('symfunction_short',()):
        if len(row) < 2 or row[0] not in functions:
            raise ValueError('n2p2 symmetry function has an unknown central element')
        central,kind = row[0],_int(row[1])
        if kind == 2 and len(row) == 6:
            if row[2] not in functions:
                raise ValueError('n2p2 radial function has an unknown neighbor element')
            spec = (2,row[2],*map(_float,row[3:]))
        elif kind in (3,9) and len(row) in (8,9):
            if row[2] not in functions or row[3] not in functions:
                raise ValueError('n2p2 angular function has an unknown neighbor element')
            a,b = sorted(row[2:4],key=_ATOMIC_NUMBER.__getitem__)
            eta,lam,zeta,radius = map(_float,row[4:8])
            shift = _float(row[8]) if len(row) == 9 else 0.
            spec = (kind,a,b,eta,lam,zeta,radius,shift)
        elif kind == 20 and len(row) == 6:
            if row[2] not in functions:
                raise ValueError('n2p2 compact function has an unknown neighbor element')
            spec = (kind,row[2],*map(_float,row[3:5]),row[5])
        elif kind in (21,22) and len(row) == 9:
            if row[2] not in functions or row[3] not in functions:
                raise ValueError('n2p2 compact function has an unknown neighbor element')
            a,b = sorted(row[2:4],key=_ATOMIC_NUMBER.__getitem__)
            spec = (kind,a,b,*map(_float,row[4:8]),row[8])
        elif (kind == 12 and len(row) == 5) or (kind == 13 and len(row) == 7):
            spec = (kind,*map(_float,row[2:]))
        elif (kind == 23 and len(row) == 5) or (kind in (24,25) and len(row) == 7):
            spec = (kind,*map(_float,row[2:-1]),row[-1])
        else:
            raise ValueError('n2p2 import requires supported short-range symmetry functions with their full parameters')
        functions[central].append(spec)
    for e in elements:
        if not functions[e]:
            raise ValueError('n2p2 model has no symmetry functions for '+e)
        functions[e].sort(key=_sort_key)
    expanded = {e:[_expand(row,aliases,cflength) for row in functions[e]] for e in elements if aliases[e]}
    global_functions = tuple(sorted({row for values in expanded.values() for group in values for row,_ in group}))
    if not global_functions:
        raise ValueError('n2p2 mapping leaves no symmetry function between active types')
    feature_index = {row:i for i,row in enumerate(global_functions)}
    # Statistics are indexed after sorting elements by atomic number and
    # descriptors by their source comparison order, not input line order.
    statistics = {}
    statistics_path = directory/'scaling.data'
    expected = [(e,i) for e in range(1,len(elements)+1) for i in range(1,len(functions[elements[e-1]])+1)]
    if statistics_path.exists():
        records = _lines(statistics_path)
        if len(records) != len(expected):
            raise ValueError('n2p2 scaling.data does not match the symmetry-function count')
        for row,key in zip(records,expected):
            if len(row) not in (5,6) or (_int(row[0],1),_int(row[1],1)) != key:
                raise ValueError('n2p2 scaling.data indices must follow sorted element/function order')
            statistics[key] = tuple(map(_float,row[2:]))
    scale = 'scale_symmetry_functions' in settings
    center = 'center_symmetry_functions' in settings
    sigma_scale = 'scale_symmetry_functions_sigma' in settings and not (scale or center)
    if (scale or center or sigma_scale) and not statistics:
        raise ValueError('n2p2 symmetry scaling requires scaling.data')
    low,high = _float(one('scale_min_short',['0'])[0]),_float(one('scale_max_short',['1'])[0])
    transforms = {}
    for ei,e in enumerate(elements,1):
        transforms[e] = []
        for i in range(1,len(functions[e])+1):
            if not (scale or center or sigma_scale):
                transforms[e].append((1.,0.))
                continue
            data = statistics[ei,i]
            minimum,maximum,mean = data[:3]
            if scale or sigma_scale:
                denominator = (data[3] if len(data) == 4 else 0.) if sigma_scale else maximum-minimum
                if denominator <= 0:
                    raise ValueError('n2p2 scaling range or sigma must be positive')
                alpha = (high-low)/denominator
                beta = low-alpha*(mean if center or sigma_scale else minimum)
            else:
                alpha,beta = 1.,-mean
            transforms[e].append((alpha,beta))
    hidden = one('global_hidden_layers_short')
    if len(hidden) != 1:
        raise ValueError('n2p2 requires one hidden-layer count')
    count = _int(hidden[0],1)
    nodes = [_int(v,1) for v in one('global_nodes_short')]
    names = one('global_activation_short')
    if len(nodes) != count or len(names) != count+1 or any(a not in _ACTIVATIONS for a in names):
        raise ValueError('n2p2 hidden nodes and activations must match the layer count')
    widths = {e:[len(functions[e]),*nodes,1] for e in elements}
    for row in settings.get('element_nodes_short',()):
        if len(row) != 3 or row[0] not in widths or not 1 <= _int(row[1],1) <= count:
            raise ValueError('n2p2 element_nodes_short must name a hidden layer and element')
        widths[row[0]][int(row[1])] = _int(row[2],1)
    normalization = [k in settings for k in ('mean_energy','conv_energy','conv_length')]
    mean_energy,conv_energy = 0.,1.
    if any(normalization):
        if not all(normalization):
            raise ValueError('n2p2 data normalization requires mean_energy, conv_energy and conv_length together')
        mean_energy = _float(one('mean_energy')[0])
        conv_energy = _float(one('conv_energy')[0])
        conv_length = _float(one('conv_length')[0])
        if conv_energy <= 0 or conv_length <= 0:
            raise ValueError('n2p2 data conversion factors must be positive')
    offsets = {}
    for row in settings.get('atom_energy',()):
        if len(row) != 2 or row[0] not in functions or row[0] in offsets:
            raise ValueError('n2p2 atom_energy must specify each known element once')
        offsets[row[0]] = _float(row[1])
    networks,activations,energy_offsets = [],[],[]
    normalize_nodes = 'normalize_nodes' in settings
    for e in elements:
        if not aliases[e]:
            continue
        layers = _weights(directory/f'weights.{_ATOMIC_NUMBER[e]:03d}.data',widths[e])
        if normalize_nodes:
            layers = [([[v/widths[e][i] for v in row] for row in weights],
                       [v/widths[e][i] for v in biases]) for i,(weights,biases) in enumerate(layers)]
        weights,biases = layers[0]
        new_weights = [[0.]*len(global_functions) for _ in weights]
        new_biases = list(biases)
        for k,(group,(alpha,beta)) in enumerate(zip(expanded[e],transforms[e])):
            for i,row in enumerate(weights):
                new_biases[i] += row[k]*beta
                for descriptor,coefficient in group:
                    new_weights[i][feature_index[descriptor]] += row[k]*alpha*coefficient
        layers[0] = new_weights,new_biases
        for label in aliases[e]:
            networks.append((label,layers))
            activations.append((label,tuple(_ACTIVATIONS[name] for name in names)))
            energy_offsets.append((label,(mean_energy+offsets.get(e,0.))/cfenergy))
    return dict(symmetry_functions=global_functions,networks=networks,activations=activations,
        energy_offsets=energy_offsets,energy_scale=1/(conv_energy*cfenergy),cutoff_function=cutoff_function,
        cutoff_alpha=cutoff_alpha,excluded_types=tuple(t for t,e in mapping.items() if e is None))
