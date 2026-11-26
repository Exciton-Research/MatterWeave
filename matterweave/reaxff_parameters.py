"""ReaxFF text coefficients, element mixing and indexed interaction records."""

from itertools import product
from math import sqrt
from pathlib import Path

from .rebo import _finite


_ATOM_NAMES = ('r_s','valency','mass','r_vdw','epsilon','gamma','r_pi','valency_e',
    'alpha','gamma_w','valency_boc','p_ovun5','unused_12','chi','eta','p_hbond',
    'r_pi_pi','p_lp2','heat','b_o_131','b_o_132','b_o_133','bcut_acks2','unused_23',
    'p_ovun2','p_val3','unused_26','valency_val','p_val5','rcore2','ecore2','acore2')
_BOND_NAMES = ('De_s','De_p','De_pp','p_be1','p_bo5','v13cor','p_bo6','p_ovun1',
               'p_be2','p_bo3','p_bo4','unused_11','p_bo1','p_bo2','ovc','unused_15')
_CONTROLS = dict(nbrhood_cutoff='bond_cutoff',hbond_cutoff='hbond_cutoff',
    thb_cutoff='angle_cutoff',thb_cutoff_sq='angle_product_cutoff',bond_graph_cutoff='bond_graph_cutoff')
_INACTIVE = set(('ensemble_type nsteps dt proc_by_dim random_vel restart_format restart_freq '
    'reposition_atoms restrict_bonds remove_CoM_vel debug_level reneighbor vlist_buffer ghost_cutoff '
    'qeq_freq q_err ilu_refactor ilu_droptol temp_init temp_final t_mass t_mode t_rate t_freq pressure '
    'p_mass pt_mass compress press_mode geo_format traj_compress traj_method molecular_analysis '
    'ignore dipole_anal freq_dipole_anal diffusion_coef freq_diffusion_coef restrict_type traj_title '
    'simulation_name energy_update_freq atom_info atom_velocities atom_forces bond_info angle_info '
    'write_freq').split())


def number(x):
    return _finite(x.replace('D','e').replace('d','e') if isinstance(x,str) else x)


def read_control_file(path):
    result = {}
    for raw in Path(path).read_text(encoding='ascii').splitlines():
        row = raw.split('!',1)[0].split('#',1)[0].split()
        if not row:
            continue
        if len(row) < 2:
            raise ValueError('ReaxFF control parameters require a keyword and value')
        key = row[0]
        if key in _CONTROLS:
            result[_CONTROLS[key]] = number(row[1])
        elif key == 'tabulate_long_range':
            count = number(row[1])
            if count < 0. or count != int(count):
                raise ValueError('ReaxFF tabulation count must be a nonnegative integer')
            # The native model evaluates exact radial formulas, independently
            # of this reference-only interpolation/performance setting.
        elif key not in _INACTIVE:
            raise ValueError('unknown ReaxFF control parameter '+key)
    return result


def read_force_field(path,lgvdw=False):
    lines = Path(path).read_text(encoding='ascii').splitlines()
    if not lines:
        raise ValueError('empty ReaxFF force field')
    index = 1  # The first physical line is the descriptive header.
    def row():
        nonlocal index
        while index < len(lines):
            raw = lines[index]
            index += 1
            raw = raw.split('!',1)[0].split('#',1)[0].strip()
            if raw:
                return raw.split()
        raise ValueError('incomplete ReaxFF force field')
    def count():
        x = number(row()[0])
        if x != int(x) or x < 0.:
            raise ValueError('ReaxFF section counts must be nonnegative integers')
        return int(x)
    def coefficients(raw,length):
        if len(raw) < length:
            raise ValueError('incomplete ReaxFF coefficient row')
        return tuple(number(x) for x in raw[:length])
    parameters = tuple(number(row()[0]) for _ in range(count()))
    atom_count = count()
    index += 3
    atoms = []
    for _ in range(atom_count):
        first = row()
        if len(first) < 9:
            raise ValueError('ReaxFF atom rows require a name and eight coefficients')
        values = coefficients(first[1:],8)
        for _ in range(3):
            values += coefficients(row(),8)
        if lgvdw:
            values += coefficients(row(),2)
        atoms.append((first[0].upper(),)+values)
    bond_count = count()
    index += 1
    bonds = []
    for _ in range(bond_count):
        first,second = row(),row()
        if len(second) < 6:
            raise ValueError('ReaxFF bond records require two coefficient lines')
        values = coefficients(first,10)+coefficients(second,min(8,len(second)))
        bonds.append(values+(0.,)*(18-len(values)))
    off_diagonal = tuple(coefficients(row(),9 if lgvdw else 8) for _ in range(count()))
    angles = tuple(coefficients(row(),10) for _ in range(count()))
    torsions = tuple(coefficients(row(),9) for _ in range(count()))
    # A missing terminal hydrogen-bond section means no hydrogen-bond entries.
    remaining = [line.split('!',1)[0].split('#',1)[0].strip() for line in lines[index:]]
    hcount = count() if any(remaining) else 0
    hydrogen = tuple(coefficients(row(),7) for _ in range(hcount))
    return parameters,tuple(atoms),tuple(bonds),off_diagonal,angles,torsions,hydrogen


class Parameters:
    def __init__(self,parameters,atoms,bonds,off_diagonal,angles,torsions,hydrogen,lgvdw=False):
        if len(parameters) < 39:
            raise ValueError('ReaxFF requires at least 39 global coefficients')
        self.g = tuple(number(x) for x in parameters)
        self.atoms = []
        names = set()
        width = 35 if lgvdw else 33
        for row in atoms:
            if len(row) != width or not isinstance(row[0],str) or not row[0] or row[0].upper() in names:
                raise ValueError('ReaxFF needs distinct element names and complete atomic coefficient rows')
            name = row[0].upper()
            names.add(name)
            fields = dict(zip(_ATOM_NAMES,tuple(number(x) for x in row[1:33])))
            fields.update(name=name,eta=2.*fields['eta'],nlp_opt=.5*(fields['valency_e']-fields['valency']))
            fields['lgcij'],fields['lgre'] = tuple(number(x) for x in row[33:35]) if lgvdw else (0.,0.)
            if fields['mass'] <= 0. or fields['gamma'] <= 0. or fields['eta'] <= 0.:
                raise ValueError('ReaxFF atomic masses, charge hardness and charge shielding must be positive')
            if fields['mass'] < 21.:
                fields['valency_val'] = fields['valency_boc']
            if fields['p_hbond'] not in (0.,1.,2.):
                raise ValueError('ReaxFF hydrogen-bond atom flags must be 0, 1 or 2')
            self.atoms.append(fields)
        if not self.atoms:
            raise ValueError('ReaxFF requires at least one atom type')
        self.elements = tuple(a['name'] for a in self.atoms)
        self.n = len(self.atoms)
        modes = set()
        for a in self.atoms:
            core = a['rcore2'] > .01 and a['acore2'] > .01
            shield = a['gamma_w'] > .5
            if not core and not shield:
                raise ValueError('ReaxFF van der Waals parameters must define shielding or an inner wall')
            modes.add(3 if core and shield else 2 if core else 1)
        if len(modes) != 1:
            raise ValueError('ReaxFF element rows must use a consistent van der Waals convention')
        self.vdw_type = modes.pop()
        self.pairs = [[dict.fromkeys(_BOND_NAMES,0.) for _ in self.atoms] for _ in self.atoms]
        for row in bonds:
            if len(row) != 18:
                raise ValueError('ReaxFF bonds require two element indices and sixteen coefficients')
            indices = self.indices(row[:2])
            if indices is None:
                continue
            i,j = indices
            record = dict(zip(_BOND_NAMES,map(number,row[2:])))
            self.pairs[i][j] = self.pairs[j][i] = record
        try:
            for i,a in enumerate(self.atoms):
                for j,b in enumerate(self.atoms[i:],i):
                    p = self.pairs[i][j]
                    for key,field,factor in (('p_boc3','b_o_132',1.),('p_boc4','b_o_131',1.),('p_boc5','b_o_133',1.),
                        ('D','epsilon',1.),('alpha','alpha',1.),('r_vdW','r_vdw',2.),('gamma_w','gamma_w',1.),
                        ('rcore','rcore2',1.),('ecore','ecore2',1.),('acore','acore2',1.),('lgcij','lgcij',1.),
                        ('lgre','lgre',2.*self.g[35])):
                        p[key] = factor*sqrt(a[field]*b[field])
                    p['gamma'] = (a['gamma']*b['gamma'])**-1.5
                    for key,field in (('r_s','r_s'),('r_p','r_pi'),('r_pp','r_pi_pi')):
                        p[key] = .5*(a[field]+b[field])
                    self.pairs[j][i] = p
        except (ValueError,OverflowError) as exc:
            raise ValueError('ReaxFF atomic coefficients do not define finite element-pair mixing') from exc
        for row in off_diagonal:
            if len(row) != (9 if lgvdw else 8):
                raise ValueError('invalid ReaxFF off-diagonal row')
            indices = self.indices(row[:2])
            if indices is None:
                continue
            i,j = indices
            p = self.pairs[i][j]
            for key,x,factor in zip(('D','r_vdW','alpha','r_s','r_p','r_pp'),row[2:8],(1.,2.,1.,1.,1.,1.)):
                x = number(x)
                if x > 0.:
                    p[key] = factor*x
            if lgvdw and number(row[8]) >= 0.:
                p['lgcij'] = number(row[8])
        self.angles = {}
        for row in angles:
            if len(row) != 10:
                raise ValueError('ReaxFF angle rows require three indices and seven coefficients')
            indices = self.indices(row[:3])
            if indices is None:
                continue
            record = tuple(map(number,row[3:]))
            self.angles.setdefault(indices,[]).append(record)
            if indices != indices[::-1]:
                self.angles.setdefault(indices[::-1],[]).append(record)
        self.torsions,explicit = {},set()
        for row in torsions:
            if len(row) != 9:
                raise ValueError('ReaxFF torsions require four indices and five coefficients')
            indices = self.indices(row[:4],wildcards=True)
            if indices is None:
                continue
            record = tuple(map(number,row[4:]))
            i,j,k,l = indices
            if i >= 0 and l >= 0:
                self.torsions[indices] = self.torsions[indices[::-1]] = record
                explicit.update((indices,indices[::-1]))
            else:
                for i,l in product(range(self.n),repeat=2):
                    key = i,j,k,l
                    for ordered in (key,key[::-1]):
                        if ordered not in explicit:
                            self.torsions[ordered] = record
        self.hydrogen = {}
        for row in hydrogen:
            if len(row) != 7:
                raise ValueError('ReaxFF hydrogen-bond rows require three indices and four coefficients')
            indices = self.indices(row[:3])
            if indices is not None:
                self.hydrogen[indices] = tuple(map(number,row[3:]))
        if self.g[12] <= max(0.,self.g[11]) or self.g[29] <= 0. or self.g[28] <= 0.:
            raise ValueError('ReaxFF taper, bond-order threshold and van der Waals exponent must be positive')

    def indices(self,values,wildcards=False):
        result = []
        for k,x in enumerate(values):
            x = number(x)
            lower = 0 if wildcards and k in (0,3) else 1
            if x != int(x) or x < lower:
                raise ValueError('ReaxFF parameter indices must refer to force-field elements')
            result.append(int(x)-1)
        # Existing fields, including ffield.reax.rdx, contain stale rows
        # naming types beyond the declared atom block. The reference ignores
        # these rows; preserve the records but leave them out of evaluation.
        if any(x >= self.n for x in result):
            return None
        return tuple(result)
