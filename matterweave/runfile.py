"""Read a single-node simulation in reduced units from a versioned JSON file."""

import json
from pathlib import Path
from dataclasses import dataclass
from math import isfinite

from .nhchains import NoseHoover
from .npt import AxisNPT,IsotropicNPT, TriclinicNPT, npt_from_spec
from .core import Cell, State
from .minimization import MinimizationSettings
from .potentials import (FourierDihedrals, HarmonicAngles, HarmonicBonds, LennardJones,
                         LennardJonesMixture, TabulatedPair)
from .special_bonds import SpecialBonds,DrudeSpecialBonds
from .thermostat import Langevin
from .drude_thermostat import DrudeLangevin
from .constraints import Rattle


@dataclass(frozen=True)
class Run:
    state: State
    potentials: tuple
    dt: float
    steps: int
    thermostat: Langevin | None = None
    minimize: MinimizationSettings | None = None
    npt: IsotropicNPT | None = None
    nvt: NoseHoover | None = None
    protocol: dict | None = None
    constraints: Rattle | None = None
    source_paths: tuple = ()
    integrator: object = None


def _unique_fields(pairs):
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"duplicate field {name!r}")
        fields[name] = value
    return fields


def _numbers(value, name):
    if isinstance(value, (list, tuple)):
        for item in value:
            _numbers(item, name)
    elif type(value) not in (float, int) or not isfinite(value):
        raise ValueError(f"{name} requires finite numbers")


def _resolve_files(data, directory=None):
    from .native import potential_spec, potential_from_spec
    if not isinstance(data,dict):
        return data
    if 'system' in data:
        data = _resolve_system(data,directory)
    specs = data.get('potentials')
    if isinstance(specs,dict):
        result = {}
        for style,params in specs.items():
            if isinstance(params,dict) and ('file' in params or 'files' in params or style in ('region_wall','periodic_images','shifted_tersoff','reactive_polarization','charge_dynamics','scheduled_charges','covalent_images','rebo_images','airebo_images','meam_images')):
                spec = potential_spec(potential_from_spec(dict(params,style=style),base_directory=directory))
                spec.pop('style')
                result[style] = spec
            else:
                result[style] = params
    elif isinstance(specs,list):
        result = [potential_spec(potential_from_spec(spec,base_directory=directory))
                  if isinstance(spec,dict) and ('file' in spec or 'files' in spec or spec.get('style') in ('region_wall','periodic_images','shifted_tersoff','reactive_polarization','charge_dynamics','scheduled_charges','covalent_images','rebo_images','airebo_images','meam_images')) else spec for spec in specs]
    else:
        return data
    return dict(data,potentials=result)


def _resolve_system(data,directory):
    from .datafile import read_lammps_data
    from .coordinate_files import read_pdb,read_xyz
    from .extended_xyz import read_extxyz
    spec = data['system']
    if not isinstance(spec,dict) or not isinstance(spec.get('file'),str) or not spec['file']:
        raise ValueError('system requires a local coordinate file')
    kind = spec.get('format','lammps_data')
    path = Path(directory or Path.cwd())/spec['file']
    if kind == 'lammps_data':
        if spec.keys()-{'file','format','atom_style','periodic','mass_by_type'}:
            raise ValueError('LAMMPS data import accepts atom_style, periodic and mass_by_type')
        imported = read_lammps_data(path,**{k:v for k,v in spec.items() if k not in ('file','format')})
    elif kind == 'lammps_dump':
        from .dumpfile import read_lammps_dump
        if spec.keys()-{'file','format','frame','mass_by_type','orientation_frame'}:
            raise ValueError('LAMMPS dump import accepts frame, mass_by_type and orientation_frame')
        imported = read_lammps_dump(path,**{k:v for k,v in spec.items() if k not in ('file','format')})
    elif kind == 'lammps_binary_dump':
        from .binary_dump import read_lammps_binary_dump
        allowed={'file','format','frame','columns','endian','bigint_bytes','mass_by_type','orientation_frame','max_atoms','max_values','max_columns','max_chunks','max_header_bytes'}
        if spec.keys()-allowed:raise ValueError('binary LAMMPS dump import contains unsupported options')
        imported=read_lammps_binary_dump(path,**{k:v for k,v in spec.items() if k not in ('file','format')})
    elif kind == 'dcd':
        from .dcd import read_dcd
        allowed = {'file','format','frame','template_file','masses','mass_by_type','types','charges',
                   'ids','periodic','origin','max_atoms'}
        if spec.keys()-allowed:
            raise ValueError('DCD import contains unsupported coordinate options')
        params = {k:v for k,v in spec.items() if k not in ('file','format','template_file')}
        if 'template_file' in spec:
            if not isinstance(spec['template_file'],str) or not spec['template_file']:
                raise ValueError('DCD template_file requires a local LAMMPS data file')
            params['template'] = read_lammps_data(Path(directory or Path.cwd())/spec['template_file'])
        imported = read_dcd(path,**params)
    elif kind == 'yaml':
        from .yaml_reader import read_yaml
        allowed={'file','format','frame','mass_by_type','max_atoms','max_values','max_columns','max_bytes'}
        if spec.keys()-allowed:raise ValueError('YAML import contains unsupported coordinate options')
        imported=read_yaml(path,**{k:v for k,v in spec.items() if k not in ('file','format')})
    elif kind == 'cfg':
        from .cfg_reader import read_cfg
        allowed={'file','format','periodic','unwrap','type_by_element','length_scale','max_atoms','max_values','max_columns','max_bytes'}
        if spec.keys()-allowed:raise ValueError('CFG import contains unsupported coordinate options')
        imported=read_cfg(path,**{k:v for k,v in spec.items() if k not in ('file','format')})
    elif kind == 'gro':
        from .gro import read_gro
        allowed={'file','format','mass_by_name','type_by_name','frame','length_scale','velocity_scale','periodic','max_atoms','max_bytes'}
        if spec.keys()-allowed:raise ValueError('GRO import contains unsupported coordinate options')
        params={k:v for k,v in spec.items() if k not in ('file','format')};params.setdefault('mass_by_name',());imported=read_gro(path,**params)
    elif kind in ('xyz','extxyz','pdb'):
        allowed = {'file','format','mass_by_element','type_by_element'}
        allowed.update(('frame',) if kind in ('xyz','extxyz') else ('model','altloc','periodic'))
        if spec.keys()-allowed:
            raise ValueError(kind+' import contains unsupported coordinate options')
        params = {k:v for k,v in spec.items() if k not in ('file','format')}
        params.setdefault('mass_by_element',())
        imported = {'xyz':read_xyz,'extxyz':read_extxyz,'pdb':read_pdb}[kind](path,**params)
    else:
        raise ValueError('system format must be lammps_data, lammps_dump, lammps_binary_dump, dcd, xyz, extxyz, pdb, gro, cfg or yaml')
    result = dict(imported.run_fields(),**{k:v for k,v in data.items() if k != 'system'})
    potentials = result.get('potentials',{})
    mapping = {'bonds':'Bonds','zero_bonds':'Bonds','typed_bonds':'Bonds','fene_bonds':'Bonds','morse_bonds':'Bonds',
               'mm3_bonds':'Bonds','gromos_bonds':'Bonds','quartic_exp_bonds':'Bonds',
               'initial_length_bonds':'Bonds',
               'expanded_fene_bonds':'Bonds',
               'fene_nm_bonds':'Bonds','nonlinear_bonds':'Bonds','shifted_harmonic_bonds':'Bonds',
               'cut_shifted_harmonic_bonds':'Bonds','gaussian_bonds':'Bonds',
               'expression_bonds':'Bonds','expression_angles':'Angles','expression_dihedrals':'Dihedrals','dreiding_hydrogen_bonds':'Bonds',
               'angles':'Angles','zero_angles':'Angles','typed_angles':'Angles','cosine_angles':'Angles','gaussian_angles':'Angles',
               'meltable_wormlike_angles':'Angles',
               'quartic_angles':'Angles','mm3_angles':'Angles','simple_fourier_angles':'Angles',
               'cross_angles':'Angles',
               'cosine_buckingham_angles':'Angles','spica_angles':'Angles','tabulated_angles':'Angles','tabulated_bonds':'Bonds','dipole_angles':'Angles',
               'cosine_squared_angles':'Angles','cosine_delta_angles':'Angles','fourier_angles':'Angles',
               'cosine_periodic_angles':'Angles','cosine_shift_angles':'Angles',
               'cosine_shift_exp_angles':'Angles','cosine_squared_restricted_angles':'Angles',
               'dihedrals':'Dihedrals','zero_dihedrals':'Dihedrals','typed_dihedrals':'Dihedrals','opls_dihedrals':'Dihedrals',
               'spherical_dihedrals':'Dihedrals',
               'tabulated_dihedrals':'Dihedrals',
               'bend_weighted_dihedrals':'Dihedrals',
               'multi_harmonic_dihedrals':'Dihedrals','nharmonic_dihedrals':'Dihedrals',
               'quadratic_dihedrals':'Dihedrals','helix_dihedrals':'Dihedrals',
               'cosine_squared_restricted_dihedrals':'Dihedrals','cosine_shift_exp_dihedrals':'Dihedrals',
               'harmonic_impropers':'Impropers','zero_impropers':'Impropers','typed_impropers':'Impropers',
               'cvff_impropers':'Impropers','umbrella_impropers':'Impropers','fourier_impropers':'Impropers',
               'cosine_squared_impropers':'Impropers','ring_impropers':'Impropers',
               'distance_impropers':'Impropers','squared_distance_impropers':'Impropers',
               'urey_bradley_angles':'Angles','charmm_dihedrals':'Dihedrals','charmm_force_switch_dihedrals':'Dihedrals',
               'charmm_implicit_dihedrals':'Dihedrals',
               'class2_bonds':'Bonds','class2_angles':'Angles','class2_dihedrals':'Dihedrals',
               'class2_impropers':'Impropers','cmap':'CMAP','class2_p6_angles':'Angles',
               'class2xe_angles':'Angles','class2xe_dihedrals':'Dihedrals','tip4p_charges':'Angles'}
    entries = ([dict(params,style=style) for style,params in potentials.items()]
               if isinstance(potentials,dict) else potentials)
    if not isinstance(entries,list):
        raise ValueError('potentials must be an object or list')
    resolved = []
    for entry in entries:
        if not isinstance(entry,dict):
            raise ValueError('each potential must be an object')
        params = dict(entry)
        style = params.get('style')
        if style=='sphere_lj_mixture' and 'lammps_coefficients' in params:
            if params.pop('lammps_coefficients')!='lj/cut/sphere' or 'coefficients' in params:raise ValueError('choose sphere LJ source coefficients or explicit rows')
            params['coefficients']=imported.pair_coefficients('lj/cut/sphere',params.get('cutoff_ratio'))
        if style in ('bond_valence','bond_valence_vector') and 'lammps_coefficients' in params:
            expected='bondval' if style=='bond_valence' else 'bondval/vec'
            if params.pop('lammps_coefficients')!=expected or 'coefficients' in params:raise ValueError('choose matching bond-valence source coefficients or explicit rows')
            params['coefficients']=imported.pair_coefficients(expected,params.get('cutoff'))
        if style=='relres_pairs' and 'lammps_coefficients' in params:
            if params.pop('lammps_coefficients')!='lj/relres' or 'coefficients' in params:raise ValueError('choose RelRes source coefficients or explicit rows')
            params['coefficients']=imported.relres_coefficients(*(params.get(name) for name in ('fine_inner','fine_outer','coarse_inner','cutoff')))
        if style=='mdf_pairs' and 'lammps_coefficients' in params:
            source_style=params.pop('lammps_coefficients');models={'lj/mdf':'lj','lennard/mdf':'lennard','buck/mdf':'buck'}
            if source_style not in models or 'coefficients' in params:raise ValueError('choose MDF source coefficients or explicit rows')
            if params.get('model',models[source_style])!=models[source_style]:raise ValueError('MDF source style and model must agree')
            params['model']=models[source_style]
            params['coefficients']=imported.pair_coefficients(source_style,params.get('cutoff'),inner=params.get('inner'))
        if style == 'gayberne' and 'lammps_coefficients' in params:
            if 'coefficients' in params or 'well_depths' in params or params.pop('lammps_coefficients') != 'gayberne':
                raise ValueError('choose imported Gay-Berne parameters or explicit pair and well-depth rows')
            params.update(imported.gayberne_parameters(params.pop('cutoff',None)))
        if style == 'radial_mixture' and 'lammps_coefficients' in params:
            if 'pairs' in params:
                raise ValueError('choose imported or explicit radial pair models')
            params['pairs']=imported.radial_pairs(params.pop('lammps_coefficients'),params.pop('cutoff',None),
                cutoff_mode=params.pop('cutoff_mode',None),kappa=params.pop('kappa',None),dielectric=params.pop('dielectric',None),mixing=params.pop('mixing',None),scale=params.pop('scale',None),damping=params.pop('damping',None),decay_length=params.pop('decay_length',None),inner=params.pop('inner',None))
        if style=='gaussian_mixture' and 'lammps_coefficients' in params:
            if 'coefficients' in params:raise ValueError('choose imported or explicit Gaussian coefficients')
            source_style=params.pop('lammps_coefficients')
            methods={'gauss':'well','gauss/cut':'barrier'}
            if source_style not in methods:raise ValueError('Gaussian import requires gauss or gauss/cut')
            method=methods[source_style]
            if params.get('method',method)!=method:raise ValueError('Gaussian source style and method must agree')
            params['method']=method
            params['coefficients']=imported.pair_coefficients(source_style,params.pop('cutoff',None))
        if style=='expanded_lj_mixture' and 'lammps_coefficients' in params:
            if 'coefficients' in params:raise ValueError('choose imported or explicit expanded LJ coefficients')
            source_style=params.pop('lammps_coefficients')
            if source_style not in ('lj/expand','lj/expand/coul/long'):
                raise ValueError('expanded LJ import requires lj/expand or lj/expand/coul/long')
            params['coefficients']=imported.pair_coefficients(source_style,params.pop('cutoff',None))
        if style=='zero_pair' and 'lammps_coefficients' in params:
            coefficient_style=params.pop('lammps_coefficients')
            if coefficient_style not in ('zero','zero/nocoeff') or 'coefficients' in params:raise ValueError('zero pair import requires zero or zero/nocoeff without explicit coefficients')
            params['coefficients']=imported.pair_coefficients(coefficient_style,params.get('cutoff'))
        if style=='sphere_expanded_lj_mixture' and 'lammps_coefficients' in params:
            if 'coefficients' in params:raise ValueError('choose imported or explicit sphere-expanded LJ coefficients')
            if params.pop('lammps_coefficients')!='lj/expand/sphere':
                raise ValueError('sphere-expanded LJ import requires lj/expand/sphere')
            params['coefficients']=imported.pair_coefficients('lj/expand/sphere',params.pop('cutoff',None))
        if style=='smooth_lj_mixture' and 'lammps_coefficients' in params:
            if 'coefficients' in params or params.pop('lammps_coefficients')!='lj/smooth':
                raise ValueError('smooth LJ import requires lj/smooth without explicit coefficients')
            params['coefficients']=imported.pair_coefficients('lj/smooth',params.pop('cutoff',None),inner=params.pop('inner',None))
        if style in ('lennard_jones_mixture','class2_lj','colloid','yukawa_colloid','mie_mixture','zbl_mixture','cubic_lj_mixture','cosine_squared_mixture') and 'lammps_coefficients' in params:
            if 'coefficients' in params:
                raise ValueError('choose imported or explicit pair coefficients')
            coefficient_style = params.pop('lammps_coefficients')
            expected = {'class2_lj':'lj/class2','lennard_jones_mixture':'lj/cut','colloid':'colloid',
                        'yukawa_colloid':'yukawa/colloid','mie_mixture':'mie/cut','zbl_mixture':'zbl','cubic_lj_mixture':'lj/cubic',
                        'cosine_squared_mixture':'cosine/squared'}[style]
            if style=='lennard_jones_mixture' and coefficient_style=='lj/smooth/linear':
                if params.get('cutoff_mode','force_shift')!='force_shift':
                    raise ValueError('lj/smooth/linear import requires force_shift')
                params['cutoff_mode']='force_shift'
            elif coefficient_style != expected:
                raise ValueError('pair coefficient style must match the selected potential')
            radius=params.get('cutoff') if style=='zbl_mixture' else params.pop('cutoff',None)
            params['coefficients'] = imported.pair_coefficients(coefficient_style,radius)
        if style=='yaff_pairs' and 'lammps_coefficients' in params:
            expected=params.get('model','lj')+'/switch3/coulgauss/long'
            if 'coefficients' in params or params.pop('lammps_coefficients')!=expected:raise ValueError('YAFF pair import must match its selected model without explicit coefficients')
            params['coefficients']=imported.pair_coefficients(expected,params.get('cutoff',3.))
        if style=='mofff_pairs' and 'lammps_coefficients' in params:

            expected='buck6d/coul/gauss/'+params.get('method','dsf')
            if 'coefficients' in params or params.pop('lammps_coefficients')!=expected:raise ValueError('MOF-FF pair import must match its charge method without explicit coefficients')
            params['coefficients']=imported.pair_coefficients(expected,params.get('cutoff',3.))
        if style in ('charmm_lj','charmm_force_switch') and 'lammps_coefficients' in params:
            if 'coefficients' in params:
                raise ValueError('choose imported or explicit pair coefficients')
            params['coefficients'] = imported.pair_coefficients(params.pop('lammps_coefficients'))
        if 'topology' in params or 'lammps_coefficients' in params:
            kind = mapping.get(style) if isinstance(style,str) else None
            if kind is None:
                raise ValueError('system topology requires a supported bonded potential')
            source = params.pop('topology','system')
            if source != 'system' and (not isinstance(source,dict) or source.keys() != {'types'}
                                       or not isinstance(source['types'],list)):
                raise ValueError('topology must be system or an object containing selected types')
            rows = imported.rows(kind,source.get('types') if isinstance(source,dict) else None)
            if not rows:
                raise ValueError(f'system has no selected {kind}')
            field = 'waters' if style=='tip4p_charges' else 'crossterms' if kind=='CMAP' else kind.lower()
            if field in params:
                raise ValueError('choose system topology or explicit particle rows')
            angle_styles = {'zero_angles':'zero','cosine_buckingham_angles':'cosine/buck6d','dipole_angles':'dipole','tabulated_angles':'table','spica_angles':'spica','cross_angles':'cross','quartic_angles':'quartic','mm3_angles':'mm3','simple_fourier_angles':'fourier/simple',
                            'meltable_wormlike_angles':'mwlc','gaussian_angles':'gaussian','cosine_squared_angles':'cosine/squared','cosine_delta_angles':'cosine/delta',
                            'fourier_angles':'fourier','cosine_periodic_angles':'cosine/periodic',
                            'cosine_shift_angles':'cosine/shift','cosine_shift_exp_angles':'cosine/shift/exp',
                            'cosine_squared_restricted_angles':'cosine/squared/restricted','expression_angles':'lepton'}
            improper_styles={'zero_impropers':'zero','cosine_squared_impropers':'cossq','ring_impropers':'ring','cvff_impropers':'cvff','umbrella_impropers':'umbrella','fourier_impropers':'fourier',
                'distance_impropers':'distance','squared_distance_impropers':'sqdistharm'}
            dihedral_styles={'zero_dihedrals':'zero','bend_weighted_dihedrals':'table/cut','tabulated_dihedrals':'table','spherical_dihedrals':'spherical','multi_harmonic_dihedrals':'multi/harmonic','nharmonic_dihedrals':'nharmonic',
                'quadratic_dihedrals':'quadratic','helix_dihedrals':'helix',
                'cosine_squared_restricted_dihedrals':'cosine/squared/restricted','cosine_shift_exp_dihedrals':'cosine/shift/exp',
                'expression_dihedrals':'lepton'}
            bond_styles={'zero_bonds':'zero','mm3_bonds':'mm3','initial_length_bonds':'harmonic/restrain','gromos_bonds':'gromos','quartic_exp_bonds':'quartic/exp','tabulated_bonds':'table','fene_nm_bonds':'fene/nm','nonlinear_bonds':'nonlinear',
                'shifted_harmonic_bonds':'harmonic/shift','cut_shifted_harmonic_bonds':'harmonic/shift/cut','gaussian_bonds':'gaussian',
                'expression_bonds':'lepton'}
            typed = style.startswith(('typed_','class2_','class2xe_')) or style in ('charmm_dihedrals','charmm_force_switch_dihedrals','charmm_implicit_dihedrals','urey_bradley_angles','expanded_fene_bonds','cmap') or style in angle_styles or style in improper_styles or style in dihedral_styles or style in bond_styles
            params[field] = tuple((row[1],row[0],row[2]) for row in rows) if style=='tip4p_charges' else rows if typed else tuple(row[:-1] for row in rows)
            if 'lammps_coefficients' in params:
                if not typed or 'coefficients' in params:
                    raise ValueError('LAMMPS coefficient conversion requires a typed potential without explicit coefficients')
                coefficient_style = params.pop('lammps_coefficients')
                if style in angle_styles and coefficient_style != angle_styles[style] and not (style=='zero_angles' and coefficient_style=='zero/nocoeff') and not (style=='spica_angles' and coefficient_style=='sdk'):
                    raise ValueError('imported angle coefficient style must match the selected potential')
                if style in improper_styles and coefficient_style!=improper_styles[style] and not (style=='zero_impropers' and coefficient_style=='zero/nocoeff'):
                    raise ValueError('imported improper coefficient style must match the selected potential')
                if style in dihedral_styles and coefficient_style!=dihedral_styles[style] and not (style=='zero_dihedrals' and coefficient_style=='zero/nocoeff'):
                    raise ValueError('imported dihedral coefficient style must match the selected potential')
                if style in bond_styles and coefficient_style!=bond_styles[style] and not (style=='zero_bonds' and coefficient_style=='zero/nocoeff'):
                    raise ValueError('imported bond coefficient style must match the selected potential')
                if style == 'expanded_fene_bonds' and coefficient_style != 'fene/expand':
                    raise ValueError('expanded FENE import requires fene/expand coefficients')
                if style.startswith(('class2_','class2xe_')):
                    expected='class2xe' if style.startswith('class2xe_') else 'class2/p6' if style=='class2_p6_angles' else 'class2'
                    if coefficient_style != expected:
                        raise ValueError('Class II coefficient style must match the selected potential')
                    converted = imported.class2_parameters(kind,expected)
                    if converted.keys() & params.keys():
                        raise ValueError('choose imported or explicit Class II cross coefficients')
                    params.update(converted)
                else:
                    if coefficient_style == 'class2':
                        raise ValueError('Class II coefficient import requires a class2 potential')
                    converted=imported.typed_coefficients(kind,coefficient_style)
                    if style=='bend_weighted_dihedrals':
                        if 'file' in params or 'files' in params or 'envelopes' in params:raise ValueError('choose imported or explicit bend-weighted table parameters')
                        params['files']=tuple((row[0],row[4],row[5]) for row in converted)
                        params['envelopes']=tuple(row[:4] for row in converted)
                    elif style in ('tabulated_bonds','tabulated_angles','tabulated_dihedrals'):
                        if 'file' in params or 'files' in params:raise ValueError('choose imported or explicit bonded table files')
                        params['files']=converted
                    else:params['coefficients']=converted
                if (style in ('charmm_dihedrals','charmm_force_switch_dihedrals','charmm_implicit_dihedrals') and 'pair_coefficients' not in params
                        and any(row[-1] for row in params['coefficients'])):
                    params['pair_coefficients'] = imported.pair_coefficients('lj/charmm')
        resolved.append(params)
    result['potentials'] = resolved
    if isinstance(result.get('special_bonds'),dict) and result['special_bonds'].get('bonds') == 'system':
        result['special_bonds'] = dict(result['special_bonds'],bonds=[row[:-1] for row in imported.rows('Bonds')])
        # These connections already cover imported bonded potentials. Avoid
        # counting the same graph edges twice when the regular parser adds them.
        connections = {tuple(sorted(row)) for row in result['special_bonds']['bonds']}
        for entry in resolved:
            if mapping.get(entry.get('style')) == 'Bonds':
                for row in entry.get('bonds',()):
                    connections.discard(tuple(sorted(row[:2])))
        result['special_bonds']['bonds'] = sorted(connections)
    return result


def _parse(data):
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("expected a run file with version 1")
    unknown = data.keys() - {"version", "positions", "velocities", "masses", "types", "box",
                             "potentials", "dt", "steps", "thermostat", "special_bonds", "minimize", "npt", "nvt", "stages", "charges", "charge_velocities", "tilts", "periodic", "constraints", "radii", "angular_velocities", "semiaxes", "quaternions", "angular_momenta", "integrator"}
    if unknown:
        raise ValueError(f"unknown run field {min(unknown)!r}")
    data = _resolve_files(data)
    if "stages" in data:
        from .protocol import parse_stages
        parse_stages(data)
        base = {k: v for k, v in data.items() if k != "stages"}
        from dataclasses import replace
        return replace(_parse(base), protocol=data)
    for name in ("positions", "velocities", "masses", "types", "box", "dt", "charges", "charge_velocities", "tilts", "radii", "angular_velocities", "semiaxes", "quaternions", "angular_momenta"):
        if name in data:
            _numbers(data[name], name)
    x = data.get("positions")
    if not isinstance(x, list) or not x:
        raise ValueError("positions must contain at least one particle")
    n = len(x)
    masses = data.get("masses", 1.)
    if not isinstance(masses, list):
        masses = (masses,) * n
    if 'box' not in data and any(k in data for k in ('tilts', 'periodic')):
        raise ValueError('tilts and periodic require a box')
    cell = Cell(data['box'], data.get('tilts', (0.,0.,0.)), data.get('periodic', (True,True,True))) if 'box' in data else None
    if "types" in data and not isinstance(data["types"], list):
        raise ValueError("types must be an array with one type per particle")
    state = State(range(n), masses, x, data.get("velocities", ((0., 0., 0.),) * n), cell,
                  types=data.get("types"), charges=data.get("charges"),radii=data.get('radii'),
                  angular_velocities=data.get('angular_velocities'),semiaxes=data.get('semiaxes'),
                  quaternions=data.get('quaternions'),angular_momenta=data.get('angular_momenta'),
                  charge_velocities=data.get('charge_velocities'))
    dt, steps = data.get("dt", .002), data.get("steps", 20)
    if type(dt) not in (float, int) or dt <= 0 or type(steps) is not int or steps < 0:
        raise ValueError("dt must be positive and steps must be a nonnegative integer")

    from .native import STYLES, potential_from_spec, validate_topology
    specs = data.get('potentials')
    if isinstance(specs, dict):
        entries = [dict(settings, style=name) if isinstance(settings, dict) else None
                   for name, settings in specs.items()]
    elif isinstance(specs, list):
        entries = specs
    else:
        raise ValueError('potentials must be an object or a list of interaction specifications')
    if any(not isinstance(entry, dict) or not isinstance(entry.get('style'), str)
           or entry['style'] not in STYLES for entry in entries):
        raise ValueError('expected parameters for a supported potential')
    special = None
    pair_styles = {'softcore_charmm_lj','softcore_ewald_real','softcore_morse','gapsys_lj','gapsys_class2','gapsys_coulomb','softcore_class2','softcore_coulomb','softcore_lj','ewald_real','dipole_ewald_real','zero_pair','snap','nm','nm_split','coulomb_exclusions','gromacs_lj','gromacs_coulomb','relres_lj','relres_pairs','slater_ewald','slater_coulomb','momb','mdf_pairs','born_gaussian','pedone','uhlenbeck_ford','harmonic_repulsion','dielectric_correction','beck','pirani','wang_frenkel','yaff_pairs','damped_buckingham','mofff_pairs','lennard_jones', 'lennard_jones_mixture', 'tabulated_pair',
                   'morse', 'buckingham', 'yukawa', 'soft', 'born', 'radial_mixture', 'colloid', 'yukawa_colloid', 'coulomb', 'ewald', 'pppm', 'charmm_lj', 'qeq', 'qeq_long_range', 'thole', 'granular', 'granular_sds', 'material_contact', 'jkr_contact', 'class2_lj', 'gayberne', 'resquared', 'dipole_cut', 'dipole_ewald', 'dipole_pppm', 'dipole_sf', 'periodic_images'}
    pair_styles.update(('linear_plastic','nonlinear_plastic','charmm_force_switch','coulomb_shifted_force','tip4p_charges','mie','mie_mixture',
        'expression_pair','charge_expression_pair','sphere_expression_pair','zbl','zbl_mixture',
        'gaussian_pair','gaussian_barrier','gaussian_mixture','expanded_lj','expanded_lj_mixture',
        'sphere_lj','sphere_lj_mixture','sphere_expanded_lj','sphere_expanded_lj_mixture','cubic_lj','cubic_lj_mixture','cosine_squared_pair','cosine_squared_mixture',
        'dreiding_hydrogen_bonds','charmm_coulomb','smooth_lj','smooth_lj_mixture','spica_pairs'))
    if 'special_bonds' in data:
        if any(entry['style'] == 'periodic_images' and
               entry.get('pair',{}).get('style') not in ('ewald','pppm','dipole_ewald','dipole_pppm') for entry in entries):
            raise ValueError('finite periodic images do not support top-level molecular exclusions')
        spec = data['special_bonds']
        if (not isinstance(spec, dict) or not {'lj', 'coul'} & set(spec)
                or spec.keys() - {'lj', 'coul', 'bonds', 'pairs'}):
            raise ValueError('special_bonds requires lj or coul weights and optional additional bonds')
        edges = list(spec.get('bonds', []))
        for entry in entries:
            if entry['style'] in ('bonds', 'fene_bonds', 'morse_bonds','dreiding_hydrogen_bonds'):
                edges.extend(entry.get('bonds', []))
            elif entry['style'] in ('zero_bonds','mm3_bonds','typed_bonds','class2_bonds','expanded_fene_bonds','tabulated_bonds','gromos_bonds','quartic_exp_bonds','initial_length_bonds'):
                edges.extend(row[:-1] for row in entry.get('bonds', []))
        arguments = (edges,spec.get('lj',(1.,1.,1.)),spec.get('coul',(1.,1.,1.)))
        special = (DrudeSpecialBonds(*arguments,pairs=spec['pairs']) if 'pairs' in spec else SpecialBonds(*arguments))
        special._validate_ids(range(n))
        if not any(entry['style'] in pair_styles for entry in entries):
            raise ValueError('special_bonds requires a nonbonded pair potential')
    terms = []
    for entry in entries:
        params = dict(entry)
        name = params['style']
        if name=='e3b':
            from .e3b import E3B
            from .native import potential_spec
            if 'oxygen_type' in params:
                if 'waters' in params:raise ValueError('choose E3B waters or oxygen_type')
                params['waters']=E3B.waters_from_state(state,params.pop('oxygen_type'))
            params=potential_spec(potential_from_spec(params))
        if name=='initial_length_bonds' and 'reference_lengths' not in params:
            from .initial_bonds import InitialLengthBonds
            from .native import potential_spec
            arguments={key:value for key,value in params.items() if key!='style'}
            params=potential_spec(InitialLengthBonds.from_state(state,**arguments))
        if name=='chunk_springs' and 'reference' not in params:
            from .chunk_springs import ChunkSprings
            from .native import potential_spec
            arguments={key:value for key,value in params.items() if key!='style'}
            params=potential_spec(ChunkSprings.from_state(state,**arguments))
        if name=='gyration_spring' and params.get('target_radius') is None:
            from .gyration_spring import GyrationSpring
            from .native import potential_spec
            arguments={key:value for key,value in params.items() if key not in ('style','target_radius')}
            params=potential_spec(GyrationSpring.from_state(state,**arguments))
        if name=='density_mode_bias' and 'modes' in params:
            from .density_bias import DensityModeBias
            from .native import potential_spec
            if 'wavevector' in params:raise ValueError('density bias requires modes or wavevector, not both')
            arguments={key:value for key,value in params.items() if key not in ('style','modes')}
            params=potential_spec(DensityModeBias.from_cell(state.cell,params['modes'],**arguments))
        if name=='recenter' and params.get('reference_center') is None and any(value=='initial' for value in params.get('target',())):
            from .recenter import Recenter
            from .native import potential_spec
            arguments={key:value for key,value in params.items() if key not in ('style','reference_center')}
            params=potential_spec(Recenter.from_state(state,**arguments))
        if name=='particle_springs' and 'reference_positions' not in params:
            from .particle_springs import ParticleSprings
            from .native import potential_spec
            arguments={key:value for key,value in params.items() if key!='style'}
            params=potential_spec(ParticleSprings.from_state(state,**arguments))
        if name=='activation_schedule' and special is not None:raise ValueError('activation schedules require molecular exclusions inside the nested model')
        for field, value in params.items():
            if name=='activation_schedule' and field in ('model','after'):continue
            if name=='zero_pair' and field=='full':continue
            if name=='density_mode_bias' and field=='coordinates':continue
            if name=='group_torque_drive' and field=='torque':continue
            if name=='flow_momentum_constraint' and field=='directions':continue
            if name=='one_way_gate' and field=='direction':continue
            if name=='momentum_control' and field in ('linear','angular','rescale'):continue
            if name in ('temperature_rescale','berendsen_temperature','canonical_velocity_rescale','csld_temperature') and field in ('temperature','axes','remove_com'):continue
            if name in ('temperature_rescale','berendsen_temperature','canonical_velocity_rescale','csld_temperature') and field in ('final_temperature','ramp_steps') and value is None:continue
            if name=='flow_temperature_control' and field in ('control','flow','wrapped','origin_velocity'):continue
            if name=='cell_flow' and field in ('axial_rates','shear_rates','remap','particles'):continue
            if name in ('cell_oscillation','cell_polynomial','cell_schedule') and field in ('times','axial','tilt','reference_lengths','reference_tilts','periodic','remap','particles','volume_axes'):continue
            if name=='cell_deformation' and field in ('axial_rates','tilt_rates','remap','particles','reference_lengths','volume_axes'):continue
            if name=='berendsen_pressure' and field in ('axes','axis_controls','couple','final_pressure','ramp_steps','dilate_particles'):continue
            if name=='heat_drive' and field in ('rate','particle'):continue
            if name in ('self_propulsion','self_alignment') and field in ('mode','direction','dipole_frame'):continue
            if name=='recenter' and field in ('target','reference_center','units','shift_particles'):continue
            if name=='charge_dynamics' and field in ('damping_time','bath_seed'):continue
            if name=='mdr' and field in ('region_walls','wall_dt'):continue
            if name in ('intrinsic_torque','torque_override') and field=='torque':continue
            if name in ('force_override','average_force') and field=='force':continue
            if name in ('sphere_rotational_drag','cundall_damping') and field=='scale':continue
            if name=='attraction_field' and field in ('point','images'):continue
            if name=='group_spring' and (field=='point' or (field=='second_particles' and value is None)):continue
            if name=='group_pull' and (field=='axes' or (field in ('second_particles','direction') and value is None)):continue
            if name=='particle_springs' and field=='direction':continue
            if name=='chunk_springs' and field=='reference':continue
            if name=='eim' and field=='pairs':continue
            if name=='snap' and field in ('coefficients','elements','inner_parameters'):continue
            if name in ('e3b','bond_valence','bond_valence_vector','snap') and field=='images':continue
            if name in ('expression_bonds','expression_angles','expression_dihedrals') and field in ('coefficients','auto_offset'):
                continue
            if ((name in ('comb','comb3') and field in ('coulomb_mode','reduced_elements')) or
                    (name == 'reactive_polarization' and field in ('reactive','total_charge')) or
                    (name in ('charge_dynamics','scheduled_charges','covalent_images','rebo_images','airebo_images','meam_images') and field in ('model','total_charge'))):
                continue
            if name=='yaff_pairs' and field in ('model','energy_shift'):continue
            if name=='mdf_pairs' and field=='model':continue
            if name=='uf3' and field in ('pairs','triplets','units'):continue
            if name == 'radial_mixture' and field == 'pairs':
                continue
            if (name=='spica_angles' and field=='pairs') or (name=='spica_pairs' and field=='coefficients'):continue
            if name in ('tabulated_dihedrals','bend_weighted_dihedrals') and field=='project_mean':continue
            if (name=='cosine_squared_pair' and field=='wca') or (name=='cosine_squared_mixture' and field=='coefficients'):
                continue
            if name=='charmm_coulomb' and field=='implicit':continue
            if field in ('particles','tangential_stiffness','cutoff_min','resolution','force_derivatives','cutoff','rolling','twisting','slab_factor','coulomb_cutoff') and value is None:
                continue
            if field == 'twisting' and value == 'marshall':
                continue
            if name=='eam' and field=='array_backend':continue
            if field not in ('style', 'pair', 'activations', 'cutoff_function', 'symmetry_functions', 'image_special_bonds', 'electrostatics', 'polarization', 'walls', 'mode', 'damping', 'tangential', 'region', 'wall', 'expression', 'cutoff_mode', 'interpolation', 'search', 'mix', 'method', 'differentiation',
                             'neutralizing_background', 'special_bonds', 'elements', 'type_elements', 'records', 'library', 'parameters', 'atom_parameters', 'charge_method', 'summation', 'equilibrate_charges', 'enobonds', 'lgvdw', 'lj', 'torsion', 'limit_damping', 'lever_arm', 'history', 'axis', 'side', 'face', 'allow_periodic', 'virial_mode', 'include_charge_charge'):
                _numbers(value, f'{name}.{field}')
        if special is not None and name in pair_styles:
            nested = dict(params['electrostatics']) if name=='tip4p_charges' else None
            if nested is not None and nested.get('style')=='electric_field':
                terms.append(potential_from_spec(params))
                validate_topology(terms[-1],n)
                continue
            image = name=='periodic_images' or (nested is not None and nested.get('style')=='periodic_images')
            parent = nested if nested is not None else params
            target = dict(parent['pair']) if image else parent
            if nested is not None and image and target.get('style') not in ('ewald','pppm'):
                raise ValueError('finite TIP4P image sums require image-resolved molecular exclusions')
            if target.get('special_bonds') is not None:
                raise ValueError('choose top-level or per-interaction special_bonds')
            target['special_bonds'] = dict(bonds=special.bonds, lj=special.lj, coul=special.coul)
            if isinstance(special,DrudeSpecialBonds):
                target['special_bonds']['pairs'] = special.pairs
            if image:parent['pair']=target
            if nested is not None:params['electrostatics']=parent
        if params.get('style')=='cell_deformation' and params.get('reference_lengths') is None and (params.get('volume_axes') or any(len(row)==3 and row[1]=='erate' for key in ('axial_rates','tilt_rates') for row in params.get(key,()))):
            if state.cell is None:raise ValueError('deformation references require an initial cell')
            params['reference_lengths']=state.cell.lengths
        if params.get('style') in ('cell_oscillation','cell_polynomial','cell_schedule') and params.get('reference_lengths') is None:
            if state.cell is None:raise ValueError('cell oscillation references require an initial cell')
            params.update(reference_lengths=state.cell.lengths)
            params.setdefault('reference_tilts',state.cell.tilts);params.setdefault('periodic',state.cell.periodic);params.setdefault('start_step',state.step)
        term = potential_from_spec(params)
        validate_topology(term, n)
        terms.append(term)
    providers = [p for p in terms if getattr(p, 'equilibrates_charges', False)]
    if len(providers) > 1:
        raise ValueError('only one charge equilibration model may be used')
    for provider in providers:
        provider.validate_companions(terms)
    for provider in terms:
        if getattr(provider,'equilibrates_dipoles',False):
            provider.validate_companions(terms)
    from .charge_dynamics import charge_propagator
    charge_motion=charge_propagator(terms,state)
    if charge_motion is not None:state=charge_motion.initialize(state)
    thermostat = None
    if "thermostat" in data:
        spec = data["thermostat"]
        if not isinstance(spec, dict) or spec.get("style") not in ('langevin','langevin_drude'):
            raise ValueError("thermostat requires style 'langevin' or 'langevin_drude'")
        bath_class = DrudeLangevin if spec['style'] == 'langevin_drude' else Langevin
        thermostat = bath_class(**{key: value for key, value in spec.items() if key != "style"})
        thermostat._rows(state.ids)
        if thermostat.angmom is not None and state.semiaxes is None:
            raise ValueError('Langevin angmom requires ellipsoid angular momenta')
        if thermostat.omega and state.radii is None:
            raise ValueError('Langevin omega requires sphere radii and angular velocities')
    minimization = None
    if "minimize" in data:
        if not isinstance(data["minimize"], dict):
            raise ValueError("minimize must be an object containing convergence and search settings")
        minimization = MinimizationSettings(**data["minimize"])
        from .minimization import _validate_models
        _validate_models(terms,data.get('constraints'))
    npt = None
    if "npt" in data:
        if not isinstance(data["npt"], dict) or cell is None or thermostat is not None:
            raise ValueError("npt requires a settings object, a periodic box, and its own thermostat")
        npt = npt_from_spec(data["npt"])
        if isinstance(npt,AxisNPT):
            npt.validate_cell(cell)
        elif not all(cell.periodic):
            raise ValueError('npt requires a fully periodic box')
        if any(cell.tilts) and not isinstance(npt,TriclinicNPT):
            raise ValueError('tilted-cell NPT requires mode tri')
    nvt = None
    if "nvt" in data:
        if not isinstance(data["nvt"], dict) or cell is None or thermostat is not None or npt is not None:
            raise ValueError("nvt requires a settings object, a periodic box, and its own thermostat")
        nvt = NoseHoover(**data["nvt"])
    constraints = None
    if data.get('constraints') is not None:
        if not isinstance(data['constraints'],dict):
            raise ValueError('constraints must be an object with distances and convergence settings')
        constraints = Rattle(**data['constraints'])
        constraints.rows(state.ids)
        if npt is not None:
            raise ValueError('constraints support fixed-cell dynamics and minimization, without NPT')
    if constraints is not None and any(getattr(p,'moves_positions_before_force',False) for p in terms):raise ValueError('coordinate controls do not support RATTLE constraints')
    if any(getattr(p,'reflects_particles',False) for p in terms) and (constraints is not None or minimization is not None):
        raise ValueError('hard reflecting boundaries require unconstrained dynamics')
    if any(getattr(p,'updates_velocities_at_end',False) for p in terms) and (constraints is not None or minimization is not None):
        raise ValueError('end-of-step velocity operations require unconstrained dynamics')
    if any(getattr(term,'velocity_dependent',False) for term in terms):
        if state.radii is None and any(getattr(term,'requires_spheres',False) for term in terms):
            raise ValueError('velocity-dependent sphere models require sphere radii')
        if minimization is not None:
            _validate_models(terms,constraints)
    integrator=None
    if data.get('integrator') is not None:
        from .registered_integrators import builtin_from_spec
        integrator=builtin_from_spec(data['integrator']);integrator.validate_rows(n)
        body=getattr(integrator,'integrates_bodies',False)
        if state.cell is None or state.radii is not None or (state.semiaxes is None if body else state.semiaxes is not None) or any(control is not None for control in (thermostat,npt,nvt,constraints)):
            raise ValueError('built-in integration requires its declared point/body geometry, a fixed cell and exclusive integration control')
        if body:integrator.validate_state(state)
    return Run(state, tuple(terms), dt, steps, thermostat, minimization, npt, nvt, constraints=constraints,integrator=integrator)


def read_run(path):
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream,object_pairs_hook=_unique_fields)
        directory = Path(path).resolve().parent
        sources = [Path(path).resolve()]
        if isinstance(data,dict):
            system=data.get('system')
            if isinstance(system,dict):
                for name in ('file','template_file'):
                    if isinstance(system.get(name),str):sources.append((directory/system[name]).resolve())
            if 'system' in data:data=_resolve_system(data,directory)
            specs = data.get('potentials',())
            entries = ([dict(params,style=style) if isinstance(params,dict) else params for style,params in specs.items()]
                       if isinstance(specs,dict) else specs if isinstance(specs,list) else [])
            entries = [data.get('system')]+list(entries)
            for entry in entries:
                if isinstance(entry,dict):
                    entries.extend(entry[name] for name in ('wall','pair','reactive','polarization','electrostatics','model')
                        if isinstance(entry.get(name),dict))
                    for name in ('file','template_file','parameter_file','control_file','gaussian_file','library_file'):
                        if isinstance(entry.get(name),str):
                            path = (directory/entry[name]).resolve()
                            if name=='file' and entry.get('style')=='neural_network' and entry.get('format')=='n2p2':
                                settings = path/'input.nn' if path.is_dir() else path
                                sources.append(settings.resolve())
                                scaling = settings.parent/'scaling.data'
                                if scaling.is_file():sources.append(scaling.resolve())
                                sources.extend(p.resolve() for p in sorted(settings.parent.glob('weights.*.data')) if p.is_file())
                            else:
                                sources.append(path)
                    if entry.get('style')=='comb3' and isinstance(entry.get('file'),str) and 'library_file' not in entry:
                        library=(directory/entry['file']).parent/'lib.comb3'
                        if library.is_file():sources.append(library.resolve())
                    if entry.get('format')=='funcfl_alloy':
                        for row in entry.get('files',()):
                            if isinstance(row,(tuple,list)) and len(row)==2 and isinstance(row[1],str):
                                sources.append((directory/row[1]).resolve())
                    if entry.get('style') in ('tabulated_bonds','tabulated_angles','tabulated_dihedrals','bend_weighted_dihedrals'):
                        for row in entry.get('files',()):
                            if isinstance(row,(tuple,list)) and len(row)==3 and isinstance(row[1],str):
                                sources.append((directory/row[1]).resolve())
        from dataclasses import replace
        return replace(_parse(_resolve_files(data,directory)),source_paths=tuple(sources))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
