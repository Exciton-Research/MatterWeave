"""Registered native integration algorithms and their portable phase factories."""

from .integrators import CustomIntegrator


class RegisteredIntegrator(CustomIntegrator):
    """Shared marker for native algorithms reconstructed from their parameters."""


def builtin_from_spec(spec):
    if isinstance(spec,dict) and spec.get('style')=='tfmc':
        from .tfmc import tfmc_from_spec
        return tfmc_from_spec(spec)
    if isinstance(spec,dict) and spec.get('style')=='prony_langevin':
        from .prony_langevin import prony_from_spec
        return prony_from_spec(spec)
    if isinstance(spec,dict) and spec.get('style') in ('force_free','displacement_limited'):
        from .verlet_integrators import verlet_from_spec
        return verlet_from_spec(spec)
    if isinstance(spec,dict) and spec.get('style')=='isokinetic':
        from .isokinetic import isokinetic_from_spec
        return isokinetic_from_spec(spec)
    if isinstance(spec,dict) and spec.get('style')=='gjf':
        from .gjf import gjf_from_spec
        return gjf_from_spec(spec)
    if isinstance(spec,dict) and spec.get('style')=='baoab':
        from .baoab import baoab_from_spec
        return baoab_from_spec(spec)
    if isinstance(spec,dict) and spec.get('style')=='gle':
        from .generalized_langevin import gle_from_spec
        return gle_from_spec(spec)
    if isinstance(spec,dict) and spec.get('style')=='ffl':
        from .fast_forward_langevin import ffl_from_spec
        return ffl_from_spec(spec)
    from .brownian import brownian_from_spec
    return brownian_from_spec(spec)


def builtin_from_phase(name,state):
    if name=='matterweave.tfmc-v1':
        from .tfmc import tfmc_from_phase
        return tfmc_from_phase(name,state)
    if name=='matterweave.prony-langevin-v1':
        from .prony_langevin import prony_from_phase
        return prony_from_phase(name,state)
    if name in ('matterweave.force-free-v1','matterweave.displacement-limit-v1'):
        from .verlet_integrators import verlet_from_phase
        return verlet_from_phase(name,state)
    if name=='matterweave.isokinetic-v1':
        from .isokinetic import isokinetic_from_phase
        return isokinetic_from_phase(name,state)
    if name=='matterweave.gjf-v1':
        from .gjf import gjf_from_phase
        return gjf_from_phase(name,state)
    if name=='matterweave.baoab-v1':
        from .baoab import baoab_from_phase
        return baoab_from_phase(name,state)
    if name=='matterweave.gle-v1':
        from .generalized_langevin import gle_from_phase
        return gle_from_phase(name,state)
    if name=='matterweave.ffl-v1':
        from .fast_forward_langevin import ffl_from_phase
        return ffl_from_phase(name,state)
    from .brownian import brownian_from_phase
    return brownian_from_phase(name,state)
