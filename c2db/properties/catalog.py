"""Reviewed scalar C2DB targets. Unknown numeric columns are never auto-trained."""
import math

SOURCE = 'https://c2db.fysik.dtu.dk/help'


def scalar(key, unit, family, note=''):
    return dict(keys=[key], transform='identity', unit=unit, family=family, note=note)


TARGETS = {
    'hform': scalar('hform', 'eV/atom', 'thermodynamic', 'C2DB elemental references; preserve signed values.'),
    'ehull': scalar('ehull', 'eV/atom', 'thermodynamic', 'C2DB reference hull; preserve signed values, no clipping.'),
    'workfunction': scalar('workfunction', 'eV', 'electronic', 'Average of two surfaces if a finite dipole is present.'),
    'gap': scalar('gap', 'eV', 'electronic', 'PBE; retain metals with zero gap.'),
    'gap_dir': scalar('gap_dir', 'eV', 'electronic', 'Direct PBE gap; not the fundamental gap.'),
    'efermi': scalar('efermi', 'eV', 'electronic', 'PBE Fermi level relative to vacuum, not raw VASP E-fermi.'),
    'cbm': scalar('cbm', 'eV', 'electronic', 'PBE CBM relative to vacuum; missing values are not zeros.'),
    'vbm': scalar('vbm', 'eV', 'electronic', 'PBE VBM relative to vacuum; missing values are not zeros.'),
    'cbm_evac': scalar('cbm_evac', 'eV', 'electronic', 'PBE CBM relative to average vacuum; keep separate from cbm.'),
    'vbm_evac': scalar('vbm_evac', 'eV', 'electronic', 'PBE VBM relative to average vacuum; keep separate from vbm.'),
    'E_B': scalar('E_B', 'eV', 'optical', 'BSE exciton binding energy; coverage may be small.'),
    'P_spontaneous_norm': scalar('P_spontaneous_norm', 'pC/m', 'polarization', 'Magnitude of spontaneous polarization.'),
    'J': scalar('J', 'meV', 'magnetic', 'Nearest-neighbor exchange coupling under the C2DB convention.'),
    'A': scalar('A', 'meV', 'magnetic', 'C2DB out-of-plane single-ion anisotropy parameter.'),
    'lam': scalar('lam', 'meV', 'magnetic', 'C2DB out-of-plane anisotropic exchange parameter.'),
    'abs_magmom_per_atom': dict(keys=['magmom'], transform='abs_per_atom', unit='mu_B/atom', family='magnetic',
        note='Derived |total cell moment| / number of atoms; NOT the average local moment and NOT AFM order.'),
    'abs_dipole_per_atom': dict(keys=['dipz'], transform='abs_per_atom', unit='e Angstrom/atom', family='polarization',
        note='Derived |slab-normal cell dipole| / number of atoms; no signed Cartesian-component regression.'),
}

# Each electronic-structure method is an independent target and an independent checkpoint.
for method in ('hse', 'gw', 'u'):
    for name in ('gap', 'gap_dir', 'cbm', 'vbm', 'efermi'):
        key = name + '_' + method
        TARGETS[key] = scalar(key, 'eV', 'electronic_' + method,
                             'Separate method-specific target; never merged with PBE or another method.')

# The full trace is invariant to rotating the structure, unlike a fixed x/y/z component.
for suffix in ('', '_el', '_lat'):
    name = 'alpha_trace_mean' + suffix
    TARGETS[name] = dict(keys=['alpha' + a + suffix for a in 'xyz'], transform='mean', unit='Angstrom',
                        family='polarizability', note='Derived trace(alpha)/3; requires all three diagonal components.')

DEFERRED = {
    'energy': 'Raw total energy: extensive and reference-dependent; not mixed with hform.',
    'evac': 'Absolute potential reference rather than a gauge-independent target; use workfunction.',
    'evacdiff': 'Signed surface ordering needs a dedicated convention; not auto-trained.',
    'magmom': 'Signed cell moment replaced by the explicitly named abs_magmom_per_atom target.',
    'dipz': 'Signed Cartesian component replaced by abs_dipole_per_atom.',
    'area': 'Geometry-derived descriptor, not an electronic/thermodynamic pretraining task.',
    'thickness': 'Geometry-derived descriptor, not included in the property benchmark.',
    'dyn_stab': 'Classification needs a separate loss/metrics protocol.',
    'is_magnetic': 'Classification needs a separate loss/metrics protocol.',
    'is_ferroelectric': 'Classification needs a separate loss/metrics protocol.',
    'emass_cbm': 'Effective-mass sign, direction and normalization must be verified first.',
    'emass_vbm': 'Effective-mass sign, direction and normalization must be verified first.',
    'dE_zx': 'Directional anisotropy needs an explicit frame and rotation treatment.',
    'dE_zy': 'Directional anisotropy needs an explicit frame and rotation treatment.',
}


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def value_for(data, spec, natoms):
    values = [data.get(k) for k in spec['keys']]
    if not all(finite_number(v) for v in values):
        return None
    if spec['transform'] == 'identity':
        return float(values[0])
    if spec['transform'] == 'abs_per_atom':
        if natoms <= 0:
            raise ValueError('Invalid atom count')
        return abs(float(values[0])) / natoms
    if spec['transform'] == 'mean':
        return sum(float(v) / len(values) for v in values)
    raise ValueError('Unknown target transform')
