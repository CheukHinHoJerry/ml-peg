"""Tests for the optional FourierD3 dispersion backend."""

from __future__ import annotations

from ase.build import bulk, fcc111, molecule
import numpy as np
import pytest

from ml_peg.models.models import SumCalc

pytest.importorskip("fourierd3")
pytest.importorskip("torch_dftd")

# FourierD3 sums D3 to convergence with a smooth CN, while torch-dftd stops at
# 40 Bohr, which misses ~3 meV/atom of the C6 tail in bulk Cu. These tolerances are
# estimates from that tail, to be confirmed by CI.
ENERGY_TOL = 5e-3  # eV/atom
FORCE_TOL = 2e-2  # eV/A
STRESS_TOL = 1e-3  # eV/A^3


def _d3(**dispersion_kwargs):
    """Return the D3 correction alone, as ML-PEG adds it to a model."""
    return SumCalc(dispersion_kwargs=dispersion_kwargs).add_d3_calculator([])


def _results(calc, atoms):
    """Return the energy per atom, forces and stress of `atoms` from `calc`."""
    atoms = atoms.copy()
    atoms.calc = calc
    energy = atoms.get_potential_energy() / len(atoms)
    stress = atoms.get_stress() if atoms.pbc.all() else None
    return energy, atoms.get_forces(), stress


def _cu():
    """Return a rattled 32-atom fcc Cu cell."""
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    atoms.rattle(0.05, seed=0)
    return atoms


def _triclinic():
    """Return a rattled, sheared 54-atom NaCl cell."""
    atoms = bulk("NaCl", "rocksalt", a=5.64).repeat(3)
    shear = np.array([[1.0, 0.04, 0.0], [0.0, 0.97, 0.06], [0.02, 0.0, 1.03]])
    atoms.set_cell(atoms.cell.array @ shear, scale_atoms=True)
    atoms.rattle(0.05, seed=1)
    return atoms


@pytest.mark.parametrize("build", [_cu, _triclinic])
def test_matches_torch_dftd(build):
    """FourierD3 agrees with the default torch-dftd D3(BJ) on periodic cells."""
    atoms = build()
    ref = _results(_d3(), atoms)
    new = _results(_d3(backend="fourierd3"), atoms)
    assert new[0] == pytest.approx(ref[0], abs=ENERGY_TOL)
    np.testing.assert_allclose(new[1], ref[1], atol=FORCE_TOL)
    np.testing.assert_allclose(new[2], ref[2], atol=STRESS_TOL)


def test_slab_uses_periodic_copy():
    """A slab gives the same result as FourierD3 on a fully periodic copy."""
    from fourierd3 import FourierD3ASECalculator

    slab = fcc111("Cu", size=(2, 2, 3), vacuum=10.0)
    slab.rattle(0.05, seed=2)
    periodic = slab.copy()
    periodic.pbc = True
    direct = FourierD3ASECalculator(device="cpu", mesh_spacing=0.8, c6tol=0.1)
    ref = _results(direct, periodic)
    new = _results(_d3(backend="fourierd3"), slab)
    assert new[0] == pytest.approx(ref[0], abs=1e-6)
    np.testing.assert_allclose(new[1], ref[1], atol=1e-6)


def test_rebuilt_for_new_structure():
    """A reused calculator matches a fresh one after the species and cell change."""
    calc = _d3(backend="fourierd3")
    _results(calc, _cu())
    reused = _results(calc, _triclinic())
    fresh = _results(_d3(backend="fourierd3"), _triclinic())
    assert reused[0] == pytest.approx(fresh[0], abs=1e-6)
    np.testing.assert_allclose(reused[1], fresh[1], atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "fourierd3", "damping": "zero"},
        {"backend": "fourierd3", "cutoff": 20.0},
        {"backend": "dftd4"},
    ],
)
def test_invalid_settings(kwargs):
    """Unsupported damping, a cutoff or an unknown backend raise."""
    with pytest.raises(ValueError):
        _d3(**kwargs)


def test_molecule_without_cell():
    """A structure without a 3D cell raises."""
    with pytest.raises(ValueError, match="non-zero volume"):
        _results(_d3(backend="fourierd3"), molecule("H2O"))
