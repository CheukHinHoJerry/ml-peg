"""Tests for the optional FourierD3 dispersion backend."""

from __future__ import annotations

from ase import Atoms
from ase.build import bulk, fcc111, molecule
import numpy as np
import pytest

from ml_peg.models.models import SumCalc

pytest.importorskip("fourierd3")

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
    pytest.importorskip("torch_dftd")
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


def test_small_vacuum_warns():
    """A slab whose vacuum lets periodic images interact warns."""
    with pytest.warns(UserWarning, match="vacuum"):
        _results(_d3(backend="fourierd3"), fcc111("Cu", size=(2, 2, 3), vacuum=2.0))


def test_free_energy():
    """The correction reports free_energy, which Nose-Hoover MD needs."""
    atoms = _cu()
    atoms.calc = _d3(backend="fourierd3")
    energy = atoms.get_potential_energy()
    assert atoms.get_potential_energy(force_consistent=True) == energy


def _strained_cu():
    """Return the Cu cell strained by 2 %, which keeps its species and mesh."""
    atoms = _cu()
    atoms.set_cell(atoms.cell[:] * 1.02, scale_atoms=True)
    return atoms


@pytest.mark.parametrize("build", [_triclinic, _strained_cu])
def test_reused_for_new_structure(build):
    """A reused calculator matches a fresh one after the structure changes."""
    calc = _d3(backend="fourierd3")
    _results(calc, _cu())
    reused = _results(calc, build())
    fresh = _results(_d3(backend="fourierd3"), build())
    assert reused[0] == pytest.approx(fresh[0], abs=1e-6)
    np.testing.assert_allclose(reused[1], fresh[1], atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "fourierd3", "damping": "zero"},
        {"backend": "fourierd3", "cutoff": 20.0},
        {"backend": "dftd4"},
        {"mesh_spacing": 0.5},
    ],
)
def test_invalid_settings(kwargs):
    """Unsupported damping, a cutoff, an unknown backend or unused settings raise."""
    with pytest.raises(ValueError):
        _d3(**kwargs)


@pytest.mark.parametrize(
    "atoms",
    [
        molecule("H2O"),
        Atoms("Cu", cell=[[3, 0, 0], [0, 3, 0], [3, 3, 0]], pbc=True),
    ],
)
def test_no_cell_volume(atoms):
    """A structure without a cell, or with a flat one, raises."""
    with pytest.raises(ValueError, match="non-zero volume"):
        _results(_d3(backend="fourierd3"), atoms)
