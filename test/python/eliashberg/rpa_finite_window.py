"""Analytic one-level checks for the RPA vertices and the Matsubara gap kernel."""
import numpy as np

from triqs.gfs import Gf, MeshImFreq, MeshProduct
from triqs_tprf import lattice
from triqs_tprf.ParameterCollection import ParameterCollection
from triqs_tprf.utilities import create_eliashberg_ingredients, create_g0_wk_for_test_model


def test_rpa_signs():
    # At zero energy chi0(0) = -f'(0) = beta/4 per spin.
    p = ParameterCollection(dim=1, norb=1, t=0., mu=0., beta=2., U=1.,
                            Up=0., J=0., Jp=0., nk=1, nw=64)
    rpa = create_eliashberg_ingredients(p)
    zero = (p.nw - 1, 0, 0, 0, 0, 0)
    np.testing.assert_allclose(rpa.chi_m.data[zero], 1., atol=1e-12, rtol=0)
    np.testing.assert_allclose(rpa.chi_d.data[zero], 1/3, atol=1e-12, rtol=0)
    np.testing.assert_allclose(rpa.gamma.data[zero], 2 + 3 - 1/3, atol=1e-12, rtol=0)


def test_finite_window_product():
    # This even trial gap grows across the sampled window. Extrapolating
    # G Delta G from its last few points used to reverse the contact sign.
    beta, n, energy = 116., 64, 7.
    p = ParameterCollection(dim=1, norb=1, t=0., mu=0., beta=beta, nk=1, nw=n)
    g = create_g0_wk_for_test_model(p)
    kmesh = g.mesh.components[1]
    w = (2 * np.arange(-n, n) + 1) * np.pi / beta
    gap = g.copy()
    gap.data[:, 0, 0, 0] = (w**2 / (w**2 + energy**2))**2
    f = w**2 / (w**2 + energy**2)**2

    # Gamma = 2 + 2 delta_{nu,0}: the dynamic piece acts pointwise in frequency.
    dynamic = Gf(mesh=MeshProduct(MeshImFreq(beta, "Boson", n), kmesh), target_shape=[1]*4)
    dynamic.data[:] = 0.
    dynamic.data[n-1] = 2.
    constant = Gf(mesh=kmesh, target_shape=[1]*4)
    constant.data[:] = 2.
    dyn_tr, const_r = lattice.dynamic_and_constant_to_tr(dynamic, constant)
    contact = lattice.eliashberg_product_fft_constant(const_r, g, gap)
    full = lattice.eliashberg_product_fft(dyn_tr, const_r, g, gap)
    np.testing.assert_allclose(contact.data, -f.sum()/beta, atol=1e-8, rtol=0)
    np.testing.assert_allclose(full.data[:, 0, 0, 0], -(f.sum() + f)/beta, atol=1e-8, rtol=0)


if __name__ == "__main__":
    test_rpa_signs()
    test_finite_window_product()
