"""Tests for the calculator layer (codes, bounds, Monte Carlo, thresholds). Each mirrors a reported check."""
import numpy as np, pytest
from learnmem import codes, smallr, calculator
from learnmem.bounds import cs_bound, mu_upper_genie, mu_lower_exact

def test_code_parameters():
    assert codes.params(codes.bb_code('[[72,12,6]]'))[:2] == (72, 12)
    assert codes.params(codes.bb_code('[[144,12,12]]'))[:2] == (144, 12)
    for d in (3, 5):
        for t in (codes.rotated_surface(d), codes.xzzx_surface(d)):
            smallr.check(t); assert codes.params(t)[:2] == (d * d, 1)
    smallr.check(codes.random_layer(codes.bb_code('[[24,8]]')))

def test_bounds_sandwich_exact_small_bb():
    """lower (variational CS) <= exact <= genie upper, small deformed BB code under strong dephasing bias"""
    tup = codes.random_layer(codes.bb_code('[[18,8]]'), seed=0); c = smallr.make(tup); L = c.letters(8, 3); c.prepare(L)
    lam = (0.3, 0.3, 0.95); mu = c.mu(lam)[0]
    lo = mu_lower_exact(c, L, lam, beta=1.5); up = mu_upper_genie(c, L, lam, nx=150)[1]
    assert lo <= mu + 1e-9 and mu <= up and (mu - lo) / mu < 0.06

def test_mc_reproduces_exact_bound():
    pytest.importorskip('numba')
    from learnmem.mc import code_arrays, letter_paulis, logG_bound
    tup = codes.random_layer(codes.bb_code('[[24,8]]'), seed=0); c = smallr.make(tup); lam = (0.3, 0.3, 0.95)
    (x, z), = calculator._letters_unpacked(tup, 1, 5)
    ex = cs_bound(c, (smallr.pack(x)[0], smallr.pack(z)[0]), lam, beta=1.5)
    a, e, ti = logG_bound(letter_paulis(x, z), code_arrays(*tup[0]), lam, beta=1.5, nsteps=8000, nchains=64, seed=1)
    assert abs(a - ex) < 0.15 and abs(ti - ex) < 0.15

def test_xzzx_beats_css_under_bias():
    t_css = calculator.threshold(codes.rotated_surface(3), ('bias', 0.95), nsig=4)
    t_xzzx = calculator.threshold(codes.xzzx_surface(3), ('bias', 0.95), nsig=4)
    assert t_xzzx < 0.513 < t_css                    # 0.405 vs Bell 0.513 vs 0.634

def test_device_report_ordering():
    r = calculator.device_report(260.0, 145.0)
    assert r['tau_bell'] < r['tau_ideal_random_code'] <= r['tau_limit'] * 1.0001
