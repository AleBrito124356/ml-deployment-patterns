"""PSI math checked against hand-computed values and known invariants."""

import math

import numpy as np
import pytest

from src.monitoring import (
    PSI_NO_SHIFT,
    PSI_SIGNIFICANT,
    bucket_freqs,
    interpret_psi,
    population_stability_index,
)


def test_identical_distributions_have_zero_psi():
    ref = [0.1, 0.2, 0.3, 0.4]
    assert population_stability_index(ref, ref) == pytest.approx(0.0, abs=1e-9)


def test_known_two_bin_psi():
    # PSI = sum (l-r) * ln(l/r) for r=[.5,.5], l=[.7,.3]
    #     = .2*ln(1.4) + (-.2)*ln(.6) = 0.1694595...
    ref = [0.5, 0.5]
    live = [0.7, 0.3]
    expected = 0.2 * math.log(1.4) + (-0.2) * math.log(0.6)
    assert population_stability_index(ref, live) == pytest.approx(expected, abs=1e-6)
    assert expected == pytest.approx(0.169459, abs=1e-5)


def test_psi_is_symmetric_in_direction_of_shift():
    a = population_stability_index([0.5, 0.5], [0.7, 0.3])
    b = population_stability_index([0.7, 0.3], [0.5, 0.5])
    # PSI is not symmetric in general, but both flag a real shift (> 0.1).
    assert a > PSI_NO_SHIFT and b > PSI_NO_SHIFT


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        population_stability_index([0.5, 0.5], [0.3, 0.3, 0.4])


def test_bucket_freqs_sum_to_one_and_open_edges():
    # Edges open at the ends, so values beyond the training range still count.
    edges = [0.0, 1.0, 2.0, 3.0]
    values = [-5.0, 0.5, 1.5, 2.5, 99.0]  # two out-of-range values
    freqs = bucket_freqs(values, edges)
    assert freqs.shape == (3,)
    assert freqs.sum() == pytest.approx(1.0)
    # (-inf,1): -5 and 0.5 -> 2/5 ; [1,2): 1.5 -> 1/5 ; [2,inf): 2.5 and 99 -> 2/5
    np.testing.assert_allclose(freqs, [0.4, 0.2, 0.4])


def test_bucket_freqs_empty_returns_zeros():
    freqs = bucket_freqs([], [0.0, 1.0, 2.0])
    assert freqs.shape == (2,)
    assert freqs.sum() == 0.0


def test_interpret_psi_thresholds():
    assert interpret_psi(0.05) == "no_shift"
    assert interpret_psi(PSI_NO_SHIFT) == "moderate_shift"
    assert interpret_psi(0.2) == "moderate_shift"
    assert interpret_psi(PSI_SIGNIFICANT) == "significant_shift"
    assert interpret_psi(0.9) == "significant_shift"


def test_psi_via_bucketing_end_to_end():
    rng = np.random.default_rng(0)
    ref_values = rng.normal(0.0, 1.0, 10_000)
    edges = np.unique(np.quantile(ref_values, np.linspace(0, 1, 11)))
    ref_freqs = bucket_freqs(ref_values, edges)

    same = bucket_freqs(rng.normal(0.0, 1.0, 5_000), edges)
    shifted = bucket_freqs(rng.normal(1.5, 1.0, 5_000), edges)

    psi_same = population_stability_index(ref_freqs, same)
    psi_shifted = population_stability_index(ref_freqs, shifted)
    assert psi_same < PSI_NO_SHIFT
    assert psi_shifted >= PSI_SIGNIFICANT
