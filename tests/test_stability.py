import numpy as np
from validation.stability import population_stability_index

def test_psi_is_near_zero_for_same_distribution():
    x = np.linspace(0, 1, 500)
    assert population_stability_index(x, x) < 0.01

def test_psi_increases_for_shifted_distribution():
    rng = np.random.default_rng(4)
    ref = rng.normal(0, 1, 1000)
    shifted = rng.normal(2, 1, 1000)
    assert population_stability_index(ref, shifted) > 0.1
