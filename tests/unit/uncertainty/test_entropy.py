from __future__ import annotations

import numpy as np
import pytest

from loan_ai.uncertainty.entropy import compute_predictive_entropy, max_entropy


def test_entropy_zero_at_extremes() -> None:
    entropy = compute_predictive_entropy(np.array([0.0, 1.0]))

    assert entropy == pytest.approx([0.0, 0.0], abs=1e-9)


def test_entropy_maximal_at_half() -> None:
    entropy = compute_predictive_entropy(np.array([0.5]))

    assert entropy[0] == pytest.approx(np.log(2))


def test_entropy_symmetric_around_half() -> None:
    entropy = compute_predictive_entropy(np.array([0.3, 0.7]))

    assert entropy[0] == pytest.approx(entropy[1])


def test_entropy_in_bits_when_base_2() -> None:
    entropy = compute_predictive_entropy(np.array([0.5]), base=2)

    assert entropy[0] == pytest.approx(1.0)


def test_max_entropy_matches_ln2_by_default() -> None:
    assert max_entropy() == pytest.approx(np.log(2))


def test_max_entropy_is_one_bit_when_base_2() -> None:
    assert max_entropy(base=2) == pytest.approx(1.0)
