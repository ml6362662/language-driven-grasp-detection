import pytest

from sgf_grasp.summarize import harmonic_mean


def test_harmonic_mean() -> None:
    assert harmonic_mean(0.5, 0.25) == pytest.approx(1.0 / 3.0)
    assert harmonic_mean(0.0, 0.0) == 0.0
