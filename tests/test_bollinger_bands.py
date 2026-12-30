import pytest

from open_quant_utils import bollinger_bands


def test_population_bands():
    assert bollinger_bands([1, 3, 7], 2, 1.5) == [(0.5, 2, 3.5), (2, 5, 8)]
    assert bollinger_bands([4] * 20) == [(4, 4, 4)]
    assert bollinger_bands([2], 1) == [(2, 2, 2)]


@pytest.mark.parametrize("period", [0, -1, 3, 1.5, True])
def test_bad_period(period):
    with pytest.raises(ValueError):
        bollinger_bands([1, 2], period)


@pytest.mark.parametrize("width", [0, -1, float("nan"), float("inf")])
def test_bad_width(width):
    with pytest.raises(ValueError):
        bollinger_bands([1, 2], 2, width)
