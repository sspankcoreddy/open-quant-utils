import pytest

from open_quant_utils import relative_strength_index


def test_rsi_seeds_with_mean_changes_then_uses_wilder_smoothing() -> None:
    # Gains:losses start at 3:1. After a loss and a gain they are 6:5 and 3:1.
    prices = [10, 11, 10, 12, 11, 13]
    assert relative_strength_index(prices, 3) == pytest.approx([75, 600 / 11, 75])


def test_rsi_default_needs_fourteen_changes() -> None:
    assert relative_strength_index([10.0, 11.0] * 7 + [10.0]) == pytest.approx([50.0])


def test_period_one_only_considers_the_latest_change() -> None:
    assert relative_strength_index([1e20, 2.0, 1.0, 3.0], 1) == [0.0, 0.0, 100.0]


@pytest.mark.parametrize(
    ("prices", "expected"),
    [
        ([1, 2, 3, 4], [100.0, 100.0]),
        ([4, 3, 2, 1], [0.0, 0.0]),
        ([3, 3, 3, 3], [100.0, 100.0]),
    ],
)
def test_rsi_limits(prices: list[float], expected: list[float]) -> None:
    assert relative_strength_index(prices, 2) == expected


@pytest.mark.parametrize("period", [-1, 0, True, 1.5, 3])
def test_rsi_invalid_period(period: int) -> None:
    with pytest.raises(ValueError):
        relative_strength_index([1, 2, 3], period)


@pytest.mark.parametrize(
    "prices", [[], [1, float("nan")], [float("inf"), 2], [1, True], [1, "2"], [-1e308, 1e308]]
)
def test_rsi_invalid_prices(prices: list[float]) -> None:
    with pytest.raises(ValueError):
        relative_strength_index(prices, 1)
