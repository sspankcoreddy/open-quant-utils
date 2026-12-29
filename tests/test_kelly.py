import pytest
from open_quant_utils import kelly_criterion


@pytest.mark.parametrize(
    ("win_rate", "payoff_ratio", "expected"),
    [(0.6, 1.0, 0.2), (0.5, 2.0, 0.25), (0.4, 1.0, -0.2), (0.0, 2.0, -0.5), (1.0, 2.0, 1.0)],
)
def test_kelly_criterion(win_rate: float, payoff_ratio: float, expected: float) -> None:
    assert kelly_criterion(win_rate, payoff_ratio) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("win_rate", "payoff_ratio"),
    [(-0.1, 1.0), (1.1, 1.0), (0.5, 0.0), (0.5, -1.0)],
)
def test_kelly_criterion_invalid_input(win_rate: float, payoff_ratio: float) -> None:
    with pytest.raises(ValueError):
        kelly_criterion(win_rate, payoff_ratio)
