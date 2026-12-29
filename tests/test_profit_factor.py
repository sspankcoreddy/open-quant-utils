import pytest
from open_quant_utils import profit_factor


@pytest.mark.parametrize(
    ("trade_pnls", "expected"),
    [([100.0, -50.0, 50.0, -25.0], 2.0), ([10.0, 0.0, -20.0], 0.5), ([-5.0], 0.0)],
)
def test_profit_factor(trade_pnls: list[float], expected: float) -> None:
    assert profit_factor(trade_pnls) == pytest.approx(expected)


@pytest.mark.parametrize("trade_pnls", [[], [10.0, 5.0], [0.0]])
def test_profit_factor_invalid_input(trade_pnls: list[float]) -> None:
    with pytest.raises(ValueError):
        profit_factor(trade_pnls)
