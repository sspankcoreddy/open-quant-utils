import pytest
from open_quant_utils import risk_reward_ratio


@pytest.mark.parametrize(
    ("entry_price", "stop_price", "target_price", "expected"),
    [(100.0, 95.0, 115.0, 3.0), (200.0, 220.0, 160.0, 2.0), (100.0, 90.0, 120.0, 2.0), (50.0, 55.0, 40.0, 2.0)],
)
def test_risk_reward_ratio(entry_price: float, stop_price: float, target_price: float, expected: float) -> None:
    assert risk_reward_ratio(entry_price, stop_price, target_price) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("entry_price", "stop_price", "target_price"),
    [(100.0, 95.0, 90.0), (100.0, 110.0, 120.0), (100.0, 100.0, 110.0), (100.0, 90.0, 100.0), (100.0, 100.0, 100.0)],
)
def test_risk_reward_ratio_invalid_input(entry_price: float, stop_price: float, target_price: float) -> None:
    with pytest.raises(ValueError):
        risk_reward_ratio(entry_price, stop_price, target_price)
