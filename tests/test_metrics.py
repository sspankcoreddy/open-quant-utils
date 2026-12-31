import pytest
from open_quant_utils import (
    annualized_volatility,
    position_size,
    rolling_z_score,
    sharpe_ratio,
    vwap,
)


def test_position_size_basic() -> None:
    assert position_size(10_000, 0.01, 100.0, 95.0) == pytest.approx(20.0)


def test_position_size_invalid_stop() -> None:
    with pytest.raises(ValueError):
        position_size(10_000, 0.01, 100.0, 100.0)


def test_rolling_z_score_population_windows() -> None:
    assert rolling_z_score([1, 2, 3, 1], 3) == pytest.approx([1.22474487139, -1.22474487139])


def test_rolling_z_score_default_period() -> None:
    assert rolling_z_score([0.0] * 19 + [1.0]) == pytest.approx([19 ** 0.5])


@pytest.mark.parametrize("period", [-1, 0, 1, 4, 2.5, True])
def test_rolling_z_score_invalid_period(period: int) -> None:
    with pytest.raises(ValueError):
        rolling_z_score([1, 2, 3], period)


def test_rolling_z_score_constant_later_window() -> None:
    with pytest.raises(ValueError, match="zero variance"):
        rolling_z_score([1, 2, 2], 2)


def test_annualized_volatility_basic() -> None:
    returns = [0.01, -0.02, 0.03, 0.0]
    # sample stdev([0.01, -0.02, 0.03, 0.0]) = sqrt(0.0013 / 3)
    assert annualized_volatility(returns) == pytest.approx(0.020816659994661327 * (252 ** 0.5))
    assert annualized_volatility(returns, periods_per_year=12) == pytest.approx(
        0.020816659994661327 * (12 ** 0.5)
    )


@pytest.mark.parametrize("returns", [[], [0.01]])
def test_annualized_volatility_too_few_returns(returns: list[float]) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        annualized_volatility(returns)


@pytest.mark.parametrize("periods", [0, -252, 252.5, True])
def test_annualized_volatility_invalid_periods(periods: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        annualized_volatility([0.01, 0.02], periods_per_year=periods)


def test_sharpe_ratio_basic() -> None:
    returns = [0.01, 0.02, 0.03]
    # Mean 0.02 and sample standard deviation 0.01 give a periodic ratio of 2.
    assert sharpe_ratio(returns) == pytest.approx(2 * (252 ** 0.5))


def test_sharpe_ratio_with_periodic_risk_free_rate() -> None:
    # Mean excess return -0.005, sample standard deviation 0.01, annualization factor 2.
    assert sharpe_ratio(
        [0.01, 0.02, 0.03], risk_free_rate=0.025, periods_per_year=4
    ) == pytest.approx(-1.0)


def test_sharpe_ratio_zero_mean() -> None:
    assert sharpe_ratio([-0.01, 0.01], periods_per_year=1) == pytest.approx(0.0)


@pytest.mark.parametrize("returns", [[], [0.01]])
def test_sharpe_ratio_too_few_returns(returns: list[float]) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        sharpe_ratio(returns)


def test_sharpe_ratio_zero_standard_deviation() -> None:
    with pytest.raises(ValueError, match="zero standard deviation"):
        sharpe_ratio([0.02, 0.02])


@pytest.mark.parametrize("periods", [0, -252, 252.5, True])
def test_sharpe_ratio_invalid_periods(periods: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        sharpe_ratio([0.01, 0.02], periods_per_year=periods)


def test_vwap_weights_by_volume() -> None:
    assert vwap([10.0, 20.0, 30.0], [1.0, 1.0, 2.0]) == pytest.approx(22.5)


def test_vwap_ignores_zero_volume_entry() -> None:
    assert vwap([10.0, 99.0], [5.0, 0.0]) == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("prices", "volumes"),
    [([1.0, 2.0], [1.0]), ([1.0, 2.0], [2.0, -1.0]), ([1.0], [0.0]), ([], [])],
)
def test_vwap_invalid_input(prices: list[float], volumes: list[float]) -> None:
    with pytest.raises(ValueError):
        vwap(prices, volumes)
