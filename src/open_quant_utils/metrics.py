from __future__ import annotations

from itertools import pairwise
from math import isfinite, sqrt
from statistics import mean, pstdev, stdev


def position_size(
    account_equity: float,
    risk_fraction: float,
    entry_price: float,
    stop_price: float,
) -> float:
    "Return unit size for a fixed-fractional risk budget."
    if account_equity <= 0:
        raise ValueError("account_equity must be positive")
    if not (0 < risk_fraction < 1):
        raise ValueError("risk_fraction must be between 0 and 1")
    risk_per_unit = abs(entry_price - stop_price)
    if risk_per_unit == 0:
        raise ValueError("entry_price and stop_price must differ")
    return (account_equity * risk_fraction) / risk_per_unit


def rolling_z_score(values: list[float], period: int = 20) -> list[float]:
    """Return the last value's population z-score for each complete window."""
    if type(period) is not int or not 2 <= period <= len(values):
        raise ValueError("period must be an integer from 2 to len(values)")

    scores = []
    for end in range(period, len(values) + 1):
        window = values[end - period:end]
        deviation = pstdev(window)
        if deviation == 0:
            raise ValueError("window has zero variance")
        scores.append((window[-1] - mean(window)) / deviation)
    return scores


def relative_strength_index(prices: list[float], period: int = 14) -> list[float]:
    """Return Wilder's RSI from prices[period] onward, or 100 when losses are zero."""
    if type(period) is not int or period <= 0:
        raise ValueError("period must be a positive integer")
    if not isinstance(prices, list) or len(prices) <= period:
        raise ValueError("prices must contain at least period + 1 values")
    if any(type(price) not in (int, float) or not isfinite(price) for price in prices):
        raise ValueError("prices must be finite numbers")

    result = []
    avg_gain = avg_loss = 0.0
    for i, (previous, current) in enumerate(pairwise(prices), start=1):
        change = current - previous
        if not isfinite(change):
            raise ValueError("price changes must be finite")
        # Seed with running means, then keep Wilder's weight of 1 / period.
        n = min(i, period)
        previous_weight = (n - 1) / n
        avg_gain = previous_weight * avg_gain + max(change, 0.0) / n
        avg_loss = previous_weight * avg_loss + max(-change, 0.0) / n
        if i >= period:
            rsi = 100.0 if avg_loss == 0 else 100.0 * (avg_gain / (avg_gain + avg_loss))
            result.append(rsi)
    return result


def annualized_volatility(returns: list[float], periods_per_year: int = 252) -> float:
    """Return annualized sample volatility for periodic returns."""
    if len(returns) < 2:
        raise ValueError("returns must contain at least 2 values")
    if type(periods_per_year) is not int or periods_per_year <= 0:
        raise ValueError("periods_per_year must be a positive integer")
    return stdev(returns) * sqrt(periods_per_year)


def sharpe_ratio(
    returns: list[float],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Return the annualized Sharpe ratio using a per-period risk-free rate."""
    if len(returns) < 2:
        raise ValueError("returns must contain at least 2 values")
    if type(periods_per_year) is not int or periods_per_year <= 0:
        raise ValueError("periods_per_year must be a positive integer")

    excess_returns = [r - risk_free_rate for r in returns]
    deviation = stdev(excess_returns)
    if deviation == 0:
        raise ValueError("excess returns have zero standard deviation")
    return mean(excess_returns) / deviation * sqrt(periods_per_year)


def vwap(prices: list[float], volumes: list[float]) -> float:
    """Return the cumulative volume-weighted average price."""
    if len(prices) != len(volumes):
        raise ValueError("prices and volumes must have the same length")
    if any(volume < 0 for volume in volumes):
        raise ValueError("volumes must not be negative")
    total_volume = sum(volumes)
    if total_volume == 0:
        raise ValueError("total volume must be positive")
    return sum(p * v for p, v in zip(prices, volumes)) / total_volume


def kelly_criterion(win_rate: float, payoff_ratio: float) -> float:
    """Return the optimal Kelly fraction; negative means there is no edge."""
    if not 0 <= win_rate <= 1:
        raise ValueError("win_rate must be between 0 and 1")
    if not payoff_ratio > 0:
        raise ValueError("payoff_ratio must be positive")
    return win_rate - (1 - win_rate) / payoff_ratio


def profit_factor(trade_pnls: list[float]) -> float:
    """Return gross profit divided by the absolute gross loss."""
    if not trade_pnls:
        raise ValueError("trade_pnls must not be empty")
    gross_loss = abs(sum(pnl for pnl in trade_pnls if pnl < 0))
    if gross_loss == 0:
        raise ValueError("trade_pnls must contain at least one losing trade")
    return sum(pnl for pnl in trade_pnls if pnl > 0) / gross_loss


def risk_reward_ratio(entry_price: float, stop_price: float, target_price: float,) -> float:
    """Return the potential reward divided by the risk per unit."""
    if not (stop_price < entry_price < target_price or target_price < entry_price < stop_price):
        raise ValueError("stop_price and target_price must be on opposite sides of entry_price")
    risk = abs(entry_price - stop_price)
    reward = abs(target_price - entry_price)
    return reward / risk