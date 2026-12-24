from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from unittest.mock import patch

from src.settings import MAXIMUM_ALLOCATION, MINIMUM_ALLOCATION, RISK_AVERSION


def calculate_mean_variance(
    data_dict: dict[str, pd.DataFrame],
    lookback_days: int = 252,  # ~1 year of trading days
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Calculate mean returns and covariance matrix from Returns columns.

    Uses only the last N trading days (default: 252 days / ~1 year) of data.

    Args:
        data_dict: Dictionary where each key is a ticker symbol and each value
            is a DataFrame containing at least a "Returns" column representing
            periodic returns for that asset.
        lookback_days: Number of trading days to look back (default: 252)

    Returns:
        Tuple containing:
        - mean_returns: pd.Series of mean returns for each ticker, indexed by ticker
        - cov_matrix: pd.DataFrame covariance matrix of returns across all tickers
    """
    # For each ticker, take the last N days
    filtered_data = {}
    for ticker, df in data_dict.items():
        # Take last N rows (most recent data)
        filtered_df = df.tail(lookback_days)
        if len(filtered_df) > 0:
            filtered_data[ticker] = filtered_df

    if not filtered_data:
        # Fallback: use all data if filtering leaves nothing
        filtered_data = data_dict

    # Build returns DataFrame from filtered data
    returns_df = pd.DataFrame({ticker: df["Returns"] for ticker, df in filtered_data.items()})

    mean_returns = returns_df.mean()
    cov_matrix = returns_df.cov()

    return mean_returns, cov_matrix


def optimize_portfolio_mean_variance(
    data_dict: dict[str, pd.DataFrame],
    minimum_allocation: float = MINIMUM_ALLOCATION,
    maximum_allocation: float = MAXIMUM_ALLOCATION,
    risk_aversion: float = RISK_AVERSION,
) -> dict[str, float]:
    """
    Optimise portfolio using mean-variance (maximise return - risk_penalty).

    Args:
        data_dict: Dictionary of DataFrames with 'Returns' column
        minimum_allocation: Minimum allocation for each asset (default: MINIMUM_ALLOCATION)
        maximum_allocation: Maximum allocation for each asset (default: MAXIMUM_ALLOCATION)
        risk_aversion: Risk-aversion coefficient (lambda) (default: RISK_AVERSION)

    Returns:
        Dictionary mapping ticker to optimal weight, where weights sum to 1.0

    Raises:
        ValueError: If optimisation fails
    """
    mu, cov = calculate_mean_variance(data_dict)
    tickers = list(data_dict.keys())
    num_assets = len(tickers)

    # Objective: maximise return - (lambda/2) * variance
    # minimise negative of it
    def objective(weights: np.ndarray) -> float:
        port_return = float(np.dot(weights, mu))
        port_var = float(np.dot(weights.T, np.dot(cov, weights)))
        return -(port_return - 0.5 * risk_aversion * port_var)

    # Constraint: sum(weights) == 1
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]

    # Bounds: enforce minimum allocation per asset
    bounds = tuple((minimum_allocation, maximum_allocation) for _ in range(num_assets))

    # Initial guess: equal weights
    initial_weights = np.array([1 / num_assets] * num_assets)

    # Run optimizer
    result = minimize(
        objective, initial_weights, method="SLSQP", bounds=bounds, constraints=constraints
    )

    if not result.success:
        raise ValueError(f"Optimisation failed: {result.message}")

    # Build a typed dictionary of weights to satisfy static type checking
    weights: dict[str, float] = {
        ticker: float(weight) for ticker, weight in zip(tickers, result.x, strict=True)
    }
    return weights

def test_calculate_mean_variance_fallback(self) -> None:
    data = {
        "AAPL": pd.DataFrame(columns=["Returns"]),
        "MSFT": pd.DataFrame(columns=["Returns"]),
    }

    mean_returns, cov_matrix = calculate_mean_variance(data)

    assert list(mean_returns.index) == ["AAPL", "MSFT"]
    assert list(cov_matrix.columns) == ["AAPL", "MSFT"]


@patch("src.optimiser.minimize")
def test_optimize_portfolio_initial_weights(self, mock_minimize):
    mock_minimize.return_value.success = True
    mock_minimize.return_value.x = np.array([0.5, 0.5])

    data = {
        "AAPL": pd.DataFrame({"Returns": [0.01, 0.02]}),
        "MSFT": pd.DataFrame({"Returns": [0.02, 0.03]}),
    }

    optimize_portfolio_mean_variance(data)

    initial_weights = mock_minimize.call_args.args[1]
    np.testing.assert_array_equal(initial_weights, np.array([0.5, 0.5]))   
