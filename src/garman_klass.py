"""Garman-Klass volatility estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd


def garman_klass_volatility(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    *,
    window: int = 20,
    annualize: bool = True,
) -> pd.Series:
    """
    Rolling Garman-Klass volatility from OHLC bars.

    Uses the standard GK variance estimator per bar, then rolling mean.
    """
    log_hl = np.log(high / low)
    log_co = np.log(close / open_)
    gk_var = 0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2
    gk_var = gk_var.clip(lower=0.0)
    rolling_var = gk_var.rolling(window, min_periods=max(2, window // 2)).mean()
    vol = np.sqrt(rolling_var)
    if annualize:
        vol = vol * np.sqrt(252)
    return vol
