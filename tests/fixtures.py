"""Synthetic market data for tail-risk tests."""

from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_regime2_panel(
    n_days: int = 400,
    *,
    seed: int = 42,
    stress_start: int = 280,
    stress_end: int = 340,
) -> pd.DataFrame:
    """
    Build OHLC panel with a embedded Regime-2 (stress) window.

    Calm → elevated GK vol + negative drift during stress window.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)

    log_vol = np.full(n_days, np.log(0.12))
    drift = np.full(n_days, 0.0003)
    log_vol[stress_start:stress_end] = np.log(0.45)
    drift[stress_start:stress_end] = -0.003

    log_rets = drift + np.exp(log_vol) / np.sqrt(252) * rng.standard_normal(n_days)
    close = 100.0 * np.exp(np.cumsum(log_rets))

    stress_mask = np.zeros(n_days, dtype=bool)
    stress_mask[stress_start:stress_end] = True

    # Wider intraday ranges during stress so GK vol clearly spikes
    intraday_scale = np.where(stress_mask, 0.025, 0.005)
    intraday = np.abs(rng.standard_normal(n_days)) * close * intraday_scale
    open_ = close * (1 + rng.standard_normal(n_days) * np.where(stress_mask, 0.004, 0.001))
    high = np.maximum(open_, close) + intraday
    low = np.minimum(open_, close) - intraday

    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close},
        index=dates,
    )


def synthetic_signals_frame(
    n_days: int = 300,
    *,
    seed: int = 7,
    vol_spike_start: int = 200,
    vol_spike_end: int = 250,
) -> pd.DataFrame:
    """Direct HMM-output-like frame for unit tests (no HMM fit required)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", periods=n_days)

    gk_vol = np.full(n_days, 0.14)
    gk_vol[vol_spike_start:vol_spike_end] = 0.55
    log_ret = 0.0002 + 0.008 * rng.standard_normal(n_days)
    log_ret[vol_spike_start:vol_spike_end] -= 0.004
    target_pos = np.full(n_days, 0.8)
    target_pos[vol_spike_start:vol_spike_end] = 0.2

    return pd.DataFrame(
        {
            "Log_Ret": log_ret,
            "GK_Vol": gk_vol,
            "Target_Position": target_pos,
        },
        index=dates,
    )
