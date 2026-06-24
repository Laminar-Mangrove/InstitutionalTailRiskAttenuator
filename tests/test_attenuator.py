"""Tests for InstitutionalTailRiskAttenuator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.tail_risk_attenuator import InstitutionalTailRiskAttenuator
from tests.fixtures import synthetic_signals_frame


@pytest.fixture
def attenuator() -> InstitutionalTailRiskAttenuator:
    return InstitutionalTailRiskAttenuator(
        vol_lookback=60,
        extreme_quantile=0.95,
        verbose=False,
    )


def test_attenuation_factor_bounds(attenuator: InstitutionalTailRiskAttenuator):
    for vol_shock, dd in [(0.0, 0.0), (0.1, 0.05), (0.5, 0.2), (2.0, 0.4)]:
        factor = attenuator._attenuation_factor(vol_shock, dd)
        assert 0.0 <= factor <= 1.0


def test_zero_shock_zero_drawdown_is_unity(attenuator: InstitutionalTailRiskAttenuator):
    assert attenuator._attenuation_factor(0.0, 0.0) == pytest.approx(1.0)


def test_drawdown_alone_reduces_exposure(attenuator: InstitutionalTailRiskAttenuator):
    no_dd = attenuator._attenuation_factor(0.0, 0.0)
    with_dd = attenuator._attenuation_factor(0.0, 0.15)
    assert with_dd < no_dd


def test_vol_shock_alone_reduces_exposure(attenuator: InstitutionalTailRiskAttenuator):
    calm = attenuator._attenuation_factor(0.0, 0.0)
    shocked = attenuator._attenuation_factor(0.3, 0.0)
    assert shocked < calm


def test_regime2_vol_spike_triggers_protection(attenuator: InstitutionalTailRiskAttenuator):
    df = synthetic_signals_frame(n_days=300, vol_spike_start=200, vol_spike_end=250)
    result = attenuator.calculate_protection_matrix(df)

    pre_spike = result.iloc[150:190]["Attenuation_Factor"].mean()
    during_spike = result.iloc[205:245]["Attenuation_Factor"].mean()
    assert during_spike < pre_spike
    assert during_spike < 0.95


def test_protected_position_never_exceeds_target(attenuator: InstitutionalTailRiskAttenuator):
    df = synthetic_signals_frame()
    result = attenuator.calculate_protection_matrix(df)
    assert (result["Protected_Position"] <= result["Target_Position"] + 1e-12).all()


def test_output_columns_present(attenuator: InstitutionalTailRiskAttenuator):
    df = synthetic_signals_frame(n_days=150)
    result = attenuator.calculate_protection_matrix(df)
    for col in (
        "Vol_Threshold",
        "Attenuation_Factor",
        "Protected_Position",
        "Net_Protected_Ret",
    ):
        assert col in result.columns


def test_equity_tracked_from_day_one(attenuator: InstitutionalTailRiskAttenuator):
    """Equity path must accumulate before vol_lookback — not stay at 1.0."""
    n = 200
    dates = pd.bdate_range("2020-01-01", periods=n)
    rng = np.random.default_rng(0)
    log_ret = rng.standard_normal(n) * 0.01
    df = pd.DataFrame(
        {
            "Log_Ret": log_ret,
            "GK_Vol": np.full(n, 0.15),
            "Target_Position": np.full(n, 1.0),
        },
        index=dates,
    )
    attenuator.vol_lookback = 126
    result = attenuator.calculate_protection_matrix(df)

    # With T+1 and full exposure, cumulative raw return should differ from zero
    cum_raw = result["Raw_Protected_Ret"].iloc[1:130].sum()
    assert cum_raw != pytest.approx(0.0, abs=1e-6)


def test_missing_columns_raises():
    att = InstitutionalTailRiskAttenuator(verbose=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        att.calculate_protection_matrix(pd.DataFrame({"Log_Ret": [0.01]}))
