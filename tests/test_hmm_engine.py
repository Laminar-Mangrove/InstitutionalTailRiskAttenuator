"""Tests for ProductionHMMEngine."""

from __future__ import annotations

import numpy as np
import pytest

from src.garman_klass import garman_klass_volatility
from src.production_hmm_engine import HMMEngineConfig, ProductionHMMEngine, REGIME_2_INDEX
from tests.fixtures import synthetic_regime2_panel


@pytest.fixture
def fast_config() -> HMMEngineConfig:
    return HMMEngineConfig(
        lookback_window=120,
        refit_every=30,
        gk_window=10,
        n_iter=50,
        random_state=0,
    )


def test_garman_klass_positive():
    ohlc = synthetic_regime2_panel()
    vol = garman_klass_volatility(ohlc["Open"], ohlc["High"], ohlc["Low"], ohlc["Close"], window=10)
    assert vol.dropna().gt(0).all()


def test_hmm_engine_output_columns(fast_config):
    ohlc = synthetic_regime2_panel(n_days=400)
    engine = ProductionHMMEngine(fast_config)
    panel = engine.prepare_features(ohlc)
    signals = engine.walk_forward_signals(panel)

    for col in ProductionHMMEngine.REQUIRED_OUTPUT_COLS:
        assert col in signals.columns
    assert len(signals) == len(panel) - fast_config.lookback_window


def test_target_position_within_bounds(fast_config):
    ohlc = synthetic_regime2_panel(n_days=400)
    engine = ProductionHMMEngine(fast_config)
    result = engine.run(ohlc)
    pos = result.signals["Target_Position"]
    assert pos.min() >= fast_config.min_leverage
    assert pos.max() <= fast_config.max_leverage


def test_stress_regime_lower_exposure_on_synthetic_crisis(fast_config):
    stress_start, stress_end = 280, 340
    ohlc = synthetic_regime2_panel(n_days=400, stress_start=stress_start, stress_end=stress_end)
    engine = ProductionHMMEngine(fast_config)
    result = engine.run(ohlc)
    signals = result.signals
    profiles = result.state_profiles

    off = fast_config.lookback_window
    pre_vol = signals.iloc[200 - off : 270 - off]["GK_Vol"].mean()
    crisis_vol = signals.iloc[stress_start - off + 5 : stress_end - off - 5]["GK_Vol"].mean()
    assert crisis_vol > pre_vol

    # Stress state (Regime 2) should carry the lowest average target exposure
    assert profiles.loc["Stress", "avg_target_pos"] < profiles.loc["Calm", "avg_target_pos"]


def test_regime2_state_exists(fast_config):
    ohlc = synthetic_regime2_panel(n_days=400)
    engine = ProductionHMMEngine(fast_config)
    result = engine.run(ohlc)
    assert REGIME_2_INDEX in result.signals["state_id"].values


def test_run_from_signals_frame_validates():
    engine = ProductionHMMEngine()
    with pytest.raises(ValueError, match="Missing required columns"):
        engine.run_from_signals_frame(
            __import__("pandas").DataFrame({"Log_Ret": [0.01]})
        )


def test_transition_matrix_shape(fast_config):
    ohlc = synthetic_regime2_panel(n_days=400)
    engine = ProductionHMMEngine(fast_config)
    result = engine.run(ohlc)
    tm = result.transition_matrix
    assert tm.shape == (3, 3)
    assert np.allclose(tm.sum(axis=1), 1.0, atol=1e-6)
