"""End-to-end pipeline integration tests."""

from __future__ import annotations

import numpy as np

from src.production_hmm_engine import HMMEngineConfig, ProductionHMMEngine
from src.tail_risk_attenuator import InstitutionalTailRiskAttenuator
from tests.fixtures import synthetic_regime2_panel


def test_full_pipeline_improves_tail_metrics_vs_unprotected():
    stress_start, stress_end = 280, 340
    ohlc = synthetic_regime2_panel(n_days=400, stress_start=stress_start, stress_end=stress_end)
    config = HMMEngineConfig(lookback_window=120, refit_every=30, gk_window=10, n_iter=50, random_state=0)
    engine = ProductionHMMEngine(config)
    hmm_result = engine.run(ohlc)
    signals = hmm_result.signals

    attenuator = InstitutionalTailRiskAttenuator(vol_lookback=60, verbose=False)
    protected = attenuator.calculate_protection_matrix(signals)

    off = config.lookback_window
    crisis_slice = protected.iloc[stress_start - off + 5 : stress_end - off - 5]
    assert crisis_slice["Attenuation_Factor"].mean() < 0.9
    assert crisis_slice["Protected_Position"].mean() < crisis_slice["Target_Position"].mean()
