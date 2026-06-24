"""Run HMM → tail-risk attenuation pipeline on live or synthetic data."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.production_hmm_engine import HMMEngineConfig, ProductionHMMEngine
from src.tail_risk_attenuator import InstitutionalTailRiskAttenuator
from tests.fixtures import synthetic_regime2_panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Institutional tail-risk attenuation pipeline")
    parser.add_argument("--ticker", default="SPY", help="Yahoo Finance ticker (default: SPY)")
    parser.add_argument("--period", default="10y", help="History length (default: 10y)")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic Regime-2 data (offline)")
    parser.add_argument("--output", type=Path, default=Path("outputs/protected_signals.csv"))
    args = parser.parse_args()

    hmm_config = HMMEngineConfig(ticker=args.ticker, period=args.period)
    engine = ProductionHMMEngine(hmm_config)

    if args.synthetic:
        print("Running on synthetic Regime-2 panel (offline)...")
        ohlc = synthetic_regime2_panel(n_days=400)
        hmm_config.lookback_window = 120
        hmm_config.refit_every = 30
        engine = ProductionHMMEngine(hmm_config)
        hmm_result = engine.run(ohlc)
    else:
        print(f"Fetching {args.ticker} ({args.period}) and running walk-forward HMM...")
        hmm_result = engine.run()

    signals = hmm_result.signals
    print("\n=== HMM State Profiles ===")
    print(hmm_result.state_profiles.round(4).to_string())
    print("\n=== Transition Matrix ===")
    print(hmm_result.transition_matrix.round(3).to_string())

    attenuator = InstitutionalTailRiskAttenuator()
    protected = attenuator.calculate_protection_matrix(signals)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    protected.to_csv(args.output)
    print(f"\nProtected signals saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
