"""Walk-forward Gaussian HMM engine for regime-aware position sizing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from hmmlearn import hmm

from .garman_klass import garman_klass_volatility

STATE_NAMES = ("Calm", "Normal", "Stress")  # Regime 2 = Stress (extreme tail state)
REGIME_2_INDEX = 2


@dataclass
class HMMEngineConfig:
    ticker: str = "SPY"
    period: str = "10y"
    n_states: int = 3
    lookback_window: int = 504
    refit_every: int = 21
    posterior_context: int = 5
    gk_window: int = 20
    target_vol: float = 0.12
    max_leverage: float = 1.5
    min_leverage: float = 0.0
    regime_scalars: tuple[float, float, float] = (1.0, 0.65, 0.15)
    n_iter: int = 150
    random_state: int = 42


@dataclass
class HMMEngineResult:
    signals: pd.DataFrame
    transition_matrix: pd.DataFrame
    state_profiles: pd.DataFrame


class ProductionHMMEngine:
    """
    Production walk-forward HMM that emits Log_Ret, GK_Vol, and Target_Position.

    Regime 2 (Stress) maps to the lowest target exposure — the state the tail-risk
    attenuator is designed to defend against.
    """

    REQUIRED_OUTPUT_COLS = ("Log_Ret", "GK_Vol", "Target_Position")

    def __init__(self, config: Optional[HMMEngineConfig] = None):
        self.config = config or HMMEngineConfig()

    @staticmethod
    def fetch_ohlc(ticker: str, period: str = "10y") -> pd.DataFrame:
        raw = yf.download(
            ticker,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw.empty:
            raise ValueError(f"No data returned for {ticker}")

        if isinstance(raw.columns, pd.MultiIndex):
            ohlc = raw.xs(ticker, axis=1, level=-1) if ticker in raw.columns.get_level_values(-1) else raw
            df = pd.DataFrame(
                {
                    "Open": ohlc["Open"],
                    "High": ohlc["High"],
                    "Low": ohlc["Low"],
                    "Close": ohlc["Close"],
                }
            )
        else:
            df = raw[["Open", "High", "Low", "Close"]].copy()

        return df.dropna()

    def prepare_features(self, ohlc: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        panel = ohlc.copy()
        panel["Log_Ret"] = np.log(panel["Close"] / panel["Close"].shift(1))
        panel["GK_Vol"] = garman_klass_volatility(
            panel["Open"],
            panel["High"],
            panel["Low"],
            panel["Close"],
            window=cfg.gk_window,
        )
        panel["Ret_Feature"] = panel["Log_Ret"]
        panel["Vol_Feature"] = panel["GK_Vol"].shift(1)  # lagged — no look-ahead
        return panel.dropna()

    @staticmethod
    def _fit_hmm(x_train: np.ndarray, n_states: int, n_iter: int, random_state: int) -> hmm.GaussianHMM:
        model = hmm.GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=n_iter,
            random_state=random_state,
            tol=1e-3,
        )
        model.fit(x_train)
        return model

    @staticmethod
    def _order_states_by_stress(panel_slice: pd.DataFrame, states: np.ndarray, n_states: int) -> list[int]:
        """Rank raw HMM states: 0=Calm … 2=Stress (Regime 2)."""
        log_ret = panel_slice["Log_Ret"].values
        gk_vol = panel_slice["GK_Vol"].values
        scores: dict[int, float] = {}
        for s in range(n_states):
            mask = states == s
            if mask.sum() == 0:
                scores[s] = 0.0
                continue
            scores[s] = gk_vol[mask].mean() - 2.0 * log_ret[mask].mean()
        return sorted(scores, key=scores.get)

    def _compute_target_position(
        self,
        gk_vol: float,
        posterior: np.ndarray,
    ) -> float:
        cfg = self.config
        regime_scalar = float(np.dot(posterior, cfg.regime_scalars))
        if gk_vol <= 0 or np.isnan(gk_vol):
            vol_scalar = cfg.max_leverage
        else:
            vol_scalar = cfg.target_vol / gk_vol
        target = regime_scalar * vol_scalar
        return float(np.clip(target, cfg.min_leverage, cfg.max_leverage))

    def walk_forward_signals(self, panel: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        feature_cols = ["Ret_Feature", "Vol_Feature"]
        x_full = panel[feature_cols].values
        dates = panel.index

        rows: list[dict] = []
        fitted_model: Optional[hmm.GaussianHMM] = None
        sorted_states: Optional[list[int]] = None
        scale_mu: Optional[np.ndarray] = None
        scale_sigma: Optional[np.ndarray] = None

        for i in range(cfg.lookback_window, len(panel)):
            refit = fitted_model is None or (i - cfg.lookback_window) % cfg.refit_every == 0

            if refit:
                train_slice = panel.iloc[i - cfg.lookback_window : i]
                x_train_raw = x_full[i - cfg.lookback_window : i]
                scale_mu = x_train_raw.mean(axis=0)
                scale_sigma = x_train_raw.std(axis=0)
                scale_sigma[scale_sigma == 0] = 1.0
                x_train = (x_train_raw - scale_mu) / scale_sigma

                fitted_model = self._fit_hmm(x_train, cfg.n_states, cfg.n_iter, cfg.random_state)
                train_states = fitted_model.predict(x_train)
                sorted_states = self._order_states_by_stress(train_slice, train_states, cfg.n_states)

            assert fitted_model is not None and sorted_states is not None
            assert scale_mu is not None and scale_sigma is not None

            context_len = min(cfg.posterior_context, cfg.lookback_window)
            x_context_raw = x_full[i - context_len + 1 : i + 1]
            x_context = (x_context_raw - scale_mu) / scale_sigma
            posterior_raw = fitted_model.predict_proba(x_context)[-1]

            posterior = np.zeros(cfg.n_states)
            for new_idx, old_idx in enumerate(sorted_states):
                posterior[new_idx] = posterior_raw[old_idx]

            mapped_state = int(np.argmax(posterior))
            gk_vol = float(panel["GK_Vol"].iloc[i])
            target_pos = self._compute_target_position(gk_vol, posterior)

            rows.append(
                {
                    "date": dates[i],
                    "Log_Ret": float(panel["Log_Ret"].iloc[i]),
                    "GK_Vol": gk_vol,
                    "Target_Position": target_pos,
                    "state_id": mapped_state,
                    "state": STATE_NAMES[mapped_state],
                    "p_calm": posterior[0],
                    "p_normal": posterior[1],
                    "p_stress": posterior[2],
                    "regime_scalar": float(np.dot(posterior, cfg.regime_scalars)),
                    "refit": refit,
                }
            )

        return pd.DataFrame(rows).set_index("date")

    @staticmethod
    def estimate_transition_matrix(regimes: pd.DataFrame) -> pd.DataFrame:
        states = regimes["state"].values
        labels = list(STATE_NAMES)
        idx = {s: i for i, s in enumerate(labels)}
        counts = np.zeros((len(labels), len(labels)))
        for i in range(len(states) - 1):
            counts[idx[states[i]], idx[states[i + 1]]] += 1
        probs = counts / counts.sum(axis=1, keepdims=True)
        probs = np.nan_to_num(probs)
        return pd.DataFrame(probs, index=labels, columns=labels)

    @staticmethod
    def profile_states(signals: pd.DataFrame) -> pd.DataFrame:
        return (
            signals.groupby("state")
            .agg(
                days=("Log_Ret", "count"),
                ann_ret=("Log_Ret", lambda x: x.mean() * 252),
                ann_vol=("Log_Ret", lambda x: x.std() * np.sqrt(252)),
                avg_gk_vol=("GK_Vol", "mean"),
                avg_target_pos=("Target_Position", "mean"),
                pct_regime2=("state_id", lambda x: (x == REGIME_2_INDEX).mean()),
            )
            .reindex(list(STATE_NAMES))
        )

    def run(self, ohlc: Optional[pd.DataFrame] = None) -> HMMEngineResult:
        if ohlc is None:
            ohlc = self.fetch_ohlc(self.config.ticker, self.config.period)
        panel = self.prepare_features(ohlc)
        signals = self.walk_forward_signals(panel)
        return HMMEngineResult(
            signals=signals,
            transition_matrix=self.estimate_transition_matrix(signals),
            state_profiles=self.profile_states(signals),
        )

    def run_from_signals_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and pass through pre-computed columns (for tests / external feeds)."""
        missing = [c for c in self.REQUIRED_OUTPUT_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        return df.copy()
