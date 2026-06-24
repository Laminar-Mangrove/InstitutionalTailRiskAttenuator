"""Path-dependent tail-risk position attenuator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class AttenuatorAudit:
    net_sharpe: float
    max_drawdown: float
    ann_return: float
    mean_attenuation_pct: float


class InstitutionalTailRiskAttenuator:
    """
    Dynamic stop-loss defense matrix for Regime 2 (extreme tail) conditions.

    Attenuates HMM target positions when realized vol exceeds a rolling
    percentile threshold and/or the strategy equity curve is in drawdown.
    """

    REQUIRED_COLS = ("Log_Ret", "GK_Vol", "Target_Position")

    def __init__(
        self,
        vol_lookback: int = 126,
        extreme_quantile: float = 0.95,
        max_position_decay: float = 0.15,
        gamma_path: float = 2.5,
        gamma_dd: float = 3.0,
        t_cost: float = 0.0005,
        slippage_pct: float = 0.05,
        verbose: bool = True,
    ):
        self.vol_lookback = vol_lookback
        self.extreme_quantile = extreme_quantile
        self.max_position_decay = max_position_decay
        self.gamma_path = gamma_path
        self.gamma_dd = gamma_dd
        self.t_cost = t_cost
        self.slippage_pct = slippage_pct
        self.verbose = verbose

    def _rolling_vol_threshold(self, gk_vol: np.ndarray) -> np.ndarray:
        vol_series = pd.Series(gk_vol)
        rolling = vol_series.rolling(window=self.vol_lookback, min_periods=max(20, self.vol_lookback // 4))
        threshold = rolling.quantile(self.extreme_quantile).values
        # Expanding fallback for early samples before full window
        expanding = vol_series.expanding(min_periods=20).quantile(self.extreme_quantile).values
        mask = np.isnan(threshold)
        threshold[mask] = expanding[mask]
        if np.isnan(threshold).any():
            fill = np.nanmedian(gk_vol)
            threshold = np.where(np.isnan(threshold), fill, threshold)
        return threshold

    def _attenuation_factor(self, vol_shock: float, current_dd: float) -> float:
        if vol_shock <= 0 and current_dd <= 0:
            return 1.0
        dd_multiplier = np.exp(self.gamma_path * current_dd)
        shock_argument = vol_shock * dd_multiplier + self.gamma_dd * current_dd
        attenuation = 1.0 / (1.0 + np.exp(shock_argument / self.max_position_decay))
        return float(min(1.0, max(0.0, attenuation * 2.0)))

    def calculate_protection_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply path-dependent attenuation to Target_Position.

        Execution model: T+1 — today's return uses yesterday's protected position.
        Equity path for drawdown feedback uses the same lag throughout.
        """
        missing = [c for c in self.REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        n = len(df)
        gk_vol = df["GK_Vol"].values.astype(float)
        log_ret = df["Log_Ret"].values.astype(float)
        target_pos = df["Target_Position"].values.astype(float)

        rolling_threshold = self._rolling_vol_threshold(gk_vol)
        attenuation_factors = np.ones(n)
        protected_positions = np.zeros(n)

        peak_equity = 1.0
        current_equity = 1.0
        prev_protected = 0.0

        for t in range(n):
            # T+1: P&L from yesterday's protected position
            if t > 0:
                daily_strat_ret = prev_protected * log_ret[t]
                current_equity *= np.exp(daily_strat_ret)
            if current_equity > peak_equity:
                peak_equity = current_equity
            current_dd = (peak_equity - current_equity) / peak_equity if peak_equity > 0 else 0.0

            vol_shock = max(0.0, gk_vol[t] - rolling_threshold[t])
            attenuation_factors[t] = self._attenuation_factor(vol_shock, current_dd)
            protected_positions[t] = target_pos[t] * attenuation_factors[t]
            prev_protected = protected_positions[t]

        output_df = df.copy()
        output_df["Vol_Threshold"] = rolling_threshold
        output_df["Attenuation_Factor"] = attenuation_factors
        output_df["Protected_Position"] = protected_positions

        output_df["Prev_Protected_Pos"] = output_df["Protected_Position"].shift(1).fillna(0.0)
        output_df["Protected_Trades"] = output_df["Prev_Protected_Pos"].diff().abs().fillna(0.0)
        output_df["Raw_Protected_Ret"] = output_df["Prev_Protected_Pos"] * output_df["Log_Ret"]
        output_df["Protected_Friction"] = (output_df["Protected_Trades"] * self.t_cost) + (
            output_df["Protected_Trades"] * output_df["GK_Vol"] * self.slippage_pct
        )
        output_df["Net_Protected_Ret"] = output_df["Raw_Protected_Ret"] - output_df["Protected_Friction"]

        audit = self._compute_audit(output_df)
        if self.verbose:
            self._print_audit(audit)
        output_df.attrs["audit"] = audit
        return output_df

    @staticmethod
    def _compute_audit(df: pd.DataFrame) -> AttenuatorAudit:
        rets = df["Net_Protected_Ret"]
        std = rets.std()
        net_sharpe = (rets.mean() / std) * np.sqrt(252) if std > 0 else 0.0
        cum_ret = np.exp(rets.cumsum())
        max_dd = ((cum_ret - cum_ret.cummax()) / cum_ret.cummax()).min()
        return AttenuatorAudit(
            net_sharpe=float(net_sharpe),
            max_drawdown=float(max_dd),
            ann_return=float(rets.mean() * 252),
            mean_attenuation_pct=float(df["Attenuation_Factor"].mean() * 100),
        )

    @staticmethod
    def _print_audit(audit: AttenuatorAudit) -> None:
        print("\n====================================================")
        print("Laminar Mangrove Labs - Tail-Risk Attenuator Audit")
        print("====================================================")
        print(f"Protected Net Sharpe     : {audit.net_sharpe:.4f}")
        print(f"Protected Max Drawdown   : {audit.max_drawdown:.4f}")
        print(f"Protected Ann. Return    : {audit.ann_return:.4f}")
        print(f"Mean Attenuation Output  : {audit.mean_attenuation_pct:.1f}% (100% = no reduction)")
