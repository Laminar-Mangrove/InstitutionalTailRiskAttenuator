"""Generate a multi-panel dashboard from protected_signals.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STATE_COLORS = {"Calm": "#2ecc71", "Normal": "#f39c12", "Stress": "#e74c3c"}


def load_signals(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.set_index("date").sort_index()
    return df


def compute_equity(rets: pd.Series) -> pd.Series:
    return np.exp(rets.fillna(0.0).cumsum())


def compute_drawdown(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return (equity - peak) / peak


def plot_dashboard(df: pd.DataFrame, output: Path, title: str) -> None:
    unprotected_rets = df["Target_Position"].shift(1).fillna(0.0) * df["Log_Ret"]
    protected_rets = df["Net_Protected_Ret"]

    unprotected_eq = compute_equity(unprotected_rets)
    protected_eq = compute_equity(protected_rets)
    unprotected_dd = compute_drawdown(unprotected_eq)
    protected_dd = compute_drawdown(protected_eq)

    fig, axes = plt.subplots(5, 1, figsize=(14, 16), sharex=True)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)

    # 1. Equity curves
    ax = axes[0]
    ax.plot(unprotected_eq.index, unprotected_eq, label="HMM only (unprotected)", color="#3498db", lw=1.2)
    ax.plot(protected_eq.index, protected_eq, label="Protected", color="#9b59b6", lw=1.4)
    ax.set_ylabel("Equity (start=1)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_title("Cumulative equity")

    # 2. Positions + attenuation
    ax = axes[1]
    ax.plot(df.index, df["Target_Position"], label="Target (HMM)", color="#3498db", alpha=0.7, lw=1)
    ax.plot(df.index, df["Protected_Position"], label="Protected", color="#9b59b6", lw=1.2)
    ax.set_ylabel("Position")
    ax2 = ax.twinx()
    ax2.fill_between(df.index, df["Attenuation_Factor"], alpha=0.15, color="#e74c3c", label="Attenuation")
    ax2.set_ylabel("Attenuation factor", color="#e74c3c")
    ax2.set_ylim(0, 1.05)
    ax.legend(loc="upper left")
    ax.set_title("Position sizing vs attenuation")

    # 3. GK vol vs threshold
    ax = axes[2]
    ax.plot(df.index, df["GK_Vol"], label="GK Vol", color="#2c3e50", lw=1)
    ax.plot(df.index, df["Vol_Threshold"], label="95th %ile threshold", color="#e67e22", ls="--", lw=1)
    exceed = df["GK_Vol"] > df["Vol_Threshold"]
    ax.fill_between(df.index, df["GK_Vol"], df["Vol_Threshold"], where=exceed, alpha=0.25, color="#e74c3c")
    ax.set_ylabel("Ann. vol")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_title("Vol shock zone (GK Vol above rolling 95th %ile)")

    # 4. HMM regime
    ax = axes[3]
    for state, color in STATE_COLORS.items():
        mask = df["state"] == state
        if mask.any():
            ax.scatter(df.index[mask], df["p_stress"][mask], s=8, c=color, alpha=0.6, label=state)
    ax.plot(df.index, df["p_stress"], color="#c0392b", lw=0.8, alpha=0.5, label="P(Stress)")
    ax.set_ylabel("Probability / state")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper left", ncol=4, fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("HMM regime (dot color = mapped state, line = P(Stress))")

    # 5. Drawdown
    ax = axes[4]
    ax.fill_between(unprotected_dd.index, unprotected_dd, 0, alpha=0.35, color="#3498db", label="HMM only DD")
    ax.fill_between(protected_dd.index, protected_dd, 0, alpha=0.45, color="#9b59b6", label="Protected DD")
    ax.set_ylabel("Drawdown")
    ax.set_xlabel("Date")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    ax.set_title("Underwater equity curve")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_summary(df: pd.DataFrame) -> None:
    unprotected_rets = df["Target_Position"].shift(1).fillna(0.0) * df["Log_Ret"]
    protected_rets = df["Net_Protected_Ret"]

    def sharpe(rets: pd.Series) -> float:
        std = rets.std()
        return (rets.mean() / std) * np.sqrt(252) if std > 0 else 0.0

    def max_dd(rets: pd.Series) -> float:
        eq = compute_equity(rets)
        return compute_drawdown(eq).min()

    print("\n=== Summary ===")
    print(f"Days                    : {len(df)}")
    print(f"Mean attenuation        : {df['Attenuation_Factor'].mean():.1%}")
    print(f"Days with A < 0.9       : {(df['Attenuation_Factor'] < 0.9).sum()}")
    print(f"Unprotected Sharpe      : {sharpe(unprotected_rets):.3f}")
    print(f"Protected Sharpe        : {sharpe(protected_rets):.3f}")
    print(f"Unprotected max DD      : {max_dd(unprotected_rets):.1%}")
    print(f"Protected max DD        : {max_dd(protected_rets):.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize tail-risk pipeline results")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/protected_signals.csv"),
        help="CSV from main.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/pipeline_dashboard.png"),
        help="PNG output path",
    )
    parser.add_argument("--title", default="Institutional Tail Risk Attenuator — Pipeline Dashboard")
    args = parser.parse_args()

    df = load_signals(args.input)
    plot_dashboard(df, args.output, args.title)
    print_summary(df)
    print(f"\nDashboard saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
