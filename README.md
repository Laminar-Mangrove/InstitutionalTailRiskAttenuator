# Institutional Tail Risk Attenuator

A Python pipeline for **regime-aware position sizing** and **path-dependent tail-risk defense**.

It combines a walk-forward Gaussian HMM with a dynamic attenuator that scales exposure down when volatility breaches its own recent history and/or the strategy equity curve enters drawdown.

Built by [Laminar Mangrove Labs](https://github.com/Laminar-Mangrove).

---

## Overview

Most risk stacks ask: *how bad could tails be?* This project asks: *given the current regime, vol level, and our path so far, how much should we hold today?*

| Layer | Role |
|---|---|
| **Production HMM Engine** | Detects Calm / Normal / Stress regimes and outputs a vol-targeted position |
| **Tail Risk Attenuator** | Second-line defense: smooth logistic cut when vol or drawdown stress is extreme |

```
OHLC → Garman–Klass vol + returns
     → Walk-forward HMM → Target_Position
     → Path-dependent attenuator → Protected_Position
     → Net returns (T+1 execution + friction)
```

---

## Features

- **Walk-forward HMM** on daily returns and lagged Garman–Klass volatility (no look-ahead on training)
- **Three regimes**: Calm, Normal, Stress (Regime 2 = minimal exposure)
- **Inverse-vol sizing** toward a configurable annualized target vol (default 12%)
- **Nonparametric vol shock** via rolling 95th-percentile GK vol threshold
- **Path-dependent attenuation** using strategy drawdown feedback
- **T+1 execution** with transaction costs and vol-scaled slippage
- **Synthetic Regime-2 data** for offline testing without market data
- **17 unit/integration tests**
- **Visualization dashboard** from CSV output

---

## Installation

```bash
git clone https://github.com/Laminar-Mangrove/InstitutionalTailRiskAttenuator.git
cd InstitutionalTailRiskAttenuator

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

**Requirements:** Python 3.9+, NumPy, Pandas, hmmlearn, scikit-learn, yfinance, pytest, matplotlib.

---

## Quick start

### Synthetic demo (offline)

```bash
.venv/bin/python main.py --synthetic
```

### Live data (Yahoo Finance)

```bash
.venv/bin/python main.py --ticker SPY --period 10y
```

Output is written to `outputs/protected_signals.csv` by default.

### Visualize results

```bash
.venv/bin/python visualize_results.py
```

Generates `outputs/pipeline_dashboard.png` (equity curve, positions, vol shock zone, regimes, drawdown).

### Run tests

```bash
.venv/bin/python -m pytest -q
```

---

## Project structure

```
├── main.py                          # CLI pipeline runner
├── visualize_results.py               # Dashboard from CSV output
├── requirements.txt
├── pytest.ini
├── src/
│   ├── garman_klass.py              # GK volatility estimator
│   ├── production_hmm_engine.py     # Walk-forward HMM + position sizing
│   └── tail_risk_attenuator.py      # Path-dependent attenuation
└── tests/
    ├── fixtures.py                  # Synthetic Regime-2 panels
    ├── test_attenuator.py
    ├── test_hmm_engine.py
    └── test_integration.py
```

---

## How it works

### 1. Garman–Klass volatility

Per-day variance from OHLC bars:

\[
\hat\sigma^2_{\mathrm{GK}} = \tfrac{1}{2}(\ln H/L)^2 - (2\ln 2 - 1)(\ln C/O)^2
\]

Rolling mean → annualized `GK_Vol`.

### 2. HMM engine

- Fits a 3-state Gaussian HMM on `[Log_Ret, lagged GK_Vol]` using only past data
- Refits every 21 days on a 504-day window
- Maps states to Calm / Normal / Stress by vol and return profile
- Target position:

\[
w_t = \mathrm{clip}\!\left(\text{regime\_scalar}_t \cdot \frac{\sigma_{\mathrm{target}}}{\mathrm{GK\_Vol}_t},\; [0,\,1.5]\right)
\]

Default regime scalars: `(1.0, 0.65, 0.15)`.

### 3. Tail-risk attenuator

Vol shock relative to a rolling 126-day 95th percentile:

\[
s^{\mathrm{vol}}_t = \max(0,\; \mathrm{GK\_Vol}_t - q_{0.95})
\]

Attenuation factor via generalized logistic:

\[
A_t = \frac{2}{1 + \exp\!\left(\dfrac{s^{\mathrm{vol}}_t \cdot e^{\gamma_p DD_t} + \gamma_d DD_t}{\delta}\right)}
\]

Protected position: \(w^*_t = w_t \cdot A_t\).

---

## Output columns

| Column | Description |
|---|---|
| `Target_Position` | HMM desired weight |
| `Vol_Threshold` | Rolling 95th %ile GK vol baseline |
| `Attenuation_Factor` | Fraction of target kept (0–1) |
| `Protected_Position` | Final defended weight |
| `Net_Protected_Ret` | Strategy return after T+1 lag and friction |
| `state` | HMM regime label (Calm / Normal / Stress) |

---

## Configuration

Key defaults in `HMMEngineConfig` and `InstitutionalTailRiskAttenuator`:

| Parameter | Default | Meaning |
|---|---|---|
| `lookback_window` | 504 | HMM training window (days) |
| `target_vol` | 0.12 | Annualized vol target |
| `vol_lookback` | 126 | Attenuator vol threshold window |
| `extreme_quantile` | 0.95 | Vol shock percentile trigger |
| `gamma_path` | 2.5 | Drawdown amplifies vol sensitivity |
| `gamma_dd` | 3.0 | Direct drawdown penalty |
| `max_position_decay` | 0.15 | Logistic steepness |

---

## Disclaimer

This repository is **research and engineering software**, not investment advice. Backtests use simplified execution assumptions. Past performance does not guarantee future results. Use at your own risk.

---

## License

See repository license file (if present). Contact [Laminar Mangrove Labs](https://github.com/Laminar-Mangrove) for usage questions.
