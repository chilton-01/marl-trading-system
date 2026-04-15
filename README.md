# Regime-Aware Multi-Agent Reinforcement Learning Trading System

> MAPPO-based multi-agent trading on NIFTY-100 stocks with a Gaussian HMM market regime detector. Achieves **Sharpe Ratio 2.411** and **Sortino Ratio 4.59** vs Buy&Hold Sharpe of 1.006.

---

## Key Results

| Metric | MARL + Regime | Buy & Hold | Random |
|---|---|---|---|
| Total Return (%) | **2.17** | 0.90 | 0.37 |
| Sharpe Ratio | **2.411** | 1.006 | 0.424 |
| Sortino Ratio | **4.59** | — | — |
| Calmar Ratio | **3.153** | — | — |
| Max Drawdown (%) | **0.69** | 0.67 | 0.90 |
| Win Rate (%) | **52.38** | — | — |

---

## Novel Contribution

**Market Regime Conditioning** — A 3-state Gaussian HMM (Bear / Sideways / Bull) is trained on daily returns and volatility. The regime one-hot vector is appended to every MAPPO agent's observation at each timestep, allowing agents to adapt portfolio strategy dynamically based on detected market conditions.

| Regime | Training Days | Backtest Days |
|---|---|---|
| Bear 🐻 | 1425 (52.6%) | 75 (59.5%) |
| Sideways ↔ | 1106 (40.8%) | 45 (35.7%) |
| Bull 🐂 | 177 (6.5%) | 6 (4.8%) |

---

## Architecture

```
NIFTY-100 Minute Data (3.7GB)
        │
        ▼
Daily Resampling + Feature Engineering (46 features/stock)
        │
        ├──► Gaussian HMM Regime Detector (3 states)
        │           │ regime one-hot
        ├──► CNN Predictor (1D-CNN, per stock)
        │           │ return prediction
        ├──► XGBoost Risk Manager (per stock)
        │           │ risk score
        ▼
Regime-Aware MultiAgent Trading Environment
        │
        ▼
MAPPO — Actor (233,880 params) + Critic (1,046,529 params)
  obs_dim = 126 (includes 3 regime features)
  3 agents: predictor · risk_manager · liquidator
        │
        ▼
Backtest Engine → Results
```

---

## Dataset

- **Source:** [NIFTY-100 with Indicators — Kaggle](https://www.kaggle.com/datasets/debashis74017/algo-trading-data-nifty-100-data-with-indicators)
- **Stocks:** RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK, SBIN, AXISBANK, WIPRO
- **Raw:** ~1M minute-level rows per stock → resampled to 2720 daily rows
- **Features:** 46 per stock (RSI, MACD, Bollinger Bands, ATR, volume ratios, return windows)

---

## Notebooks

| Notebook | Description |
|---|---|
| `01_data_pipeline.ipynb` | Kaggle auth, dataset download, resample to daily, feature engineering |
| `02_models_training.ipynb` | HMM regime detector, CNN predictor, XGBoost risk manager, MAPPO training (150 episodes) |
| `03_backtesting.ipynb` | Full backtest vs baselines, regime-shaded equity curve, drawdown plot |
| `04_results_dashboard.ipynb` | Results JSON export, live Gradio dashboard |

---

## Results Plots

| Plot | Description |
|---|---|
| `results/01_regime_detection.png` | HMM regime timeline over 2708 days |
| `results/02_training_convergence.png` | Episode return & Sharpe during training |
| `results/03_backtest_regime_shading.png` | Equity curve with regime-shaded background |
| `results/04_drawdown_comparison.png` | Drawdown: MARL vs Buy&Hold vs Random |
| `results/05_xgb_feature_importance.png` | XGBoost feature importances per stock |
| `results/06_regime_specific_returns.png` | Per-regime mean returns |
| `results/07_metrics_table.png` | Full metrics summary table |

---

## Tech Stack

`Python 3.11` · `PyTorch` · `PettingZoo` · `hmmlearn` · `XGBoost` · `scikit-learn` · `ta` · `kagglehub` · `Gradio`

---

## How to Run

```bash
# Recommended: Google Colab (T4 GPU)
# 1. Upload kaggle.json for dataset access
# 2. Run notebooks in order: 01 → 02 → 03 → 04

pip install -r requirements.txt
```

> **Note:** Training requires ~2GB VRAM. Full run on Colab T4 takes ~45 minutes for 150 episodes.

---

## Course

M.Tech CSE (AIML) — MASET697, VIT Vellore
