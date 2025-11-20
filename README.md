# Advanced Time Series Forecasting — Transformer + Baselines

This repository is an advanced, production-oriented time-series forecasting project designed to maximize evaluation metrics (MASE, sMAPE, MSE) and interpretability via attention weights.

## Highlights
- Custom multi-head self-attention Transformer implemented from scratch (PyTorch).
- Multi-horizon forecasting with teacher forcing during training.
- Data pipeline supporting seasonal decomposition, scaling, and feature engineering.
- Baselines: Prophet and XGBoost comparisons.
- Evaluation: MASE, sMAPE, MSE, MAE and model checkpointing.
- Hyperparameter tuning scaffold (Optuna-ready).
- Jupyter notebook for quick experimentation and plots.

## Quickstart
1. Create a virtualenv and install requirements:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
2. Run training (example synthetic data included):
```bash
python src/train.py --config configs/default.json
```
3. Compare with baselines:
```bash
python src/compare.py --config configs/default.json
```

## Structure
- `src/` — core code (model, data, training, utils)
- `notebooks/` — demo notebook
- `configs/` — example JSON configs
