import argparse
import json
from data import make_synthetic, TSDataset
import numpy as np
from prophet import Prophet
import xgboost as xgb
from sklearn.metrics import mean_squared_error
from utils import mase, smape

def run_prophet(df, horizon):
    m = Prophet()
    m.fit(df.rename(columns={'ds':'ds','y':'y'}))
    future = m.make_future_dataframe(periods=horizon, freq='H')
    fc = m.predict(future)
    return fc['yhat'].values[-horizon:]

def run_xgboost(train_X, train_y, test_X):
    # train per-horizon model quickly (one model for each horizon step)
    preds = []
    for h in range(train_y.shape[1]):
        model = xgb.XGBRegressor(n_estimators=100, verbosity=0)
        model.fit(train_X, train_y[:,h])
        preds.append(model.predict(test_X))
    return np.stack(preds, axis=1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.json')
    args = parser.parse_args()
    cfg = json.load(open(args.config))

    df = make_synthetic(n=2000)
    ds = TSDataset(df, cfg['window'], cfg['horizon'])
    (X_train,Y_train),(X_val,Y_val) = ds.get_splits(train_frac=0.9)

    # Prophet (single-step demonstration) — use last timestamps
    p_forecast = run_prophet(df, cfg['horizon'])
    # XGBoost
    # flatten window features
    train_X = X_train
    test_X = X_val
    xgb_pred = run_xgboost(train_X, Y_train, test_X)

    print('Baseline evaluations (MSE on flattened horizon):')
    print('XGBoost MSE:', mean_squared_error(Y_val.reshape(-1), xgb_pred.reshape(-1)))
    print('Prophet example (last horizon MSE):', mean_squared_error(Y_val[:,-cfg['horizon']], p_forecast))
