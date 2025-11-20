import numpy as np

def mase(y_true, y_pred, naive_ref):
    # y_true, y_pred, naive_ref are 1D numpy arrays (or same-shaped)
    denom = np.mean(np.abs(naive_ref[1:] - naive_ref[:-1]))
    return np.mean(np.abs(y_true - y_pred)) / (denom + 1e-9)

def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0 + 1e-9
    return np.mean(np.abs(y_true - y_pred) / denom) * 100.0
