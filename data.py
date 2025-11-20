import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def make_synthetic(n=2000):
    t = np.arange(n)
    series = np.sin(t/10) + 0.5*np.sin(t/50) + 0.1*np.random.randn(n)
    return pd.DataFrame({'y': series, 'ds': pd.date_range(start='2000-01-01', periods=n, freq='H')})

class TSDataset:
    def __init__(self, series, window, horizon, scaler=None):
        self.series = series
        self.window = window
        self.horizon = horizon
        self.scaler = scaler or StandardScaler()
        vals = series['y'].values.reshape(-1,1)
        self.scaled = self.scaler.fit_transform(vals).flatten()

    def get_splits(self, train_frac=0.8):
        n = len(self.scaled)
        cut = int(n*train_frac)
        return self._make_dataset(0, cut), self._make_dataset(cut - self.window, n)

    def _make_dataset(self, start, end):
        X, Y = [], []
        for i in range(start, end - self.window - self.horizon + 1):
            x = self.scaled[i:i+self.window]
            y = self.scaled[i+self.window:i+self.window+self.horizon]
            X.append(x)
            Y.append(y)
        return np.stack(X), np.stack(Y)
