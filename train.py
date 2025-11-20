import json
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from model import ForecastTransformer
from data import make_synthetic, TSDataset
from utils import mase, smape
import argparse
import os

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def train_loop(model, opt, loss_fn, loader, device):
    model.train()
    total = 0.0
    for x,y in loader:
        x = x.to(device).unsqueeze(-1).float()
        y = y.to(device).float()
        pred, _ = model(x)
        # predict last horizon values
        pred_h = pred[:, -y.size(1):, 0]
        loss = loss_fn(pred_h, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    return total/len(loader)

def eval_loop(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device).unsqueeze(-1).float()
            y = y.to(device).float()
            pred, _ = model(x)
            pred_h = pred[:, -y.size(1):, 0]
            ys.append(y.cpu().numpy())
            ps.append(pred_h.cpu().numpy())
    ys = np.concatenate(ys, axis=0)
    ps = np.concatenate(ps, axis=0)
    return ys, ps

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.json')
    args = parser.parse_args()
    cfg = json.load(open(args.config))
    set_seed(cfg.get('seed',42))

    df = make_synthetic(n=3000)
    ds = TSDataset(df, cfg['window'], cfg['horizon'])
    (X_train,Y_train),(X_val,Y_val) = ds.get_splits()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ForecastTransformer(d_model=cfg['d_model'], num_heads=cfg['num_heads'],
                                num_layers=cfg['num_layers'], input_size=1, dropout=cfg['dropout']).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    loss_fn = torch.nn.MSELoss()

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(Y_train)), batch_size=cfg['batch_size'], shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val), torch.tensor(Y_val)), batch_size=cfg['batch_size'], shuffle=False)

    best_val = float('inf')
    patience = cfg.get('patience', 5)
    counter = 0
    save_path = cfg.get('save_path','checkpoints/model.pt')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for epoch in range(cfg['epochs']):
        tr_loss = train_loop(model, opt, loss_fn, train_loader, device)
        ys, ps = eval_loop(model, val_loader, device)
        # evaluate on horizon last step flattened per sample
        val_loss = np.mean((ys - ps)**2)
        print(f'Epoch {epoch} | train_loss {tr_loss:.6f} | val_mse {val_loss:.6f}')
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), save_path)
            counter = 0
        else:
            counter += 1
        if counter >= patience:
            print('Early stopping')
            break

    # load best and final eval + metrics
    model.load_state_dict(torch.load(save_path))
    ys, ps = eval_loop(model, val_loader, device)
    # compute MASE and sMAPE using original (unscaled) reference sequences
    # here we approximate naive ref from validation input windows
    naive_ref = X_val[:, -1]  # last value as naive sequence baseline for each sample
    # flatten
    ys_flat = ys.flatten()
    ps_flat = ps.flatten()
    mase_score = mase(ys_flat, ps_flat, naive_ref)
    smape_score = smape(ys_flat, ps_flat)
    print(f'Final metrics: MASE={mase_score:.6f}, sMAPE={smape_score:.6f}')

if __name__ == '__main__':
    main()
