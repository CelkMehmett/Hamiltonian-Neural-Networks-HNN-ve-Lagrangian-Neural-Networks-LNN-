import random
import json
import os
from datetime import datetime
import numpy as np
import torch
from pathlib import Path

# Ensure top-level package import works
import sys
sys.path.append('.')

from advanced_financial_comparison import YahooFinanceDataLoader, AdvancedHamiltonianNN, AdvancedLagrangianNN

# Settings
SYMBOLS = ['AAPL', 'XOM']
TRIALS_PER_MODEL = 6
EPOCHS = 20
SEQUENCE_LENGTH = 60
RESULTS_DIR = 'advanced_results'
MODELS_DIR = 'models'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def train_quick(model, X_train, y_train, X_val, y_val, epochs=20, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    X_train = torch.FloatTensor(X_train).to(device)
    y_train = torch.FloatTensor(y_train).to(device)
    X_val = torch.FloatTensor(X_val).to(device)
    y_val = torch.FloatTensor(y_val).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = torch.nn.MSELoss()
    best_val = float('inf')
    best_state = None
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        try:
            if isinstance(model, (AdvancedHamiltonianNN, AdvancedLagrangianNN)):
                pred, _ = model(X_train)
            else:
                pred = model(X_train)
            loss = crit(pred, y_train)
            loss.backward()
            opt.step()

            model.eval()
            with torch.no_grad():
                if isinstance(model, (AdvancedHamiltonianNN, AdvancedLagrangianNN)):
                    vpred, _ = model(X_val)
                else:
                    vpred = model(X_val)
                vloss = crit(vpred, y_val).item()

            if vloss < best_val:
                best_val = vloss
                best_state = model.state_dict()
        except Exception as e:
            print('Train error:', e)
            break
    return best_val, best_state


def run_tuning():
    loader = YahooFinanceDataLoader()

    for model_type in ['HNN', 'LNN']:
        results = []
        for symbol in SYMBOLS:
            print(f'Hyperparam tuning for {model_type} on {symbol}')
            df = loader.download_data([symbol], period='2y', interval='1d').get(symbol)
            if df is None:
                print('No data for', symbol)
                continue
            X, y = loader.prepare_sequences(df, sequence_length=SEQUENCE_LENGTH)
            if len(X) < 200:
                print('Not enough sequences for', symbol)
                continue

            # train/val split
            split = int(len(X) * 0.7)
            X_train, X_val = X[:split], X[split:split+int(0.15*len(X))]
            y_train, y_val = y[:split], y[split:split+int(0.15*len(X))]

            best_overall = {'val_loss': float('inf')}

            for trial in range(TRIALS_PER_MODEL):
                # sample hyperparams
                hidden = random.choice([32, 64, 128])
                lr = random.choice([1e-3, 5e-4, 1e-4])
                depth = random.choice([1, 2, 3])

                input_dim = X.shape[-1]
                # For HNN/LNN we expect input_flat dims; create model accordingly
                try:
                    if model_type == 'HNN':
                        # HNN constructor in file expects flattened dimension in some usages; we will pass input_dim * sequence_length
                        model = AdvancedHamiltonianNN(input_dim * SEQUENCE_LENGTH, hidden_dim=hidden, num_layers=depth)
                    else:
                        model = AdvancedLagrangianNN(input_dim * SEQUENCE_LENGTH, hidden_dim=hidden)

                    val_loss, state = train_quick(model, X_train, y_train, X_val, y_val, epochs=EPOCHS, lr=lr)

                    rec = {
                        'symbol': symbol,
                        'trial': trial,
                        'hidden': hidden,
                        'lr': lr,
                        'depth': depth,
                        'val_loss': float(val_loss)
                    }
                    results.append(rec)

                    if val_loss < best_overall['val_loss']:
                        best_overall = rec.copy()
                        # save checkpoint
                        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                        ckpt_name = f"{symbol}_{model_type}_best_{ts}.pt"
                        ckpt_path = os.path.join(MODELS_DIR, ckpt_name)
                        torch.save(state, ckpt_path)

                except Exception as e:
                    print('Model instantiation/training failed:', e)
                    continue

        out_path = os.path.join(RESULTS_DIR, f'hyperparam_tuning_{model_type}.json')
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print('Wrote', out_path)


if __name__ == '__main__':
    run_tuning()
