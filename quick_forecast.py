"""
Quick forecast runner

Runs short LSTM and GRU forecasts for a single symbol (AAPL) using the
existing `AdvancedLSTM`, `AdvancedGRU`, and `YahooFinanceDataLoader` code.
This is a fast smoke-test (few epochs) to produce a forecast plot and RMSE.
"""

import os
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import torch

# Import classes from advanced_financial_comparison
from advanced_financial_comparison import (
    YahooFinanceDataLoader, AdvancedLSTM, AdvancedGRU, 
    AdvancedHamiltonianNN, AdvancedLagrangianNN, device
)


def run_quick_forecast(symbol='AAPL', sequence_length=60, epochs=10):
    os.makedirs('advanced_results', exist_ok=True)
    loader = YahooFinanceDataLoader()
    # Try 2 years of daily data first to have enough training windows
    data = loader.download_data([symbol], period='2y', interval='1d')
    if symbol not in data:
        print('No data downloaded, aborting')
        return
    df = data[symbol]
    X, y = loader.prepare_sequences(df, sequence_length=sequence_length)
    # If not enough windows, fall back to a shorter sequence length (30)
    if len(X) < 200:
        print(f'⚠️ Only {len(X)} sequence windows available with sequence_length={sequence_length}. Trying sequence_length=30 fallback.')
        sequence_length_fallback = 30
        X, y = loader.prepare_sequences(df, sequence_length=sequence_length_fallback)
        if len(X) < 50:
            print(f'Not enough data for quick forecast after fallback (only {len(X)} windows). Need more historical data or reduce sequence length further.')
            return
        else:
            sequence_length = sequence_length_fallback
            print(f'Fallback successful: using sequence_length={sequence_length} with {len(X)} windows')
    # Split
    split = int(len(X) * 0.8)
    X_train = torch.FloatTensor(X[:split]).to(device)
    y_train = torch.FloatTensor(y[:split]).to(device)
    X_test = torch.FloatTensor(X[split:]).to(device)
    y_test = torch.FloatTensor(y[split:]).to(device)

    input_dim = X.shape[-1]
    flattened_dim = input_dim * sequence_length  # For HNN/LNN that expect flattened input

    models = {
        'LSTM': AdvancedLSTM(input_dim, hidden_dim=64, num_layers=1, dropout=0.1),
        'GRU': AdvancedGRU(input_dim, hidden_dim=64, num_layers=1, dropout=0.1),
        'HNN': AdvancedHamiltonianNN(flattened_dim, hidden_dim=64),
        'LNN': AdvancedLagrangianNN(flattened_dim, hidden_dim=64)
    }

    results = {}

    for name, model in models.items():
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.MSELoss()
        print(f"Training {name} for {epochs} epochs...")
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            try:
                # Handle different model output formats
                if name in ['HNN', 'LNN']:
                    # These models return (prediction, energy/lagrangian)
                    pred, _ = model(X_train)
                else:
                    pred = model(X_train)
                
                loss = loss_fn(pred, y_train)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if epoch % 2 == 0:
                    print(f"{name} Epoch {epoch}/{epochs} Loss: {loss.item():.6f}")
            except Exception as e:
                print(f"⚠️ Training error for {name} at epoch {epoch}: {e}")
                break
        # Eval
        model.eval()
        with torch.no_grad():
            try:
                # Handle different model output formats
                if name in ['HNN', 'LNN']:
                    # These models return (prediction, energy/lagrangian)
                    pred_test, _ = model(X_test)
                else:
                    pred_test = model(X_test)
                
                pred_test = pred_test.cpu().numpy()
                y_test_np = y_test.cpu().numpy()
                pred_prices = loader.price_scaler.inverse_transform(pred_test)
                true_prices = loader.price_scaler.inverse_transform(y_test_np)
                mse = np.mean((pred_prices - true_prices) ** 2)
                rmse = np.sqrt(mse)
                results[name] = {
                    'pred': pred_prices.flatten(),
                    'true': true_prices.flatten(),
                    'rmse': rmse
                }
                print(f"{name} RMSE: {rmse:.4f}")
            except Exception as e:
                print(f"⚠️ Error evaluating {name}: {e}")
                results[name] = {
                    'pred': np.zeros_like(y_test.cpu().numpy().flatten()),
                    'true': loader.price_scaler.inverse_transform(y_test.cpu().numpy()).flatten(),
                    'rmse': float('inf'),
                    'error': str(e)
                }

    # Plot all models
    plt.figure(figsize=(15, 8))
    
    # Get actual prices (use first valid model's true values)
    actual_prices = None
    for r in results.values():
        if 'error' not in r:
            actual_prices = r['true']
            break
    
    if actual_prices is not None:
        plt.plot(actual_prices, label='Actual', linewidth=2, alpha=0.8, color='black')
        
        # Plot predictions from each model
        colors = ['blue', 'red', 'green', 'orange']
        for i, (name, r) in enumerate(results.items()):
            if 'error' not in r and r['rmse'] != float('inf'):
                plt.plot(r['pred'], label=f'{name} Pred (RMSE: {r["rmse"]:.2f})', 
                        alpha=0.7, color=colors[i % len(colors)])
    
    plt.title(f'{symbol} All Models Forecast Comparison ({datetime.now().strftime("%Y-%m-%d")})')
    plt.xlabel('Time Steps')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'advanced_results/{symbol}_all_models_forecast.png', dpi=200, bbox_inches='tight')
    plt.show()

    # Save detailed summary
    with open('advanced_results/all_models_forecast_summary.txt', 'w') as f:
        f.write(f"{symbol} All Models Forecast Summary\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Training epochs: {epochs}\n")
        f.write(f"Sequence length: {sequence_length}\n")
        f.write("=" * 50 + "\n")
        
        # Sort by RMSE
        sorted_results = sorted(results.items(), key=lambda x: x[1].get('rmse', float('inf')))
        
        for name, r in sorted_results:
            if 'error' in r:
                f.write(f"{name}: ERROR - {r['error']}\n")
            else:
                f.write(f"{name}: RMSE = {r['rmse']:.6f}\n")
        
        f.write("\n" + "=" * 50 + "\n")
        f.write("Best performing model: ")
        if sorted_results and sorted_results[0][1].get('rmse', float('inf')) != float('inf'):
            best_model, best_result = sorted_results[0]
            f.write(f"{best_model} (RMSE: {best_result['rmse']:.6f})\n")
        else:
            f.write("None (all models failed)\n")
    
    print(f'All models forecast complete for {symbol}!')
    print('Results saved in advanced_results/:')
    print(f'  - {symbol}_all_models_forecast.png (plot)')
    print('  - all_models_forecast_summary.txt (detailed summary)')
    
    # Print quick summary to console
    print("\nQuick Results Summary:")
    print("-" * 30)
    for name, r in sorted(results.items(), key=lambda x: x[1].get('rmse', float('inf'))):
        if 'error' in r:
            print(f"❌ {name}: FAILED - {r['error']}")
        else:
            print(f"✅ {name}: RMSE = {r['rmse']:.4f}")
    
    return results


if __name__ == '__main__':
    run_quick_forecast()
