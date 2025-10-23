"""
Quick Demo Runner for HNN vs LSTM Comparison
===========================================

Simple executable demo to show HNN vs traditional models.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
from typing import Tuple


def generate_financial_data(n_samples: int = 1000, n_assets: int = 2) -> np.ndarray:
    """Generate synthetic mean-reverting financial data"""
    np.random.seed(42)
    
    theta = 0.1  # mean reversion speed
    mu = 100.0   # long-term mean
    sigma = 0.2  # volatility
    dt = 1/252   # daily time step
    
    prices = np.zeros((n_samples, n_assets))
    prices[0] = mu
    
    for t in range(1, n_samples):
        noise = np.random.normal(0, 1, n_assets)
        dX = theta * (mu - prices[t-1]) * dt + sigma * np.sqrt(dt) * noise
        prices[t] = prices[t-1] + dX
    
    return prices


class SimpleLSTM(nn.Module):
    """Baseline LSTM model for comparison"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 32, output_dim: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


class SimpleHNN(nn.Module):
    """Simplified HNN for demonstration"""
    
    def __init__(self, state_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.state_dim = state_dim
        
        # Hamiltonian network H(q,p)
        self.hamiltonian_net = nn.Sequential(
            nn.Linear(2 * state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # State encoder
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * state_dim)
        )
    
    def hamiltonian(self, q, p):
        """Compute H(q,p)"""
        state = torch.cat([q, p], dim=-1)
        return self.hamiltonian_net(state).squeeze(-1)
    
    def forward(self, x):
        """Forward pass with simplified dynamics"""
        # Encode to (q,p)
        encoded = self.encoder(x)
        q = encoded[:, :self.state_dim]
        p = encoded[:, self.state_dim:]
        
        # Simplified prediction (normally would use symplectic integration)
        q_next = q + 0.01 * p  # Simple Euler step
        
        return q_next


def prepare_sequences(data: np.ndarray, seq_len: int = 20, pred_horizon: int = 1):
    """Create time series sequences"""
    X, y = [], []
    for i in range(len(data) - seq_len - pred_horizon + 1):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len+pred_horizon-1])  # Single step prediction
    return np.array(X), np.array(y)


def train_model(model, X_train, y_train, n_epochs=50, lr=0.001):
    """Train a model"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    losses = []
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        
        if isinstance(model, SimpleLSTM):
            pred = model(X_train)
        else:  # HNN
            pred = model(X_train[:, -1, :])  # Use last time step for HNN
            
        loss = criterion(pred, y_train)
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if epoch % 10 == 0:
            print(f"  Epoch {epoch:2d}: Loss = {loss.item():.4f}")
    
    return losses


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    model.eval()
    with torch.no_grad():
        if isinstance(model, SimpleLSTM):
            pred = model(X_test)
        else:  # HNN
            pred = model(X_test[:, -1, :])
        
        mse = nn.MSELoss()(pred, y_test).item()
        rmse = np.sqrt(mse)
        
        # Mean Absolute Error
        mae = torch.mean(torch.abs(pred - y_test)).item()
        
        # R-squared
        ss_tot = torch.sum((y_test - torch.mean(y_test, dim=0))**2).item()
        ss_res = torch.sum((y_test - pred)**2).item()
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    return {'rmse': rmse, 'mae': mae, 'r2': r2, 'predictions': pred}


def run_demo():
    """Main demo function"""
    print("🚀 HNN vs LSTM Financial Forecasting Demo")
    print("=" * 60)
    
    # Generate data
    print("📊 Generating synthetic financial data...")
    data = generate_financial_data(n_samples=800, n_assets=2)
    print(f"   Data shape: {data.shape}")
    
    # Prepare sequences
    seq_len = 20
    X, y = prepare_sequences(data, seq_len=seq_len)
    
    # Train/test split
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Convert to tensors
    X_train = torch.FloatTensor(X_train)
    X_test = torch.FloatTensor(X_test)
    y_train = torch.FloatTensor(y_train)
    y_test = torch.FloatTensor(y_test)
    
    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")
    
    # Initialize models
    input_dim = data.shape[1]
    lstm_model = SimpleLSTM(input_dim=input_dim, hidden_dim=32, output_dim=input_dim)
    hnn_model = SimpleHNN(state_dim=input_dim, hidden_dim=32)
    
    results = {}
    
    # Train LSTM
    print("\n🧠 Training LSTM model...")
    start_time = time.time()
    lstm_losses = train_model(lstm_model, X_train, y_train, n_epochs=50)
    lstm_train_time = time.time() - start_time
    
    # Evaluate LSTM
    lstm_results = evaluate_model(lstm_model, X_test, y_test)
    lstm_results['train_time'] = lstm_train_time
    results['LSTM'] = lstm_results
    
    # Train HNN
    print("\n⚡ Training HNN model...")
    start_time = time.time()
    hnn_losses = train_model(hnn_model, X_train, y_train, n_epochs=50)
    hnn_train_time = time.time() - start_time
    
    # Evaluate HNN
    hnn_results = evaluate_model(hnn_model, X_test, y_test)
    hnn_results['train_time'] = hnn_train_time
    results['HNN'] = hnn_results
    
    # Persistence baseline
    print("\n📈 Computing persistence baseline...")
    persistence_pred = X_test[:, -1, :]  # Last observation
    persistence_mse = nn.MSELoss()(persistence_pred, y_test).item()
    persistence_rmse = np.sqrt(persistence_mse)
    results['Persistence'] = {'rmse': persistence_rmse, 'mae': 0, 'r2': 0, 'train_time': 0}
    
    # Print results
    print("\n" + "=" * 60)
    print("📊 RESULTS SUMMARY")
    print("=" * 60)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        print(f"  RMSE:         {metrics['rmse']:.4f}")
        if 'mae' in metrics:
            print(f"  MAE:          {metrics['mae']:.4f}")
        if 'r2' in metrics:
            print(f"  R²:           {metrics['r2']:.4f}")
        print(f"  Train Time:   {metrics['train_time']:.2f}s")
    
    # Calculate improvements
    lstm_improvement = (results['Persistence']['rmse'] - results['LSTM']['rmse']) / results['Persistence']['rmse'] * 100
    hnn_improvement = (results['Persistence']['rmse'] - results['HNN']['rmse']) / results['Persistence']['rmse'] * 100
    
    print(f"\n📈 IMPROVEMENTS vs Persistence:")
    print(f"  LSTM: {lstm_improvement:+.1f}%")
    print(f"  HNN:  {hnn_improvement:+.1f}%")
    
    # Best model
    best_model = min(results.keys(), key=lambda k: results[k]['rmse'])
    print(f"\n🏆 Best Model: {best_model} (RMSE: {results[best_model]['rmse']:.4f})")
    
    # Visualization
    print("\n📊 Creating visualizations...")
    create_plots(X_test, y_test, results, lstm_losses, hnn_losses)
    
    return results


def create_plots(X_test, y_test, results, lstm_losses, hnn_losses):
    """Create visualization plots"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Training losses
    axes[0, 0].plot(lstm_losses, label='LSTM', alpha=0.8)
    axes[0, 0].plot(hnn_losses, label='HNN', alpha=0.8)
    axes[0, 0].set_title('Training Losses')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MSE Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Predictions for Asset 1
    n_show = min(50, len(y_test))
    axes[0, 1].plot(y_test[:n_show, 0].numpy(), label='True', linewidth=2, alpha=0.8)
    axes[0, 1].plot(results['LSTM']['predictions'][:n_show, 0].detach().numpy(), 
                    label='LSTM', alpha=0.7, linestyle='--')
    axes[0, 1].plot(results['HNN']['predictions'][:n_show, 0].detach().numpy(), 
                    label='HNN', alpha=0.7, linestyle=':')
    axes[0, 1].set_title('Asset 1 Predictions')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Predictions for Asset 2
    axes[0, 2].plot(y_test[:n_show, 1].numpy(), label='True', linewidth=2, alpha=0.8)
    axes[0, 2].plot(results['LSTM']['predictions'][:n_show, 1].detach().numpy(), 
                    label='LSTM', alpha=0.7, linestyle='--')
    axes[0, 2].plot(results['HNN']['predictions'][:n_show, 1].detach().numpy(), 
                    label='HNN', alpha=0.7, linestyle=':')
    axes[0, 2].set_title('Asset 2 Predictions')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Error distributions
    lstm_errors = (results['LSTM']['predictions'] - y_test).detach().numpy().flatten()
    hnn_errors = (results['HNN']['predictions'] - y_test).detach().numpy().flatten()
    
    axes[1, 0].hist(lstm_errors, bins=30, alpha=0.6, label='LSTM', density=True)
    axes[1, 0].hist(hnn_errors, bins=30, alpha=0.6, label='HNN', density=True)
    axes[1, 0].set_title('Error Distributions')
    axes[1, 0].set_xlabel('Prediction Error')
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # RMSE comparison
    models = ['Persistence', 'LSTM', 'HNN']
    rmses = [results[model]['rmse'] for model in models]
    colors = ['red', 'blue', 'green']
    
    bars = axes[1, 1].bar(models, rmses, color=colors, alpha=0.7)
    axes[1, 1].set_title('RMSE Comparison')
    axes[1, 1].set_ylabel('RMSE')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, rmse in zip(bars, rmses):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{rmse:.3f}', ha='center', va='bottom')
    
    # Scatter plot: True vs Predicted
    axes[1, 2].scatter(y_test.numpy().flatten(), 
                      results['LSTM']['predictions'].detach().numpy().flatten(),
                      alpha=0.5, label='LSTM', s=10)
    axes[1, 2].scatter(y_test.numpy().flatten(), 
                      results['HNN']['predictions'].detach().numpy().flatten(),
                      alpha=0.5, label='HNN', s=10)
    
    # Perfect prediction line
    min_val = min(y_test.min(), results['LSTM']['predictions'].min(), results['HNN']['predictions'].min())
    max_val = max(y_test.max(), results['LSTM']['predictions'].max(), results['HNN']['predictions'].max())
    axes[1, 2].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, label='Perfect')
    
    axes[1, 2].set_title('True vs Predicted')
    axes[1, 2].set_xlabel('True Values')
    axes[1, 2].set_ylabel('Predicted Values')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('hnn_vs_lstm_demo.png', dpi=150, bbox_inches='tight')
    print("   Saved plot: hnn_vs_lstm_demo.png")
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    
    try:
        results = run_demo()
        print("\n✅ Demo completed successfully!")
        print("📁 Check 'hnn_vs_lstm_demo.png' for visualizations")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()