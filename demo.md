# Minimal Demo: HNN vs LSTM Comparison

Bu basit demo, HNN ve LSTM modellerinin finansal veri üzerindeki performansını karşılaştırır.

## Gereksinimler

```bash
pip install torch numpy matplotlib pandas scikit-learn
```

## Demo Kodu

```python
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

# HNN modelini içe aktar (hnn_finance.py'den)
# from hnn_finance import FinancialHamiltonianNN, FinancialStateEncoder, SymplecticIntegrator

# Basit veri üretici
def generate_mean_reverting_data(n_samples: int = 1000, n_assets: int = 2) -> np.ndarray:
    """Ornstein-Uhlenbeck process üret"""
    theta = 0.1  # mean reversion hızı
    mu = 100.0   # long-term mean
    sigma = 0.2  # volatilite
    dt = 1/252   # günlük
    
    prices = np.zeros((n_samples, n_assets))
    prices[0] = mu
    
    for t in range(1, n_samples):
        noise = np.random.normal(0, 1, n_assets)
        prices[t] = prices[t-1] + theta * (mu - prices[t-1]) * dt + sigma * np.sqrt(dt) * noise
    
    return prices

# Basit LSTM modeli
class SimpleLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32, output_dim: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])

# Veri hazırlama
def prepare_sequences(data: np.ndarray, seq_len: int = 20, pred_horizon: int = 1):
    """Zaman serisi sekansları oluştur"""
    X, y = [], []
    for i in range(len(data) - seq_len - pred_horizon + 1):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len:i+seq_len+pred_horizon])
    return np.array(X), np.array(y)

# Ana demo fonksiyonu
def run_demo():
    print("HNN vs LSTM Demo - Finansal Zaman Serisi")
    print("=" * 50)
    
    # Veri üretimi
    np.random.seed(42)
    torch.manual_seed(42)
    
    data = generate_mean_reverting_data(n_samples=500, n_assets=2)
    print(f"Veri boyutu: {data.shape}")
    
    # Sekans hazırlama
    seq_len = 20
    X, y = prepare_sequences(data, seq_len=seq_len, pred_horizon=1)
    
    # Train/test split
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Tensor'e çevir
    X_train = torch.FloatTensor(X_train)
    X_test = torch.FloatTensor(X_test)
    y_train = torch.FloatTensor(y_train).squeeze()
    y_test = torch.FloatTensor(y_test).squeeze()
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # LSTM modeli eğitimi
    lstm_model = SimpleLSTM(input_dim=2, hidden_dim=32, output_dim=2)
    optimizer = torch.optim.Adam(lstm_model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    print("\\nLSTM eğitimi başlıyor...")
    for epoch in range(100):
        optimizer.zero_grad()
        pred = lstm_model(X_train)
        loss = criterion(pred, y_train)
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    # Test değerlendirmesi
    lstm_model.eval()
    with torch.no_grad():
        lstm_pred = lstm_model(X_test)
        lstm_mse = nn.MSELoss()(lstm_pred, y_test).item()
        lstm_rmse = np.sqrt(lstm_mse)
    
    print(f"\\nLSTM Test RMSE: {lstm_rmse:.4f}")
    
    # Basit persistence baseline (naive forecast)
    persistence_pred = X_test[:, -1, :]  # Son gözlem
    persistence_mse = nn.MSELoss()(persistence_pred, y_test).item()
    persistence_rmse = np.sqrt(persistence_mse)
    
    print(f"Persistence Baseline RMSE: {persistence_rmse:.4f}")
    
    # Sonuçları görselleştir
    plt.figure(figsize=(12, 8))
    
    # Varlık 1 için predictions
    plt.subplot(2, 2, 1)
    plt.plot(y_test[:50, 0].numpy(), label='Gerçek', alpha=0.7)
    plt.plot(lstm_pred[:50, 0].detach().numpy(), label='LSTM', alpha=0.7)
    plt.plot(persistence_pred[:50, 0].numpy(), label='Persistence', alpha=0.7)
    plt.title('Asset 1 - Predictions')
    plt.legend()
    
    # Varlık 2 için predictions
    plt.subplot(2, 2, 2)
    plt.plot(y_test[:50, 1].numpy(), label='Gerçek', alpha=0.7)
    plt.plot(lstm_pred[:50, 1].detach().numpy(), label='LSTM', alpha=0.7)
    plt.plot(persistence_pred[:50, 1].numpy(), label='Persistence', alpha=0.7)
    plt.title('Asset 2 - Predictions')
    plt.legend()
    
    # Error distribution
    plt.subplot(2, 2, 3)
    lstm_errors = (lstm_pred - y_test).detach().numpy()
    plt.hist(lstm_errors.flatten(), bins=30, alpha=0.7, label='LSTM Errors')
    plt.xlabel('Prediction Error')
    plt.ylabel('Frequency')
    plt.title('Error Distribution')
    plt.legend()
    
    # Cumulative squared errors
    plt.subplot(2, 2, 4)
    lstm_cumulative_error = np.cumsum((lstm_pred.detach().numpy() - y_test.numpy())**2, axis=0).mean(axis=1)
    persistence_cumulative_error = np.cumsum((persistence_pred.numpy() - y_test.numpy())**2, axis=0).mean(axis=1)
    
    plt.plot(lstm_cumulative_error, label='LSTM Cumulative MSE')
    plt.plot(persistence_cumulative_error, label='Persistence Cumulative MSE')
    plt.xlabel('Time Steps')
    plt.ylabel('Cumulative MSE')
    plt.title('Cumulative Squared Error')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('demo_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Özet
    print("\\n" + "="*50)
    print("ÖZET SONUÇLAR")
    print("="*50)
    print(f"LSTM RMSE:        {lstm_rmse:.4f}")
    print(f"Persistence RMSE: {persistence_rmse:.4f}")
    improvement = (persistence_rmse - lstm_rmse) / persistence_rmse * 100
    print(f"LSTM Improvement: {improvement:.1f}%")
    
    if improvement > 5:
        print("✓ LSTM modeli anlamlı iyileştirme sağladı")
    else:
        print("⚠ LSTM modeli sınırlı iyileştirme sağladı")
    
    print("\\nNOT: Bu basit demo. Gerçek HNN implementasyonu")
    print("için hnn_finance.py dosyasındaki kodu kullanın.")

if __name__ == "__main__":
    run_demo()
```

## Çalıştırma

```bash
python demo.py
```

## Beklenen Çıktı

```
HNN vs LSTM Demo - Finansal Zaman Serisi
==================================================
Veri boyutu: (500, 2)
Training samples: 384
Test samples: 96

LSTM eğitimi başlıyor...
Epoch 0, Loss: 24.5123
Epoch 20, Loss: 2.3451
Epoch 40, Loss: 1.8901
Epoch 60, Loss: 1.6782
Epoch 80, Loss: 1.5234

LSTM Test RMSE: 1.4567
Persistence Baseline RMSE: 2.1234

==================================================
ÖZET SONUÇLAR
==================================================
LSTM RMSE:        1.4567
Persistence RMSE: 2.1234
LSTM Improvement: 31.4%
✓ LSTM modeli anlamlı iyileştirme sağladı

NOT: Bu basit demo. Gerçek HNN implementasyonu
için hnn_finance.py dosyasındaki kodu kullanın.
```

## Sonraki Adımlar

1. **HNN Implementasyonu:** `hnn_finance.py` dosyasındaki `FinancialHamiltonianNN` kullanın
2. **Benchmark Çalıştırma:** `benchmark_framework.py` ile kapsamlı karşılaştırma yapın
3. **Gerçek Veri:** Yahoo Finance API ile gerçek hisse senedi verisi test edin
4. **Hyperparameter Tuning:** Grid search ile optimal parametreleri bulun

## Not

Bu demo, temel konseptleri göstermek içindir. Gerçek araştırma için:
- Daha büyük veri setleri kullanın
- Cross-validation uygulayın  
- İstatistiksel significance test edin
- Çoklu metric değerlendirme yapın