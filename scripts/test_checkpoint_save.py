import torch
import numpy as np
from pathlib import Path
from advanced_financial_comparison import AdvancedLSTM, AdvancedModelComparison

# Create tiny random dataset
X = np.random.randn(10, 60, 5).astype('float32')
y = np.random.randn(10, 1).astype('float32')

X_t = torch.FloatTensor(X)
y_t = torch.FloatTensor(y)

model = AdvancedLSTM(input_dim=5, hidden_dim=32, num_layers=1)
comp = AdvancedModelComparison(symbols=[])  # won't download anything

# call train_model directly
train_losses, val_losses = comp.train_model(model, X_t, y_t, X_t, y_t, epochs=1, lr=1e-3, save_meta={'symbol':'TEST','model_name':'AdvancedLSTM'})

# List models dir
p = Path('models')
files = list(p.glob('TEST_AdvancedLSTM_*.pt'))
print('Checkpoint files:', files)
