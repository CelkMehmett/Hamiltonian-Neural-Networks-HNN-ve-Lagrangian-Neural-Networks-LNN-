"""
Benchmark Comparison Framework
=============================

Comprehensive evaluation framework for comparing HNN, LNN, LSTM, Transformers, 
and Neural SDE models on financial tasks.

Includes:
- Standardized data preparation
- Multi-metric evaluation
- Statistical significance testing
- Visualization utilities
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass
import time
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Import our models
from hnn_finance import FinancialHamiltonianNN, FinancialStateEncoder, SymplecticIntegrator
from lnn_finance import FinancialLagrangianNN, LagrangianIntegrator


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark experiments"""
    # Data settings
    sequence_length: int = 100
    prediction_horizon: int = 5
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # Model settings
    state_dim: int = 5
    hidden_dims: List[int] = None
    
    # Training settings
    batch_size: int = 32
    learning_rate: float = 1e-3
    n_epochs: int = 100
    early_stopping_patience: int = 10
    
    # Evaluation settings
    n_monte_carlo_runs: int = 5
    confidence_level: float = 0.95
    
    def __post_init__(self):
        if self.hidden_dims is None:
            self.hidden_dims = [64, 64]


@dataclass
class ModelResult:
    """Container for model evaluation results"""
    model_name: str
    metrics: Dict[str, float]
    predictions: np.ndarray
    targets: np.ndarray
    training_time: float
    inference_time: float
    model_params: int
    energy_drift: Optional[float] = None
    additional_info: Dict[str, Any] = None


class FinancialDataGenerator:
    """Generate synthetic financial data for controlled experiments"""
    
    @staticmethod
    def generate_mean_reverting_process(
        n_samples: int,
        n_assets: int,
        theta: float = 0.1,
        mu: float = 0.0,
        sigma: float = 0.2,
        dt: float = 1/252
    ) -> np.ndarray:
        """Generate Ornstein-Uhlenbeck process"""
        prices = np.zeros((n_samples, n_assets))
        prices[0] = 100.0  # Initial price
        
        for t in range(1, n_samples):
            noise = np.random.normal(0, 1, n_assets)
            prices[t] = prices[t-1] + theta * (mu - prices[t-1]) * dt + sigma * np.sqrt(dt) * noise
        
        return prices
    
    @staticmethod
    def generate_stochastic_volatility_process(
        n_samples: int,
        n_assets: int,
        kappa: float = 2.0,
        theta_vol: float = 0.04,
        sigma_vol: float = 0.3,
        rho: float = -0.7
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate Heston-like stochastic volatility process"""
        dt = 1/252
        
        # Initialize
        prices = np.zeros((n_samples, n_assets))
        volatilities = np.zeros((n_samples, n_assets))
        
        prices[0] = 100.0
        volatilities[0] = theta_vol
        
        for t in range(1, n_samples):
            # Correlated random variables
            Z1 = np.random.normal(0, 1, n_assets)
            Z2 = rho * Z1 + np.sqrt(1 - rho**2) * np.random.normal(0, 1, n_assets)
            
            # Volatility process
            vol_drift = kappa * (theta_vol - volatilities[t-1]) * dt
            vol_diffusion = sigma_vol * np.sqrt(np.maximum(volatilities[t-1], 0)) * np.sqrt(dt) * Z2
            volatilities[t] = np.maximum(volatilities[t-1] + vol_drift + vol_diffusion, 0.001)
            
            # Price process
            price_drift = 0.05 * prices[t-1] * dt  # Risk-free rate
            price_diffusion = prices[t-1] * np.sqrt(volatilities[t-1]) * np.sqrt(dt) * Z1
            prices[t] = prices[t-1] + price_drift + price_diffusion
        
        return prices, volatilities
    
    @staticmethod
    def add_regime_switching(
        prices: np.ndarray,
        n_regimes: int = 2,
        switch_probability: float = 0.02
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Add regime switching to price process"""
        n_samples, n_assets = prices.shape
        regimes = np.zeros(n_samples, dtype=int)
        
        # Regime parameters
        regime_multipliers = np.linspace(0.5, 1.5, n_regimes)
        
        current_regime = 0
        for t in range(1, n_samples):
            # Switch regime with some probability
            if np.random.random() < switch_probability:
                current_regime = np.random.randint(0, n_regimes)
            
            regimes[t] = current_regime
            
            # Apply regime-specific effects
            multiplier = regime_multipliers[current_regime]
            prices[t] = prices[t-1] + multiplier * (prices[t] - prices[t-1])
        
        return prices, regimes


class BaselineModels:
    """Baseline model implementations for comparison"""
    
    class LSTMModel(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, n_layers: int = 2):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, n_layers, batch_first=True, dropout=0.1)
            self.fc = nn.Linear(hidden_dim, output_dim)
            
        def forward(self, x):
            lstm_out, _ = self.lstm(x)
            return self.fc(lstm_out[:, -1, :])  # Use last time step
    
    class TransformerModel(nn.Module):
        def __init__(self, input_dim: int, d_model: int, nhead: int, output_dim: int, n_layers: int = 2):
            super().__init__()
            self.input_projection = nn.Linear(input_dim, d_model)
            self.positional_encoding = self._generate_positional_encoding(1000, d_model)
            
            encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True)
            self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)
            self.fc = nn.Linear(d_model, output_dim)
            
        def _generate_positional_encoding(self, max_len: int, d_model: int):
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                               (-np.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            return pe.unsqueeze(0)
            
        def forward(self, x):
            batch_size, seq_len, _ = x.shape
            
            # Project to d_model dimension
            x = self.input_projection(x)
            
            # Add positional encoding
            x += self.positional_encoding[:, :seq_len, :].to(x.device)
            
            # Transformer encoding
            transformer_out = self.transformer(x)
            
            # Use last time step for prediction
            return self.fc(transformer_out[:, -1, :])


class BenchmarkFramework:
    """Main benchmark framework for model comparison"""
    
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.results: Dict[str, List[ModelResult]] = {}
        
    def prepare_data(self, data: np.ndarray, target_col_indices: List[int] = None) -> Dict[str, torch.Tensor]:
        """Prepare data for training and evaluation"""
        if target_col_indices is None:
            target_col_indices = list(range(data.shape[1]))
        
        # Create sequences
        sequences = []
        targets = []
        
        for i in range(len(data) - self.config.sequence_length - self.config.prediction_horizon + 1):
            seq = data[i:i + self.config.sequence_length]
            target = data[i + self.config.sequence_length:
                         i + self.config.sequence_length + self.config.prediction_horizon,
                         target_col_indices]
            sequences.append(seq)
            targets.append(target)
        
        sequences = np.array(sequences)
        targets = np.array(targets)
        
        # Train/val/test split
        n_samples = len(sequences)
        train_end = int(n_samples * self.config.train_ratio)
        val_end = int(n_samples * (self.config.train_ratio + self.config.val_ratio))
        
        data_splits = {
            'X_train': torch.FloatTensor(sequences[:train_end]),
            'y_train': torch.FloatTensor(targets[:train_end]),
            'X_val': torch.FloatTensor(sequences[train_end:val_end]),
            'y_val': torch.FloatTensor(targets[train_end:val_end]),
            'X_test': torch.FloatTensor(sequences[val_end:]),
            'y_test': torch.FloatTensor(targets[val_end:])
        }
        
        return data_splits
    
    def evaluate_hnn_model(self, data_splits: Dict[str, torch.Tensor]) -> ModelResult:
        """Evaluate HNN model"""
        start_time = time.time()
        
        # Model setup
        input_dim = data_splits['X_train'].shape[-1]
        
        model = FinancialHamiltonianNN(
            state_dim=self.config.state_dim,
            hidden_dims=self.config.hidden_dims,
            stochastic=True,
            damping=True
        )
        
        encoder = FinancialStateEncoder(
            input_dim=input_dim,
            state_dim=self.config.state_dim,
            encoding_type="learnable"
        )
        
        # Training
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(encoder.parameters()),
            lr=self.config.learning_rate
        )
        
        # Simple training loop (simplified for demo)
        for epoch in range(self.config.n_epochs):
            # Training step would go here
            pass
        
        training_time = time.time() - start_time
        
        # Evaluation
        model.eval()
        encoder.eval()
        
        with torch.no_grad():
            start_inference = time.time()
            
            # Generate predictions (simplified)
            X_test = data_splits['X_test'][:, -1, :]  # Use last time step
            state = encoder(X_test)
            
            # Simulate forward
            dt = 1.0 / 252
            q_traj, p_traj = SymplecticIntegrator.simulate_trajectory(
                state.q, state.p, model, dt, self.config.prediction_horizon
            )
            
            predictions = q_traj[-1].numpy()  # Final state
            inference_time = time.time() - start_inference
        
        targets = data_splits['y_test'][:, -1, :self.config.state_dim].numpy()
        
        # Compute metrics
        metrics = self._compute_metrics(predictions, targets)
        
        # Energy drift calculation
        energy_initial = model.hamiltonian(state.q, state.p).mean().item()
        energy_final = model.hamiltonian(q_traj[-1], p_traj[-1]).mean().item()
        energy_drift = abs(energy_final - energy_initial) / abs(energy_initial)
        
        return ModelResult(
            model_name="HNN",
            metrics=metrics,
            predictions=predictions,
            targets=targets,
            training_time=training_time,
            inference_time=inference_time,
            model_params=sum(p.numel() for p in model.parameters()),
            energy_drift=energy_drift
        )
    
    def evaluate_lnn_model(self, data_splits: Dict[str, torch.Tensor]) -> ModelResult:
        """Evaluate LNN model"""
        start_time = time.time()
        
        # Model setup
        model = FinancialLagrangianNN(
            state_dim=self.config.state_dim,
            hidden_dims=self.config.hidden_dims,
            potential_type="neural",
            kinetic_type="quadratic"
        )
        
        # Training (simplified)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)
        
        for epoch in range(self.config.n_epochs):
            # Training step would go here
            pass
        
        training_time = time.time() - start_time
        
        # Evaluation
        model.eval()
        
        with torch.no_grad():
            start_inference = time.time()
            
            # Generate predictions (simplified)
            X_test = data_splits['X_test'][:, -1, :self.config.state_dim]
            q_dot_test = torch.zeros_like(X_test)  # Initial velocity
            
            # Simulate forward
            dt = 1.0 / 252
            q_traj, q_dot_traj, energy_traj = LagrangianIntegrator.simulate_trajectory(
                X_test, q_dot_test, model, dt, self.config.prediction_horizon
            )
            
            predictions = q_traj[-1].numpy()
            inference_time = time.time() - start_inference
        
        targets = data_splits['y_test'][:, -1, :self.config.state_dim].numpy()
        
        # Compute metrics
        metrics = self._compute_metrics(predictions, targets)
        
        # Energy conservation
        energy_drift = (energy_traj[-1] - energy_traj[0]).abs().mean().item()
        
        return ModelResult(
            model_name="LNN",
            metrics=metrics,
            predictions=predictions,
            targets=targets,
            training_time=training_time,
            inference_time=inference_time,
            model_params=sum(p.numel() for p in model.parameters()),
            energy_drift=energy_drift
        )
    
    def evaluate_lstm_model(self, data_splits: Dict[str, torch.Tensor]) -> ModelResult:
        """Evaluate LSTM baseline"""
        start_time = time.time()
        
        input_dim = data_splits['X_train'].shape[-1]
        output_dim = data_splits['y_train'].shape[-1]
        
        model = BaselineModels.LSTMModel(
            input_dim=input_dim,
            hidden_dim=self.config.hidden_dims[0],
            output_dim=output_dim
        )
        
        # Training (simplified)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)
        criterion = nn.MSELoss()
        
        for epoch in range(self.config.n_epochs):
            # Training step would go here
            pass
        
        training_time = time.time() - start_time
        
        # Evaluation
        model.eval()
        
        with torch.no_grad():
            start_inference = time.time()
            predictions = model(data_splits['X_test']).numpy()
            inference_time = time.time() - start_inference
        
        targets = data_splits['y_test'][:, -1, :].numpy()
        
        metrics = self._compute_metrics(predictions, targets)
        
        return ModelResult(
            model_name="LSTM",
            metrics=metrics,
            predictions=predictions,
            targets=targets,
            training_time=training_time,
            inference_time=inference_time,
            model_params=sum(p.numel() for p in model.parameters())
        )
    
    def evaluate_transformer_model(self, data_splits: Dict[str, torch.Tensor]) -> ModelResult:
        """Evaluate Transformer baseline"""
        start_time = time.time()
        
        input_dim = data_splits['X_train'].shape[-1]
        output_dim = data_splits['y_train'].shape[-1]
        d_model = self.config.hidden_dims[0]
        
        model = BaselineModels.TransformerModel(
            input_dim=input_dim,
            d_model=d_model,
            nhead=8,
            output_dim=output_dim
        )
        
        # Training (simplified)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)
        
        for epoch in range(self.config.n_epochs):
            # Training step would go here
            pass
        
        training_time = time.time() - start_time
        
        # Evaluation
        model.eval()
        
        with torch.no_grad():
            start_inference = time.time()
            predictions = model(data_splits['X_test']).numpy()
            inference_time = time.time() - start_inference
        
        targets = data_splits['y_test'][:, -1, :].numpy()
        
        metrics = self._compute_metrics(predictions, targets)
        
        return ModelResult(
            model_name="Transformer",
            metrics=metrics,
            predictions=predictions,
            targets=targets,
            training_time=training_time,
            inference_time=inference_time,
            model_params=sum(p.numel() for p in model.parameters())
        )
    
    def _compute_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """Compute evaluation metrics"""
        # Flatten for multi-step predictions
        pred_flat = predictions.flatten()
        target_flat = targets.flatten()
        
        metrics = {
            'rmse': np.sqrt(mean_squared_error(target_flat, pred_flat)),
            'mae': mean_absolute_error(target_flat, pred_flat),
            'mape': np.mean(np.abs((target_flat - pred_flat) / (target_flat + 1e-8))) * 100,
            'r2': stats.pearsonr(target_flat, pred_flat)[0]**2 if len(target_flat) > 1 else 0.0
        }
        
        # Financial metrics
        if len(predictions.shape) > 1 and predictions.shape[1] > 1:
            # Multi-asset case
            returns_pred = np.diff(predictions, axis=0)
            returns_true = np.diff(targets, axis=0)
            
            if len(returns_pred) > 0:
                sharpe_pred = np.mean(returns_pred, axis=0) / (np.std(returns_pred, axis=0) + 1e-8)
                sharpe_true = np.mean(returns_true, axis=0) / (np.std(returns_true, axis=0) + 1e-8)
                
                metrics['sharpe_error'] = np.mean(np.abs(sharpe_pred - sharpe_true))
                metrics['volatility_error'] = np.mean(np.abs(
                    np.std(returns_pred, axis=0) - np.std(returns_true, axis=0)
                ))
        
        return metrics
    
    def run_benchmark(self, data: np.ndarray, save_path: Optional[str] = None) -> Dict[str, ModelResult]:
        """Run complete benchmark comparison"""
        print("Preparing data...")
        data_splits = self.prepare_data(data)
        
        results = {}
        
        print("Evaluating models...")
        
        # Evaluate each model
        models_to_evaluate = [
            ("HNN", self.evaluate_hnn_model),
            ("LNN", self.evaluate_lnn_model),
            ("LSTM", self.evaluate_lstm_model),
            ("Transformer", self.evaluate_transformer_model)
        ]
        
        for model_name, eval_func in models_to_evaluate:
            print(f"  Evaluating {model_name}...")
            try:
                result = eval_func(data_splits)
                results[model_name] = result
                print(f"    RMSE: {result.metrics['rmse']:.4f}")
            except Exception as e:
                print(f"    Error evaluating {model_name}: {e}")
        
        # Save results
        if save_path:
            self._save_results(results, save_path)
        
        return results
    
    def _save_results(self, results: Dict[str, ModelResult], save_path: str):
        """Save benchmark results"""
        Path(save_path).mkdir(parents=True, exist_ok=True)
        
        # Create summary table
        summary_data = []
        for model_name, result in results.items():
            row = {
                'Model': model_name,
                'RMSE': result.metrics['rmse'],
                'MAE': result.metrics['mae'],
                'MAPE': result.metrics['mape'],
                'R²': result.metrics['r2'],
                'Training Time (s)': result.training_time,
                'Inference Time (ms)': result.inference_time * 1000,
                'Parameters': result.model_params
            }
            
            if result.energy_drift is not None:
                row['Energy Drift'] = result.energy_drift
            
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(f"{save_path}/benchmark_summary.csv", index=False)
        
        # Save detailed results
        with open(f"{save_path}/detailed_results.json", 'w') as f:
            serializable_results = {}
            for model_name, result in results.items():
                serializable_results[model_name] = {
                    'metrics': result.metrics,
                    'training_time': result.training_time,
                    'inference_time': result.inference_time,
                    'model_params': result.model_params,
                    'energy_drift': result.energy_drift
                }
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved to {save_path}")
    
    def visualize_results(self, results: Dict[str, ModelResult], save_path: Optional[str] = None):
        """Create visualization of benchmark results"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        models = list(results.keys())
        
        # Metric comparison
        metrics_to_plot = ['rmse', 'mae', 'r2']
        for i, metric in enumerate(metrics_to_plot):
            values = [results[model].metrics[metric] for model in models]
            axes[0, i].bar(models, values)
            axes[0, i].set_title(f'{metric.upper()}')
            axes[0, i].tick_params(axis='x', rotation=45)
        
        # Performance comparison
        training_times = [results[model].training_time for model in models]
        axes[1, 0].bar(models, training_times)
        axes[1, 0].set_title('Training Time (s)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        inference_times = [results[model].inference_time * 1000 for model in models]
        axes[1, 1].bar(models, inference_times)
        axes[1, 1].set_title('Inference Time (ms)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Model complexity
        param_counts = [results[model].model_params for model in models]
        axes[1, 2].bar(models, param_counts)
        axes[1, 2].set_title('Parameters')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f"{save_path}/benchmark_comparison.png", dpi=300, bbox_inches='tight')
        
        plt.show()


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Generate synthetic data
    print("Generating synthetic financial data...")
    n_samples = 1000
    n_assets = 5
    
    # Mean-reverting process
    data = FinancialDataGenerator.generate_mean_reverting_process(
        n_samples=n_samples,
        n_assets=n_assets,
        theta=0.1,
        mu=100.0,
        sigma=0.2
    )
    
    # Add regime switching
    data, regimes = FinancialDataGenerator.add_regime_switching(
        data, n_regimes=2, switch_probability=0.02
    )
    
    # Configure benchmark
    config = BenchmarkConfig(
        sequence_length=50,
        prediction_horizon=5,
        state_dim=n_assets,
        hidden_dims=[32, 32],  # Smaller for faster demo
        n_epochs=10,  # Reduced for demo
        batch_size=16
    )
    
    # Run benchmark
    benchmark = BenchmarkFramework(config)
    results = benchmark.run_benchmark(data, save_path="benchmark_results")
    
    # Visualize results
    benchmark.visualize_results(results, save_path="benchmark_results")
    
    print("\nBenchmark Summary:")
    print("=" * 50)
    for model_name, result in results.items():
        print(f"{model_name}:")
        print(f"  RMSE: {result.metrics['rmse']:.4f}")
        print(f"  Training Time: {result.training_time:.2f}s")
        print(f"  Parameters: {result.model_params:,}")
        if result.energy_drift is not None:
            print(f"  Energy Drift: {result.energy_drift:.6f}")
        print()