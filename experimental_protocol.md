# Deney Protokolleri ve Benchmark Planı

## 1. Kapsamlı Deney Protokolü

### 1.1 Deney Tasarımı (Experimental Design)

#### A. Kontrollü Senaryolar
1. **Senario 1: Mean-Reverting Single Asset**
   - Ornstein-Uhlenbeck process
   - Parametreler: θ = [0.05, 0.1, 0.2], σ = [0.1, 0.2, 0.3]
   - Veri uzunluğu: 1000, 2500, 5000 gözlem
   - Amaç: Basit dinamiklerde model karşılaştırması

2. **Senario 2: Multi-Asset Stochastic Volatility**
   - Heston-style model, 5-10 varlık
   - Korelasyon matrisi: düşük (0.2), orta (0.5), yüksek (0.8)
   - Volatility clustering var
   - Amaç: Kompleks stokastik dinamikleri test etme

3. **Senario 3: Regime-Switching Markets**
   - 2-3 rejim (bull/bear/crisis)
   - Rejim geçiş olasılığı: 0.01-0.05
   - Rejim-dependent volatility ve drift
   - Amaç: Structural break dayanıklılığı

4. **Senario 4: High-Frequency Microstructure**
   - Limit order book simulation
   - Bid-ask spread dynamics
   - Transaction cost effects
   - Amaç: HFT uygulamaları için performans

#### B. Gerçek Veri Deneyleri
1. **Equity Markets:**
   - S&P 500 endeks bileşenleri (20 hisse)
   - 2015-2025 dönemi (COVID shock dahil)
   - Günlük ve intraday frekanslar

2. **FX Markets:**
   - Majör döviz çiftleri (EUR/USD, GBP/USD, etc.)
   - Central bank müdahale dönemleri
   - Carry trade dynamics

3. **Commodity Markets:**
   - Crude oil, gold, agricultural commodities
   - Supply shock periods dahil
   - Seasonal patterns

### 1.2 Evaluation Protocol

#### Train/Validation/Test Splits
- **Training:** İlk %60 (out-of-sample generalization için)
- **Validation:** Sonraki %20 (hyperparameter tuning)
- **Test:** Son %20 (final evaluation)
- **Rolling Window:** 252-day training, 21-day test (walk-forward)

#### Cross-Validation Strategy
- **Time Series CV:** PurgedGroupTimeSeriesSplit
- **Monte Carlo CV:** 10 random seed runs
- **Regime-Aware CV:** Her rejimden eşit sample

#### Statistical Significance Testing
- **Diebold-Mariano Test:** Prediction accuracy comparison
- **Bootstrap Confidence Intervals:** 95% CI for all metrics
- **Multiple Comparison Correction:** Bonferroni/Holm methods

### 1.3 Hyperparameter Tuning Protocol

#### Grid Search Parameters
```python
hnn_params = {
    'state_dim': [3, 5, 10],
    'hidden_dims': [[32,32], [64,64], [64,64,32]],
    'damping_coeff': [0.001, 0.01, 0.1],
    'learning_rate': [1e-4, 1e-3, 1e-2],
    'n_regimes': [1, 2, 3]
}

lstm_params = {
    'hidden_size': [32, 64, 128],
    'n_layers': [1, 2, 3],
    'dropout': [0.0, 0.1, 0.2],
    'learning_rate': [1e-4, 1e-3, 1e-2]
}

transformer_params = {
    'd_model': [32, 64, 128],
    'nhead': [4, 8, 16],
    'n_layers': [2, 4, 6],
    'dropout': [0.0, 0.1, 0.2]
}
```

#### Bayesian Optimization
- **Objective:** Validation RMSE
- **Budget:** 50 trials per model
- **Acquisition:** Expected Improvement

---

## 2. Benchmark Metrik Planı

### 2.1 Predictive Performance Metrics

#### Primary Metrics
1. **Root Mean Square Error (RMSE)**
   ```python
   rmse = sqrt(mean((y_pred - y_true)^2))
   ```

2. **Mean Absolute Error (MAE)**
   ```python
   mae = mean(abs(y_pred - y_true))
   ```

3. **Mean Absolute Percentage Error (MAPE)**
   ```python
   mape = mean(abs((y_pred - y_true) / y_true)) * 100
   ```

4. **R-squared (Coefficient of Determination)**
   ```python
   r2 = 1 - SS_res / SS_tot
   ```

#### Multi-Step Prediction Metrics
1. **Horizon-Specific RMSE**
   - RMSE_h için h = 1, 5, 10, 20 steps
   
2. **Cumulative Error Growth**
   ```python
   error_growth = [rmse_h / rmse_1 for h in horizons]
   ```

### 2.2 Financial Performance Metrics

#### Portfolio/Trading Metrics
1. **Sharpe Ratio**
   ```python
   sharpe = mean(returns) / std(returns) * sqrt(252)
   ```

2. **Maximum Drawdown**
   ```python
   max_dd = max((peak - trough) / peak)
   ```

3. **Calmar Ratio**
   ```python
   calmar = annual_return / max_drawdown
   ```

4. **Information Ratio**
   ```python
   info_ratio = mean(excess_returns) / std(excess_returns)
   ```

#### Risk Metrics
1. **Value at Risk (VaR)**
   ```python
   var_95 = percentile(returns, 5)
   ```

2. **Expected Shortfall (ES)**
   ```python
   es_95 = mean(returns[returns <= var_95])
   ```

3. **Volatility Prediction Error**
   ```python
   vol_error = abs(predicted_vol - realized_vol)
   ```

### 2.3 Model-Specific Metrics

#### HNN/LNN Energy Metrics
1. **Energy Conservation Error**
   ```python
   energy_drift = abs(H_final - H_initial) / abs(H_initial)
   ```

2. **Symplectic Error**
   ```python
   symplectic_error = abs(det(J) - 1)  # J = Jacobian
   ```

3. **Long-term Stability**
   ```python
   stability = correlation(true_trajectory, predicted_trajectory)
   ```

#### Computational Efficiency
1. **Training Time per Epoch**
2. **Inference Latency (ms)**
3. **Memory Usage (MB)**
4. **FLOPs per Forward Pass**

### 2.4 Robustness Metrics

#### Distribution Shift Robustness
1. **Cross-Regime Performance**
   ```python
   regime_robustness = min(performance_per_regime) / max(performance_per_regime)
   ```

2. **Outlier Sensitivity**
   ```python
   outlier_impact = (rmse_with_outliers - rmse_clean) / rmse_clean
   ```

#### Market Stress Testing
1. **Crisis Period Performance**
   - 2008 Financial Crisis
   - COVID-19 Market Crash
   - Flash Crash events

2. **Volatility Regime Performance**
   - Low vol periods (VIX < 15)
   - High vol periods (VIX > 30)

---

## 3. Ablation Study Önerisi

### 3.1 HNN Ablation Components

#### A. Architecture Components
1. **Hamiltonian vs Pure Neural**
   - Control: Standard feedforward NN
   - Treatment: HNN with energy constraints
   - Metric: Long-term stability, energy drift

2. **Stochastic vs Deterministic**
   - Control: Deterministic HNN
   - Treatment: Stochastic HNN with diffusion
   - Metric: Uncertainty quantification, robustness

3. **Damping/Friction Effects**
   - Control: Conservative Hamiltonian
   - Treatment: Dissipative system with damping
   - Metric: Market realism, transaction cost modeling

4. **Regime Switching**
   - Control: Single Hamiltonian
   - Treatment: Multiple regime-dependent Hamiltonians
   - Metric: Structural break adaptation

#### B. Integration Schemes
1. **Symplectic vs Standard Integrators**
   - Control: Euler, RK4
   - Treatment: Störmer-Verlet, symplectic RK
   - Metric: Energy conservation, long-term accuracy

2. **Step Size Effects**
   - Variables: dt ∈ [1e-4, 1e-3, 1e-2, 1e-1]
   - Metric: Stability vs computational cost trade-off

#### C. State Representation
1. **Fixed vs Learnable (q,p)**
   - Control: Domain-expert q,p assignment
   - Treatment: Neural encoder for state mapping
   - Metric: Representation quality, interpretability

2. **State Dimension Effects**
   - Variables: state_dim ∈ [2, 5, 10, 20]
   - Metric: Expressiveness vs overfitting

### 3.2 LNN Ablation Components

#### A. Energy Function Types
1. **Potential Energy Variants**
   - Quadratic vs Neural vs Hybrid
   - Metric: Mean-reversion modeling quality

2. **Kinetic Energy Types**
   - Quadratic vs Neural mass matrix
   - Metric: Velocity/momentum interpretation

#### B. Lagrangian Formulations
1. **Analytical vs Fully Neural**
   - Control: L = T - V with known forms
   - Treatment: End-to-end neural Lagrangian
   - Metric: Physical interpretability vs flexibility

### 3.3 Cross-Model Ablations

#### A. Training Objective Effects
1. **Pure Prediction vs Physics-Informed**
   - Control: MSE loss only
   - Treatment: MSE + energy regularization
   - Metric: Accuracy vs physical consistency

2. **Multi-Task Learning**
   - Single task: Price prediction only
   - Multi-task: Price + volatility + regime
   - Metric: Representation learning quality

#### B. Data Efficiency Studies
1. **Sample Size Effects**
   - Training sizes: [100, 500, 1000, 5000] observations
   - Metric: Learning curves, data efficiency

2. **Feature Engineering Impact**
   - Raw prices vs Log-returns vs Technical indicators
   - Metric: Input representation effects

### 3.4 Experimental Design for Ablations

#### Sample Size Calculation
```python
# Power analysis for detecting 5% RMSE difference
alpha = 0.05  # Type I error
beta = 0.20   # Type II error (80% power)
effect_size = 0.05  # 5% improvement threshold
n_required = 2 * (z_alpha + z_beta)^2 * sigma^2 / effect_size^2
```

#### A/B Testing Framework
1. **Paired Comparisons:**
   - Same data splits for fair comparison
   - Same computational budget
   - Same evaluation metrics

2. **Statistical Testing:**
   ```python
   from scipy.stats import wilcoxon
   
   # Paired test for matched samples
   statistic, p_value = wilcoxon(rmse_control, rmse_treatment)
   effect_size = (median(rmse_treatment) - median(rmse_control)) / mad(rmse_control)
   ```

#### Results Documentation
1. **Effect Size Reporting**
   - Cohen's d for continuous metrics
   - Cliff's delta for non-parametric comparisons

2. **Confidence Intervals**
   - Bootstrap CIs for all comparisons
   - Bayesian credible intervals where appropriate

### 3.5 Implementation Strategy

#### Phase 1: Core Architecture (Week 1-2)
- Implement base HNN/LNN/baseline models
- Verify energy conservation properties
- Basic synthetic data validation

#### Phase 2: Ablation Studies (Week 3-4)
- Systematic component removal/modification
- Statistical testing framework implementation
- Results aggregation and visualization

#### Phase 3: Real Data Evaluation (Week 5-6)
- Multi-asset portfolio experiments
- Cross-market validation
- Robustness testing

#### Phase 4: Analysis & Documentation (Week 7-8)
- Statistical significance testing
- Effect size quantification
- Final report with recommendations

---

## 4. Önerilen Deneysel Pipeline

### 4.1 Automated Experiment Runner

```python
class ExperimentPipeline:
    def __init__(self, config):
        self.config = config
        self.results_db = ExperimentDatabase()
    
    def run_ablation_study(self, ablation_config):
        """Run systematic ablation study"""
        for component in ablation_config.components:
            for variant in component.variants:
                # Train model with component variant
                model = self.create_model(component, variant)
                metrics = self.evaluate_model(model)
                
                # Store results
                self.results_db.save_experiment(
                    component=component.name,
                    variant=variant.name,
                    metrics=metrics,
                    config=self.config
                )
    
    def statistical_analysis(self):
        """Perform statistical significance testing"""
        results = self.results_db.load_all_results()
        return StatisticalAnalyzer(results).run_tests()
```

### 4.2 Results Aggregation

```python
class ResultsAggregator:
    def create_comparison_table(self, results):
        """Create LaTeX table for paper"""
        pass
    
    def plot_ablation_effects(self, results):
        """Visualize component importance"""
        pass
    
    def generate_statistical_report(self, results):
        """Statistical significance summary"""
        pass
```

Bu kapsamlı deney protokolü:
1. **Sistematik karşılaştırma** sağlar
2. **İstatistiksel geçerlilik** garantiler  
3. **Tekrarlanabilir sonuçlar** üretir
4. **Praktik uygulamalara** odaklanır

Her ablation study component'i için detaylı hipotez ve test stratejisi belirlenmeli, sonuçlar peer-review için uygun formatta raporlanmalıdır.