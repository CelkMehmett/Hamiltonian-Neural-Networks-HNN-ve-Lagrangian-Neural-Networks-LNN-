"""
Advanced Financial Data Generator
===============================

More realistic financial data generation with market regimes, 
volatility clustering, and microstructure effects.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
from scipy.stats import t, norm
import warnings
warnings.filterwarnings('ignore')


@dataclass
class MarketRegime:
    """Market regime parameters"""
    name: str
    drift: float        # Annual drift
    volatility: float   # Annual volatility  
    mean_reversion: float  # Mean reversion strength
    jump_intensity: float  # Jump frequency
    jump_size_std: float   # Jump magnitude


class AdvancedFinancialDataGenerator:
    """Generate realistic financial time series with multiple features"""
    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        
        # Define market regimes
        self.regimes = {
            'bull': MarketRegime('Bull Market', 0.12, 0.15, 0.05, 0.01, 0.02),
            'bear': MarketRegime('Bear Market', -0.08, 0.25, 0.08, 0.03, 0.05),
            'crisis': MarketRegime('Crisis', -0.25, 0.45, 0.15, 0.08, 0.12),
            'normal': MarketRegime('Normal', 0.06, 0.18, 0.06, 0.02, 0.03)
        }
    
    def generate_regime_switching_returns(
        self, 
        n_days: int = 1000,
        n_assets: int = 5,
        regime_persistence: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Generate returns with regime switching dynamics
        
        Returns:
            prices: [n_days, n_assets] price levels
            returns: [n_days-1, n_assets] daily returns
            regime_history: [n_days] regime names
        """
        dt = 1/252  # Daily time step
        
        # Initialize
        prices = np.zeros((n_days, n_assets))
        returns = np.zeros((n_days-1, n_assets))
        regime_history = []
        
        # Initial conditions
        prices[0] = 100.0
        current_regime = 'normal'
        regime_history.append(current_regime)
        
        # Asset correlation matrix
        correlation_matrix = self._generate_correlation_matrix(n_assets)
        
        for t in range(1, n_days):
            # Regime switching logic
            if np.random.random() > regime_persistence:
                regime_probs = {
                    'bull': 0.3, 'normal': 0.4, 'bear': 0.2, 'crisis': 0.1
                }
                current_regime = np.random.choice(
                    list(regime_probs.keys()), 
                    p=list(regime_probs.values())
                )
            
            regime_history.append(current_regime)
            regime_params = self.regimes[current_regime]
            
            # Generate correlated random shocks
            independent_shocks = np.random.multivariate_normal(
                mean=np.zeros(n_assets),
                cov=correlation_matrix
            )
            
            # Add regime-specific dynamics
            daily_returns = np.zeros(n_assets)
            
            for i in range(n_assets):
                # Base drift and diffusion
                drift = regime_params.drift * dt
                diffusion = regime_params.volatility * np.sqrt(dt) * independent_shocks[i]
                
                # Mean reversion to sector average
                sector_mean = np.mean(prices[t-1])
                mean_reversion = -regime_params.mean_reversion * (prices[t-1, i] - sector_mean) * dt
                
                # Jump component
                if np.random.random() < regime_params.jump_intensity * dt:
                    jump = np.random.normal(0, regime_params.jump_size_std)
                else:
                    jump = 0
                
                daily_returns[i] = drift + diffusion + mean_reversion + jump
            
            # Update prices and store returns
            returns[t-1] = daily_returns
            prices[t] = prices[t-1] * np.exp(daily_returns)
        
        return prices, returns, regime_history
    
    def _generate_correlation_matrix(self, n_assets: int) -> np.ndarray:
        """Generate realistic asset correlation matrix"""
        # Create sector-based correlations
        base_correlation = 0.3
        sector_correlation = 0.6
        
        corr_matrix = np.eye(n_assets)
        
        for i in range(n_assets):
            for j in range(i+1, n_assets):
                # Same sector (simplified: assets close in index)
                if abs(i - j) <= 1:
                    corr = sector_correlation + np.random.normal(0, 0.1)
                else:
                    corr = base_correlation + np.random.normal(0, 0.05)
                
                corr = np.clip(corr, 0.1, 0.9)
                corr_matrix[i, j] = corr
                corr_matrix[j, i] = corr
        
        # Ensure positive semi-definite
        eigenvals, eigenvecs = np.linalg.eigh(corr_matrix)
        eigenvals = np.maximum(eigenvals, 0.01)  # Floor eigenvalues
        corr_matrix = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
        
        return corr_matrix
    
    def add_microstructure_noise(
        self, 
        prices: np.ndarray, 
        bid_ask_spread: float = 0.001,
        tick_size: float = 0.01
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Add market microstructure effects"""
        n_days, n_assets = prices.shape
        
        # Bid-ask bounce
        spread_half = bid_ask_spread / 2
        bounce = np.random.choice([-spread_half, spread_half], size=(n_days, n_assets))
        noisy_prices = prices * (1 + bounce)
        
        # Tick size rounding
        tick_rounded_prices = np.round(noisy_prices / tick_size) * tick_size
        
        # Generate bid/ask quotes
        bid_prices = tick_rounded_prices - spread_half * prices
        ask_prices = tick_rounded_prices + spread_half * prices
        
        return bid_prices, ask_prices
    
    def generate_options_data(
        self, 
        spot_prices: np.ndarray,
        risk_free_rate: float = 0.02
    ) -> Dict[str, np.ndarray]:
        """Generate synthetic options data"""
        n_days, n_assets = spot_prices.shape
        
        # Option parameters
        strikes = [0.9, 0.95, 1.0, 1.05, 1.1]  # Relative to spot
        maturities = [30, 60, 90]  # Days to expiration
        
        options_data = {}
        
        for maturity in maturities:
            for strike_ratio in strikes:
                # Calculate theoretical option prices (simplified Black-Scholes)
                option_prices = np.zeros((n_days, n_assets))
                
                for t in range(n_days):
                    for i in range(n_assets):
                        S = spot_prices[t, i]
                        K = S * strike_ratio
                        T = maturity / 365
                        
                        # Estimate implied volatility from recent price moves
                        if t > 20:
                            recent_returns = np.diff(np.log(spot_prices[max(0, t-20):t+1, i]))
                            sigma = np.std(recent_returns) * np.sqrt(252)
                        else:
                            sigma = 0.2  # Default vol
                        
                        # Simplified Black-Scholes call price
                        d1 = (np.log(S/K) + (risk_free_rate + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
                        d2 = d1 - sigma*np.sqrt(T)
                        
                        call_price = S*norm.cdf(d1) - K*np.exp(-risk_free_rate*T)*norm.cdf(d2)
                        option_prices[t, i] = call_price
                
                options_data[f'call_{maturity}d_{int(strike_ratio*100)}'] = option_prices
        
        return options_data
    
    def generate_high_frequency_data(
        self, 
        daily_prices: np.ndarray,
        minutes_per_day: int = 390  # 6.5 hours * 60 minutes
    ) -> Dict[str, np.ndarray]:
        """Generate high-frequency intraday data"""
        n_days, n_assets = daily_prices.shape
        n_minutes = n_days * minutes_per_day
        
        # Initialize HF arrays
        hf_prices = np.zeros((n_minutes, n_assets))
        hf_volumes = np.zeros((n_minutes, n_assets))
        hf_spreads = np.zeros((n_minutes, n_assets))
        
        minute_idx = 0
        
        for day in range(n_days):
            if day > 0:
                daily_return = np.log(daily_prices[day] / daily_prices[day-1])
            else:
                daily_return = np.zeros(n_assets)
            
            # Intraday pattern (U-shape volume, volatility)
            time_grid = np.linspace(0, 1, minutes_per_day)
            intraday_vol_pattern = 1 + 0.5 * (time_grid**2 + (1-time_grid)**2)  # U-shape
            intraday_volume_pattern = 1 + 0.8 * (time_grid**2 + (1-time_grid)**2)
            
            for minute in range(minutes_per_day):
                vol_multiplier = intraday_vol_pattern[minute]
                volume_multiplier = intraday_volume_pattern[minute]
                
                for asset in range(n_assets):
                    # Price evolution (geometric Brownian bridge)
                    if minute == 0:
                        if day == 0:
                            hf_prices[minute_idx, asset] = daily_prices[day, asset]
                        else:
                            hf_prices[minute_idx, asset] = daily_prices[day-1, asset]
                    else:
                        # Brownian bridge to daily close
                        remaining_time = (minutes_per_day - minute) / minutes_per_day
                        if day > 0:
                            target_return = daily_return[asset]
                            current_return = np.log(hf_prices[minute_idx-1, asset] / daily_prices[day-1, asset])
                            drift_to_close = (target_return - current_return) * (1/remaining_time) / minutes_per_day
                        else:
                            drift_to_close = 0
                        
                        noise = np.random.normal(0, 0.001 * vol_multiplier / np.sqrt(minutes_per_day))
                        
                        hf_prices[minute_idx, asset] = hf_prices[minute_idx-1, asset] * np.exp(drift_to_close + noise)
                    
                    # Volume (mean reverting around daily average)
                    base_volume = 1000 * volume_multiplier
                    volume_noise = np.random.exponential(1) * base_volume
                    hf_volumes[minute_idx, asset] = volume_noise
                    
                    # Bid-ask spread (function of volatility and volume)
                    base_spread = 0.001
                    vol_impact = vol_multiplier * 0.0005
                    volume_impact = max(0, (1000 - hf_volumes[minute_idx, asset]) / 1000) * 0.0005
                    hf_spreads[minute_idx, asset] = base_spread + vol_impact + volume_impact
                
                minute_idx += 1
        
        return {
            'prices': hf_prices,
            'volumes': hf_volumes,
            'spreads': hf_spreads,
            'timestamps': pd.date_range('2020-01-01 09:30', periods=n_minutes, freq='1min')
        }


def create_comprehensive_dataset():
    """Create a comprehensive financial dataset for testing"""
    print("🏗️  Creating comprehensive financial dataset...")
    
    generator = AdvancedFinancialDataGenerator(seed=42)
    
    # 1. Generate regime-switching daily data
    print("   📈 Generating regime-switching returns...")
    prices, returns, regimes = generator.generate_regime_switching_returns(
        n_days=1000, n_assets=5, regime_persistence=0.95
    )
    
    # 2. Add microstructure noise
    print("   🔊 Adding microstructure effects...")
    bid_prices, ask_prices = generator.add_microstructure_noise(prices)
    
    # 3. Generate options data
    print("   📊 Generating options data...")
    options_data = generator.generate_options_data(prices)
    
    # 4. Generate high-frequency data (first 10 days only for demo)
    print("   ⚡ Generating high-frequency data...")
    hf_data = generator.generate_high_frequency_data(prices[:10])
    
    # 5. Create comprehensive dataset
    dataset = {
        'daily_prices': prices,
        'daily_returns': returns,
        'regimes': regimes,
        'bid_prices': bid_prices,
        'ask_prices': ask_prices,
        'options': options_data,
        'hf_data': hf_data
    }
    
    print(f"   ✅ Dataset created:")
    print(f"      📅 Daily data: {prices.shape[0]} days, {prices.shape[1]} assets")
    print(f"      🕐 HF data: {len(hf_data['timestamps'])} minutes")
    print(f"      📑 Options: {len(options_data)} contracts")
    print(f"      🎭 Regimes: {len(set(regimes))} unique regimes")
    
    return dataset


def visualize_dataset(dataset: Dict):
    """Create comprehensive visualizations of the dataset"""
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Daily prices with regimes
    ax1 = plt.subplot(3, 4, 1)
    prices = dataset['daily_prices']
    regimes = dataset['regimes']
    
    for i in range(prices.shape[1]):
        plt.plot(prices[:, i], alpha=0.7, label=f'Asset {i+1}')
    
    # Color background by regime
    regime_colors = {'bull': 'green', 'bear': 'red', 'crisis': 'darkred', 'normal': 'blue'}
    for i, regime in enumerate(regimes):
        if i > 0 and regime != regimes[i-1]:
            plt.axvline(i, color=regime_colors.get(regime, 'gray'), alpha=0.3)
    
    plt.title('Daily Prices with Regime Changes')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Returns distribution by regime
    ax2 = plt.subplot(3, 4, 2)
    returns = dataset['daily_returns']
    
    for regime in set(regimes[1:]):  # Skip first day
        regime_mask = np.array([r == regime for r in regimes[1:]])
        regime_returns = returns[regime_mask].flatten()
        if len(regime_returns) > 0:
            plt.hist(regime_returns, bins=50, alpha=0.6, label=regime, density=True)
    
    plt.title('Returns Distribution by Regime')
    plt.xlabel('Daily Return')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3. Correlation heatmap
    ax3 = plt.subplot(3, 4, 3)
    corr_matrix = np.corrcoef(returns.T)
    im = plt.imshow(corr_matrix, cmap='RdBu', vmin=-1, vmax=1)
    plt.colorbar(im)
    plt.title('Asset Correlation Matrix')
    plt.xlabel('Asset')
    plt.ylabel('Asset')
    
    # 4. Volatility clustering
    ax4 = plt.subplot(3, 4, 4)
    rolling_vol = pd.Series(returns[:, 0]).rolling(20).std() * np.sqrt(252)
    plt.plot(rolling_vol)
    plt.title('Rolling Volatility (Asset 1)')
    plt.xlabel('Days')
    plt.ylabel('Annualized Volatility')
    plt.grid(True, alpha=0.3)
    
    # 5. Bid-ask spreads
    ax5 = plt.subplot(3, 4, 5)
    spreads = (dataset['ask_prices'] - dataset['bid_prices']) / dataset['daily_prices']
    plt.plot(spreads.mean(axis=1))
    plt.title('Average Bid-Ask Spread')
    plt.xlabel('Days')
    plt.ylabel('Relative Spread')
    plt.grid(True, alpha=0.3)
    
    # 6. Options implied volatility surface
    ax6 = plt.subplot(3, 4, 6)
    sample_option = list(dataset['options'].values())[0]
    sample_prices = sample_option[-100:, 0]  # Last 100 days, first asset
    plt.plot(sample_prices)
    plt.title('Sample Option Prices')
    plt.xlabel('Days')
    plt.ylabel('Option Price')
    plt.grid(True, alpha=0.3)
    
    # 7. High-frequency price evolution
    ax7 = plt.subplot(3, 4, 7)
    hf_prices = dataset['hf_data']['prices'][:1000, 0]  # First 1000 minutes, asset 1
    plt.plot(hf_prices)
    plt.title('High-Frequency Prices (Asset 1)')
    plt.xlabel('Minutes')
    plt.ylabel('Price')
    plt.grid(True, alpha=0.3)
    
    # 8. High-frequency volume patterns
    ax8 = plt.subplot(3, 4, 8)
    hf_volumes = dataset['hf_data']['volumes'][:390, 0]  # First day, asset 1
    time_labels = np.arange(0, 390, 60)  # Hour marks
    plt.plot(hf_volumes)
    plt.title('Intraday Volume Pattern')
    plt.xlabel('Minutes from Open')
    plt.ylabel('Volume')
    plt.xticks(time_labels, [f'{9+i}:30' for i in range(len(time_labels))])
    plt.grid(True, alpha=0.3)
    
    # 9. Regime transition matrix
    ax9 = plt.subplot(3, 4, 9)
    regime_names = list(set(regimes))
    transition_matrix = np.zeros((len(regime_names), len(regime_names)))
    
    for i in range(1, len(regimes)):
        prev_regime = regimes[i-1]
        curr_regime = regimes[i]
        prev_idx = regime_names.index(prev_regime)
        curr_idx = regime_names.index(curr_regime)
        transition_matrix[prev_idx, curr_idx] += 1
    
    # Normalize rows
    transition_matrix = transition_matrix / transition_matrix.sum(axis=1, keepdims=True)
    
    im = plt.imshow(transition_matrix, cmap='Blues')
    plt.colorbar(im)
    plt.title('Regime Transition Matrix')
    plt.xticks(range(len(regime_names)), regime_names, rotation=45)
    plt.yticks(range(len(regime_names)), regime_names)
    
    # 10. Risk metrics evolution
    ax10 = plt.subplot(3, 4, 10)
    # Calculate rolling VaR
    window = 50
    var_95 = np.zeros(len(returns) - window)
    for i in range(window, len(returns)):
        window_returns = returns[i-window:i].flatten()
        var_95[i-window] = np.percentile(window_returns, 5)
    
    plt.plot(var_95)
    plt.title('Rolling VaR (95%)')
    plt.xlabel('Days')
    plt.ylabel('VaR')
    plt.grid(True, alpha=0.3)
    
    # 11. Autocorrelation of returns
    ax11 = plt.subplot(3, 4, 11)
    from statsmodels.tsa.stattools import acf
    returns_flat = returns[:, 0]  # Asset 1
    autocorr = acf(returns_flat, nlags=50)
    plt.plot(autocorr)
    plt.title('Returns Autocorrelation')
    plt.xlabel('Lag')
    plt.ylabel('Autocorrelation')
    plt.grid(True, alpha=0.3)
    
    # 12. Fat tails analysis
    ax12 = plt.subplot(3, 4, 12)
    returns_flat = returns.flatten()
    returns_standardized = (returns_flat - np.mean(returns_flat)) / np.std(returns_flat)
    
    # Q-Q plot against normal distribution
    from scipy.stats import probplot
    probplot(returns_standardized, dist="norm", plot=plt)
    plt.title('Q-Q Plot vs Normal Distribution')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('comprehensive_dataset_analysis.png', dpi=300, bbox_inches='tight')
    print("📊 Saved comprehensive dataset analysis: comprehensive_dataset_analysis.png")
    plt.show()


if __name__ == "__main__":
    # Create comprehensive dataset
    dataset = create_comprehensive_dataset()
    
    # Visualize the dataset
    visualize_dataset(dataset)
    
    # Save dataset for further use
    np.savez_compressed('comprehensive_financial_dataset.npz', **dataset)
    print("💾 Saved dataset: comprehensive_financial_dataset.npz")