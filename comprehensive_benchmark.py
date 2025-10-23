"""
Comprehensive Benchmark Suite
============================

Run extensive benchmarks using the advanced financial dataset
with multiple scenarios and statistical analysis.
"""

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import time
import json
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Import our models
from hnn_finance import FinancialHamiltonianNN, FinancialStateEncoder, SymplecticIntegrator
from lnn_finance import FinancialLagrangianNN, LagrangianIntegrator
from benchmark_framework import BenchmarkFramework, BenchmarkConfig, ModelResult


class ComprehensiveBenchmarkSuite:
    """Extended benchmark suite with advanced scenarios"""
    
    def __init__(self):
        self.results = {}
        self.datasets = {}
        
    def load_comprehensive_dataset(self) -> Dict:
        """Load the comprehensive financial dataset"""
        print("📂 Loading comprehensive dataset...")
        
        try:
            data = np.load('comprehensive_financial_dataset.npz', allow_pickle=True)
            dataset = {key: data[key] for key in data.files}
            print("   ✅ Dataset loaded successfully")
            return dataset
        except FileNotFoundError:
            print("   ❌ Dataset not found. Running data generator first...")
            # Run data generator
            from advanced_data_generator import create_comprehensive_dataset
            return create_comprehensive_dataset()
    
    def create_benchmark_scenarios(self, dataset: Dict) -> Dict[str, np.ndarray]:
        """Create different benchmark scenarios from the comprehensive dataset"""
        scenarios = {}
        
        prices = dataset['daily_prices']
        returns = dataset['daily_returns'] 
        regimes = dataset['regimes']
        
        # Scenario 1: Full dataset (regime switching)
        scenarios['full_regime_switching'] = prices
        
        # Scenario 2: Bull market only
        bull_mask = np.array([r == 'bull' for r in regimes])
        if np.sum(bull_mask) > 100:  # Enough data points
            bull_indices = np.where(bull_mask)[0]
            if len(bull_indices) > 100:
                start_idx = bull_indices[0]
                end_idx = min(bull_indices[-1] + 1, len(prices))
                scenarios['bull_market_only'] = prices[start_idx:end_idx]
        
        # Scenario 3: High volatility periods
        vol_threshold = np.percentile(np.std(returns, axis=1), 75)
        high_vol_mask = np.std(returns, axis=1) > vol_threshold
        high_vol_indices = np.where(high_vol_mask)[0]
        if len(high_vol_indices) > 100:
            scenarios['high_volatility'] = prices[high_vol_indices]
        
        # Scenario 4: Crisis periods
        crisis_mask = np.array([r == 'crisis' for r in regimes])
        if np.sum(crisis_mask) > 50:
            crisis_indices = np.where(crisis_mask)[0]
            # Extend to include recovery
            extended_indices = []
            for idx in crisis_indices:
                extended_indices.extend(range(max(0, idx-10), min(len(prices), idx+20)))
            extended_indices = sorted(list(set(extended_indices)))
            if len(extended_indices) > 100:
                scenarios['crisis_and_recovery'] = prices[extended_indices]
        
        # Scenario 5: Mean-reverting subset (assets with strong mean reversion)
        mean_reversion_strengths = []
        for asset in range(prices.shape[1]):
            asset_prices = prices[:, asset]
            # Simple mean reversion test: correlation between price level and future returns
            if len(asset_prices) > 50:
                levels = asset_prices[:-20]
                future_returns = np.log(asset_prices[20:] / asset_prices[:-20])
                corr = -np.corrcoef(levels, future_returns)[0, 1]  # Negative for mean reversion
                mean_reversion_strengths.append(corr)
            else:
                mean_reversion_strengths.append(0)
        
        # Select most mean-reverting assets
        mr_assets = np.argsort(mean_reversion_strengths)[-3:]  # Top 3
        scenarios['mean_reverting_assets'] = prices[:, mr_assets]
        
        print(f"   📊 Created {len(scenarios)} benchmark scenarios")
        for name, data in scenarios.items():
            print(f"      {name}: {data.shape}")
        
        return scenarios
    
    def run_model_comparison(self, scenario_name: str, data: np.ndarray) -> Dict[str, ModelResult]:
        """Run comprehensive model comparison on a scenario"""
        print(f"\n🔬 Running benchmark: {scenario_name}")
        print("=" * 60)
        
        # Configure benchmark
        config = BenchmarkConfig(
            sequence_length=30,
            prediction_horizon=5,
            state_dim=min(data.shape[1], 5),  # Limit state dimension
            hidden_dims=[64, 32],
            n_epochs=50,  # Reasonable for comprehensive testing
            batch_size=32,
            learning_rate=0.001
        )
        
        # Run benchmark
        framework = BenchmarkFramework(config)
        results = framework.run_benchmark(data)
        
        return results
    
    def statistical_analysis(self, all_results: Dict[str, Dict[str, ModelResult]]) -> Dict:
        """Perform statistical analysis across scenarios"""
        print("\n📈 Performing statistical analysis...")
        
        # Collect results by model
        model_performances = {}
        scenarios = list(all_results.keys())
        
        for scenario, results in all_results.items():
            for model_name, result in results.items():
                if model_name not in model_performances:
                    model_performances[model_name] = {'rmse': [], 'mae': [], 'r2': [], 'scenarios': []}
                
                model_performances[model_name]['rmse'].append(result.metrics['rmse'])
                model_performances[model_name]['mae'].append(result.metrics['mae'])
                model_performances[model_name]['r2'].append(result.metrics['r2'])
                model_performances[model_name]['scenarios'].append(scenario)
        
        # Statistical tests
        statistical_results = {}
        models = list(model_performances.keys())
        
        # Pairwise comparisons
        for i, model1 in enumerate(models):
            for j, model2 in enumerate(models[i+1:], i+1):
                rmse1 = model_performances[model1]['rmse']
                rmse2 = model_performances[model2]['rmse']
                
                if len(rmse1) == len(rmse2) and len(rmse1) > 1:
                    # Paired t-test
                    t_stat, p_value = stats.ttest_rel(rmse1, rmse2)
                    
                    # Effect size (Cohen's d)
                    diff = np.array(rmse1) - np.array(rmse2)
                    cohen_d = np.mean(diff) / np.std(diff)
                    
                    statistical_results[f'{model1}_vs_{model2}'] = {
                        't_statistic': t_stat,
                        'p_value': p_value,
                        'cohen_d': cohen_d,
                        'significant': p_value < 0.05,
                        'mean_diff': np.mean(diff)
                    }
        
        # Overall rankings
        model_rankings = {}
        for model in models:
            performances = model_performances[model]
            model_rankings[model] = {
                'mean_rmse': np.mean(performances['rmse']),
                'std_rmse': np.std(performances['rmse']),
                'mean_mae': np.mean(performances['mae']),
                'mean_r2': np.mean(performances['r2']),
                'rank_rmse': 0,  # Will be filled below
                'consistency': 1 / (1 + np.std(performances['rmse']))  # Lower std = higher consistency
            }
        
        # Calculate ranks
        sorted_models = sorted(models, key=lambda m: model_rankings[m]['mean_rmse'])
        for rank, model in enumerate(sorted_models):
            model_rankings[model]['rank_rmse'] = rank + 1
        
        return {
            'model_performances': model_performances,
            'statistical_tests': statistical_results,
            'rankings': model_rankings
        }
    
    def create_comprehensive_report(self, all_results: Dict, stats_results: Dict, save_path: str = "benchmark_results"):
        """Create comprehensive benchmark report"""
        Path(save_path).mkdir(exist_ok=True)
        
        print(f"\n📄 Creating comprehensive report in {save_path}/...")
        
        # 1. Summary statistics table
        rankings = stats_results['rankings']
        summary_df = pd.DataFrame({
            'Model': list(rankings.keys()),
            'Mean_RMSE': [rankings[m]['mean_rmse'] for m in rankings.keys()],
            'Std_RMSE': [rankings[m]['std_rmse'] for m in rankings.keys()],
            'Mean_MAE': [rankings[m]['mean_mae'] for m in rankings.keys()],
            'Mean_R2': [rankings[m]['mean_r2'] for m in rankings.keys()],
            'Rank': [rankings[m]['rank_rmse'] for m in rankings.keys()],
            'Consistency': [rankings[m]['consistency'] for m in rankings.keys()]
        })
        
        summary_df = summary_df.sort_values('Rank')
        summary_df.to_csv(f"{save_path}/summary_rankings.csv", index=False)
        
        # 2. Statistical significance tests
        stats_tests = stats_results['statistical_tests']
        significance_df = pd.DataFrame([
            {
                'Comparison': comp,
                'T_Statistic': results['t_statistic'],
                'P_Value': results['p_value'],
                'Cohen_D': results['cohen_d'],
                'Significant': results['significant'],
                'Mean_Difference': results['mean_diff']
            }
            for comp, results in stats_tests.items()
        ])
        
        significance_df.to_csv(f"{save_path}/statistical_tests.csv", index=False)
        
        # 3. Visualizations
        self._create_comprehensive_plots(all_results, stats_results, save_path)
        
        # 4. Detailed JSON report
        detailed_report = {
            'summary': {
                'best_model': summary_df.iloc[0]['Model'],
                'best_rmse': summary_df.iloc[0]['Mean_RMSE'],
                'total_scenarios': len(all_results),
                'models_tested': len(rankings)
            },
            'detailed_results': all_results,
            'statistical_analysis': stats_results
        }
        
        # Convert numpy types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj
        
        # Save only serializable parts
        serializable_report = {
            'summary': detailed_report['summary'],
            'statistical_analysis': {
                'rankings': convert_numpy(stats_results['rankings']),
                'statistical_tests': convert_numpy(stats_results['statistical_tests'])
            }
        }
        
        with open(f"{save_path}/detailed_report.json", 'w') as f:
            json.dump(serializable_report, f, indent=2)
        
        print("   ✅ Comprehensive report created:")
        print(f"      📊 Summary: {save_path}/summary_rankings.csv")
        print(f"      📈 Statistics: {save_path}/statistical_tests.csv") 
        print(f"      📄 Detailed: {save_path}/detailed_report.json")
        print(f"      🖼️  Plots: {save_path}/comprehensive_plots.png")
    
    def _create_comprehensive_plots(self, all_results: Dict, stats_results: Dict, save_path: str):
        """Create comprehensive visualization plots"""
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        
        # 1. Model rankings across scenarios
        ax = axes[0, 0]
        rankings = stats_results['rankings']
        models = list(rankings.keys())
        mean_rmses = [rankings[m]['mean_rmse'] for m in models]
        
        bars = ax.bar(models, mean_rmses, alpha=0.7)
        ax.set_title('Mean RMSE Across All Scenarios')
        ax.set_ylabel('RMSE')
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, rmse in zip(bars, mean_rmses):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                   f'{rmse:.3f}', ha='center', va='bottom')
        
        # 2. Performance consistency
        ax = axes[0, 1]
        consistencies = [rankings[m]['consistency'] for m in models]
        ax.bar(models, consistencies, alpha=0.7, color='orange')
        ax.set_title('Model Consistency (1/σ)')
        ax.set_ylabel('Consistency Score')
        ax.tick_params(axis='x', rotation=45)
        
        # 3. Scenario-wise performance heatmap
        ax = axes[0, 2]
        scenario_results = {}
        for scenario_name, results in all_results.items():
            scenario_results[scenario_name] = {model: result.metrics['rmse'] for model, result in results.items()}
        
        scenario_df = pd.DataFrame(scenario_results).T
        sns.heatmap(scenario_df, annot=True, fmt='.3f', ax=ax, cmap='RdYlBu_r')
        ax.set_title('RMSE by Scenario and Model')
        
        # 4. Statistical significance matrix
        ax = axes[0, 3]
        significance_matrix = np.zeros((len(models), len(models)))
        significance_matrix.fill(np.nan)
        
        for i, model1 in enumerate(models):
            for j, model2 in enumerate(models):
                if i != j:
                    comp_key = f'{model1}_vs_{model2}'
                    if comp_key in stats_results['statistical_tests']:
                        significance_matrix[i, j] = stats_results['statistical_tests'][comp_key]['p_value']
        
        sns.heatmap(significance_matrix, annot=True, fmt='.3f', ax=ax, 
                   xticklabels=models, yticklabels=models, cmap='RdYlGn')
        ax.set_title('P-Values (Pairwise Comparisons)')
        
        # 5. Distribution of RMSE across scenarios
        ax = axes[1, 0]
        model_perfs = stats_results['model_performances']
        for model in models:
            rmses = model_perfs[model]['rmse']
            ax.hist(rmses, alpha=0.6, label=model, bins=10)
        ax.set_title('RMSE Distribution Across Scenarios')
        ax.set_xlabel('RMSE')
        ax.set_ylabel('Frequency')
        ax.legend()
        
        # 6. R² comparison
        ax = axes[1, 1]
        r2_means = [np.mean(model_perfs[m]['r2']) for m in models]
        ax.bar(models, r2_means, alpha=0.7, color='green')
        ax.set_title('Mean R² Across Scenarios')
        ax.set_ylabel('R²')
        ax.tick_params(axis='x', rotation=45)
        
        # 7. Training time comparison
        ax = axes[1, 2]
        # Get training times from first scenario (assuming consistent across scenarios)
        first_scenario_results = list(all_results.values())[0]
        training_times = [result.training_time for result in first_scenario_results.values()]
        model_names = list(first_scenario_results.keys())
        
        ax.bar(model_names, training_times, alpha=0.7, color='purple')
        ax.set_title('Training Time Comparison')
        ax.set_ylabel('Time (seconds)')
        ax.tick_params(axis='x', rotation=45)
        
        # 8. Model parameters count
        ax = axes[1, 3]
        param_counts = [result.model_params for result in first_scenario_results.values()]
        ax.bar(model_names, param_counts, alpha=0.7, color='red')
        ax.set_title('Model Complexity (Parameters)')
        ax.set_ylabel('Parameter Count')
        ax.tick_params(axis='x', rotation=45)
        
        # 9. Effect sizes (Cohen's d)
        ax = axes[2, 0]
        effect_sizes = []
        comparisons = []
        for comp, results in stats_results['statistical_tests'].items():
            effect_sizes.append(abs(results['cohen_d']))
            comparisons.append(comp.replace('_vs_', ' vs '))
        
        bars = ax.barh(comparisons, effect_sizes, alpha=0.7)
        ax.set_title('Effect Sizes (|Cohen\'s d|)')
        ax.set_xlabel('Effect Size')
        
        # Color code by magnitude
        for bar, effect_size in zip(bars, effect_sizes):
            if effect_size > 0.8:
                bar.set_color('red')  # Large effect
            elif effect_size > 0.5:
                bar.set_color('orange')  # Medium effect
            else:
                bar.set_color('yellow')  # Small effect
        
        # 10. Winner frequency by scenario type
        ax = axes[2, 1]
        scenario_winners = {}
        for scenario_name, results in all_results.items():
            best_model = min(results.keys(), key=lambda m: results[m].metrics['rmse'])
            scenario_winners[scenario_name] = best_model
        
        winner_counts = {}
        for winner in scenario_winners.values():
            winner_counts[winner] = winner_counts.get(winner, 0) + 1
        
        ax.pie(winner_counts.values(), labels=winner_counts.keys(), autopct='%1.1f%%')
        ax.set_title('Winner Frequency Across Scenarios')
        
        # 11. Performance vs complexity trade-off
        ax = axes[2, 2]
        for model_name in models:
            rmse = rankings[model_name]['mean_rmse']
            params = next(result.model_params for result in first_scenario_results.values() 
                         if model_name in first_scenario_results and first_scenario_results[model_name] == result)
            ax.scatter(params, rmse, s=100, alpha=0.7, label=model_name)
        
        ax.set_xlabel('Model Parameters')
        ax.set_ylabel('Mean RMSE') 
        ax.set_title('Performance vs Complexity')
        ax.legend()
        ax.set_xscale('log')
        
        # 12. Energy drift for physics-based models (HNN/LNN)
        ax = axes[2, 3]
        energy_drifts = []
        physics_models = []
        
        for scenario_name, results in all_results.items():
            for model_name, result in results.items():
                if hasattr(result, 'energy_drift') and result.energy_drift is not None:
                    energy_drifts.append(result.energy_drift)
                    physics_models.append(f"{model_name}_{scenario_name}")
        
        if energy_drifts:
            ax.bar(range(len(energy_drifts)), energy_drifts, alpha=0.7)
            ax.set_xticks(range(len(physics_models)))
            ax.set_xticklabels(physics_models, rotation=45)
            ax.set_title('Energy Drift (Physics-Based Models)')
            ax.set_ylabel('Energy Drift')
        else:
            ax.text(0.5, 0.5, 'No Energy Drift Data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Energy Drift (No Data)')
        
        plt.tight_layout()
        plt.savefig(f'{save_path}/comprehensive_plots.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def run_full_benchmark_suite(self):
        """Run the complete benchmark suite"""
        print("🚀 Starting Comprehensive Benchmark Suite")
        print("=" * 80)
        
        # Load dataset
        dataset = self.load_comprehensive_dataset()
        
        # Create scenarios
        scenarios = self.create_benchmark_scenarios(dataset)
        
        # Run benchmarks on each scenario
        all_results = {}
        for scenario_name, scenario_data in scenarios.items():
            try:
                results = self.run_model_comparison(scenario_name, scenario_data)
                all_results[scenario_name] = results
            except Exception as e:
                print(f"   ❌ Failed to run {scenario_name}: {e}")
                continue
        
        if not all_results:
            print("❌ No benchmarks completed successfully!")
            return
        
        # Statistical analysis
        stats_results = self.statistical_analysis(all_results)
        
        # Create comprehensive report
        self.create_comprehensive_report(all_results, stats_results)
        
        # Print summary
        self._print_executive_summary(stats_results)
        
        return all_results, stats_results
    
    def _print_executive_summary(self, stats_results: Dict):
        """Print executive summary of results"""
        print("\n" + "=" * 80)
        print("📋 EXECUTIVE SUMMARY")
        print("=" * 80)
        
        rankings = stats_results['rankings']
        best_model = min(rankings.keys(), key=lambda m: rankings[m]['mean_rmse'])
        
        print(f"🏆 BEST OVERALL MODEL: {best_model}")
        print(f"   Mean RMSE: {rankings[best_model]['mean_rmse']:.4f}")
        print(f"   Consistency: {rankings[best_model]['consistency']:.4f}")
        
        print(f"\n📊 MODEL RANKINGS (by Mean RMSE):")
        sorted_models = sorted(rankings.keys(), key=lambda m: rankings[m]['mean_rmse'])
        for i, model in enumerate(sorted_models, 1):
            rmse = rankings[model]['mean_rmse']
            std = rankings[model]['std_rmse']
            print(f"   {i}. {model}: {rmse:.4f} (±{std:.4f})")
        
        # Significant differences
        sig_tests = stats_results['statistical_tests']
        significant_differences = [comp for comp, results in sig_tests.items() 
                                 if results['significant']]
        
        print(f"\n🔬 STATISTICALLY SIGNIFICANT DIFFERENCES: {len(significant_differences)}")
        for comp in significant_differences[:5]:  # Show top 5
            results = sig_tests[comp]
            print(f"   {comp}: p={results['p_value']:.4f}, d={results['cohen_d']:.3f}")
        
        print(f"\n💡 KEY INSIGHTS:")
        
        # Find most consistent model
        most_consistent = max(rankings.keys(), key=lambda m: rankings[m]['consistency'])
        print(f"   • Most Consistent: {most_consistent}")
        
        # Find models with large effect sizes
        large_effects = [comp for comp, results in sig_tests.items() 
                        if abs(results['cohen_d']) > 0.5]
        if large_effects:
            print(f"   • {len(large_effects)} comparisons show medium/large effect sizes")
        
        print("=" * 80)


if __name__ == "__main__":
    # Set matplotlib backend for headless operation
    import matplotlib
    matplotlib.use('Agg')
    
    # Run comprehensive benchmark suite
    suite = ComprehensiveBenchmarkSuite()
    results = suite.run_full_benchmark_suite()
    
    print("\n✅ Comprehensive benchmark suite completed!")
    print("📁 Check 'benchmark_results/' directory for detailed reports and visualizations.")