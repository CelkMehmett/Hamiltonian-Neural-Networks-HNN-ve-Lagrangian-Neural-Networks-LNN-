"""
Quick Benchmark Report Generator
===============================

Generate a summary report from the benchmark results we have so far.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def create_quick_report():
    """Create a quick summary report based on available results"""
    print("📊 Creating Quick Benchmark Report...")
    
    # Results from the benchmark run (manual extraction)
    results_data = {
        'full_regime_switching': {'LSTM': 136.3563, 'Transformer': 135.9054},
        'bull_market_only': {'LSTM': 135.9217, 'Transformer': 136.0027},
        'high_volatility': {'LSTM': 138.3877, 'Transformer': 139.0998},
        'crisis_and_recovery': {'LSTM': 142.7217, 'Transformer': 142.4626},
        'mean_reverting_assets': {'LSTM': 136.1592, 'Transformer': 136.2330}
    }
    
    # Create results directory
    Path("quick_report").mkdir(exist_ok=True)
    
    # 1. Summary table
    summary_data = []
    for scenario, models in results_data.items():
        for model, rmse in models.items():
            summary_data.append({
                'Scenario': scenario,
                'Model': model,
                'RMSE': rmse
            })
    
    df = pd.DataFrame(summary_data)
    pivot_df = df.pivot(index='Scenario', columns='Model', values='RMSE')
    
    # Calculate averages
    pivot_df.loc['Average'] = pivot_df.mean()
    
    print("\n📋 RMSE Results by Scenario:")
    print(pivot_df.round(4))
    
    # Save to CSV
    pivot_df.to_csv("quick_report/rmse_by_scenario.csv")
    
    # 2. Overall comparison
    lstm_avg = np.mean([models['LSTM'] for models in results_data.values()])
    transformer_avg = np.mean([models['Transformer'] for models in results_data.values()])
    
    print(f"\n🏆 Overall Average RMSE:")
    print(f"   LSTM: {lstm_avg:.4f}")
    print(f"   Transformer: {transformer_avg:.4f}")
    
    if transformer_avg < lstm_avg:
        winner = "Transformer"
        improvement = (lstm_avg - transformer_avg) / lstm_avg * 100
    else:
        winner = "LSTM"
        improvement = (transformer_avg - lstm_avg) / transformer_avg * 100
    
    print(f"   Winner: {winner} (by {improvement:.2f}%)")
    
    # 3. Scenario analysis
    print(f"\n📈 Scenario Analysis:")
    for scenario, models in results_data.items():
        lstm_rmse = models['LSTM']
        transformer_rmse = models['Transformer']
        better_model = 'Transformer' if transformer_rmse < lstm_rmse else 'LSTM'
        diff = abs(lstm_rmse - transformer_rmse)
        print(f"   {scenario}: {better_model} wins by {diff:.4f} RMSE")
    
    # 4. Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Bar chart comparison
    scenarios = list(results_data.keys())
    lstm_scores = [results_data[s]['LSTM'] for s in scenarios]
    transformer_scores = [results_data[s]['Transformer'] for s in scenarios]
    
    x = np.arange(len(scenarios))
    width = 0.35
    
    ax1.bar(x - width/2, lstm_scores, width, label='LSTM', alpha=0.8, color='blue')
    ax1.bar(x + width/2, transformer_scores, width, label='Transformer', alpha=0.8, color='orange')
    
    ax1.set_xlabel('Scenarios')
    ax1.set_ylabel('RMSE')
    ax1.set_title('RMSE Comparison by Scenario')
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.replace('_', '\\n') for s in scenarios], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Overall comparison pie chart
    models = ['LSTM', 'Transformer']
    avg_scores = [lstm_avg, transformer_avg]
    colors = ['blue', 'orange']
    
    # Invert scores for pie chart (lower RMSE = better)
    max_score = max(avg_scores)
    inverted_scores = [max_score - score for score in avg_scores]
    
    ax2.pie(inverted_scores, labels=models, colors=colors, autopct='%1.1f%%', startangle=90)
    ax2.set_title('Overall Performance\\n(Lower RMSE = Better)')
    
    plt.tight_layout()
    plt.savefig('quick_report/performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Insights and recommendations
    insights = []
    
    # Performance consistency
    lstm_std = np.std(lstm_scores)
    transformer_std = np.std(transformer_scores)
    more_consistent = "LSTM" if lstm_std < transformer_std else "Transformer"
    insights.append(f"Model Consistency: {more_consistent} is more consistent across scenarios (std: {min(lstm_std, transformer_std):.4f} vs {max(lstm_std, transformer_std):.4f})")
    
    # Scenario-specific performance
    scenario_winners = {}
    for scenario, models in results_data.items():
        winner = 'Transformer' if models['Transformer'] < models['LSTM'] else 'LSTM'
        scenario_winners[winner] = scenario_winners.get(winner, 0) + 1
    
    if scenario_winners.get('Transformer', 0) > scenario_winners.get('LSTM', 0):
        insights.append("Scenario Dominance: Transformer wins in more scenarios")
    else:
        insights.append("Scenario Dominance: LSTM wins in more scenarios")
    
    # Crisis performance
    crisis_better = 'Transformer' if results_data['crisis_and_recovery']['Transformer'] < results_data['crisis_and_recovery']['LSTM'] else 'LSTM'
    insights.append(f"Crisis Resilience: {crisis_better} performs better during crisis periods")
    
    # High volatility performance  
    vol_better = 'Transformer' if results_data['high_volatility']['Transformer'] < results_data['high_volatility']['LSTM'] else 'LSTM'
    insights.append(f"Volatility Handling: {vol_better} handles high volatility better")
    
    # 6. Save comprehensive report
    report_text = f"""
Financial Time Series Forecasting Benchmark Report
=================================================

Executive Summary:
-----------------
• Best Overall Model: {winner}
• Performance Improvement: {improvement:.2f}%
• Total Scenarios Tested: {len(results_data)}
• Models Compared: LSTM, Transformer

Detailed Results:
-----------------
{pivot_df.round(4).to_string()}

Key Insights:
-------------
"""
    
    for insight in insights:
        report_text += f"• {insight}\n"
    
    report_text += f"""

Limitations & Notes:
-------------------
• HNN and LNN models encountered gradient computation issues during testing
• This analysis is based on RMSE metric only
• Further testing with more diverse datasets recommended
• Statistical significance testing not performed due to limited model results

Recommendations:
---------------
• {'Transformer' if transformer_avg < lstm_avg else 'LSTM'} shows better overall performance for financial forecasting
• Consider ensemble methods combining both models
• Investigate HNN/LNN gradient issues for future comparisons
• Expand testing to include more financial metrics (Sharpe ratio, VaR, etc.)

Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    with open("quick_report/benchmark_report.txt", "w") as f:
        f.write(report_text)
    
    print(f"\n📄 Quick Report Generated:")
    print(f"   📊 Data: quick_report/rmse_by_scenario.csv")
    print(f"   📈 Plots: quick_report/performance_comparison.png") 
    print(f"   📋 Summary: quick_report/benchmark_report.txt")
    
    print(f"\n💡 Key Insights:")
    for insight in insights:
        print(f"   • {insight}")
    
    return {
        'summary': pivot_df,
        'winner': winner,
        'improvement': improvement,
        'insights': insights
    }


if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')
    
    results = create_quick_report()
    print("\n✅ Quick benchmark report completed!")