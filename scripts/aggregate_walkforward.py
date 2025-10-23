import json
import glob
import os
import pandas as pd
import numpy as np

INPUT_GLOB = os.path.join('advanced_results', 'walk_forward_*_*.json')
OUT_CSV = os.path.join('advanced_results', 'best_models.csv')
OUT_TEX = os.path.join('advanced_results', 'best_models.tex')

files = glob.glob(INPUT_GLOB)
if len(files) == 0:
    print('No walk-forward JSON files found in advanced_results/. Run walk-forward CV first.')
    raise SystemExit(1)

summary_rows = []
# Structure: walk_forward_{SYMBOL}_{MODEL}.json
for path in files:
    base = os.path.basename(path)
    parts = base.replace('walk_forward_', '').replace('.json', '').rsplit('_', 1)
    if len(parts) != 2:
        continue
    symbol, model = parts

    with open(path, 'r') as f:
        folds = json.load(f)

    # folds is a list of per-fold metrics dicts (whatever evaluate_model returned)
    # compute mean metrics across folds for numeric keys
    numeric_keys = ['rmse', 'mae', 'mape', 'directional_accuracy', 'sharpe_pred']
    aggreg = {}
    for k in numeric_keys:
        vals = []
        for fold in folds:
            v = fold.get(k)
            if v is None:
                # Some folds may nest metrics differently; try top level numeric keys
                continue
            try:
                vals.append(float(v))
            except Exception:
                pass
        aggreg[k + '_mean'] = np.mean(vals) if len(vals) > 0 else np.nan
        aggreg[k + '_std'] = np.std(vals) if len(vals) > 0 else np.nan

    row = {
        'Symbol': symbol,
        'Model': model,
        'RMSE_Mean': aggreg['rmse_mean'],
        'RMSE_Std': aggreg['rmse_std'],
        'MAE_Mean': aggreg['mae_mean'],
        'MAPE_Mean': aggreg['mape_mean'],
        'DirAcc_Mean': aggreg['directional_accuracy_mean'],
        'Sharpe_Mean': aggreg['sharpe_pred_mean'],
        'SourceFile': base
    }
    summary_rows.append(row)

if len(summary_rows) == 0:
    print('No valid summary rows extracted from JSON files.')
    raise SystemExit(1)

df = pd.DataFrame(summary_rows)
# Determine best model per symbol by RMSE_Mean
best_rows = []
for symbol, g in df.groupby('Symbol'):
    g_sorted = g.sort_values('RMSE_Mean', na_position='last')
    best = g_sorted.iloc[0]
    best_rows.append(best.to_dict())

best_df = pd.DataFrame(best_rows)
# Save CSV
os.makedirs('advanced_results', exist_ok=True)
best_df.to_csv(OUT_CSV, index=False)
# Save LaTeX table
with open(OUT_TEX, 'w') as f:
    f.write(best_df.to_latex(index=False, float_format='%.4f'))

print(f'Wrote {OUT_CSV} and {OUT_TEX}.')
print(best_df)
