"""
interpretations.py
==================

Numeric box-plot interpretation helper for the write-up.

Reads the master metrics table (from stage 06) and prints, for RMSE and MSJ,
per-(model, arm) descriptive statistics (count, mean, std, min, Q1, median, Q3,
max), the percentage improvement of the best global model over the AR baseline,
and a global model ranking. The ranking is also exported to CSV.

Output
------
* ``csv_results/THESIS_NUMERIC_DATA.csv``
"""

import os

import pandas as pd

import config as cfg


def main():
    # 1. Load the master table (produced by stage 06).
    file_path = os.path.join(cfg.CSV_OUT_DIR, 'MASTER_METRICS_ALL_VIDEOS.csv')

    print(f"--- READING DATA FROM: {file_path} ---")

    if not os.path.exists(file_path):
        print("ERROR: MASTER_METRICS_ALL_VIDEOS.csv not found")
        print("Run '06_statistical_analysis.py' first.")
        return

    df = pd.read_csv(file_path)

    metrics = ['RMSE', 'MSJ']

    print("\n" + "=" * 80)
    print("DETAILED STATISTICS FOR BOX-PLOT INTERPRETATION")
    print("=" * 80)

    for metric in metrics:
        print(f"\n>>> {metric} ANALYSIS (lower is better) <<<")

        # Group by model and arm and compute the key box-plot statistics.
        # 50% is the median (line in the box); 25%/75% (Q1/Q3) are the box edges.
        stats = df.groupby(['Model', 'Arm'])[metric].describe(percentiles=[0.25, 0.5, 0.75])

        summary = stats[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
        summary.columns = ['N_Samples', 'Mean', 'Std', 'Min', 'Q1 (25%)', 'Median', 'Q3 (75%)', 'Max']

        # Sort by mean to get an automatic ranking.
        summary = summary.sort_values(by='Mean', ascending=True)

        print(summary)

        # Percentage improvement of the best model over the AR baseline.
        try:
            global_stats = df.groupby('Model')[metric].mean().sort_values()
            best_model = global_stats.index[0]
            worst_model = global_stats.index[-1]

            if 'AR_Model (MA)' in global_stats:
                baseline_val = global_stats['AR_Model (MA)']
                best_val = global_stats[best_model]
                improvement = ((baseline_val - best_val) / baseline_val) * 100

                print(f"\n[INSIGHT {metric}]:")
                print(f"   - Best global model: {best_model} ({best_val:.4f})")
                print(f"   - Baseline (AR): {baseline_val:.4f}")
                print(f"   - Improvement of best model vs AR: {improvement:.2f}%")
        except Exception:
            pass

        print("-" * 80)

    # ---------------------------------------------------------
    # GLOBAL RANKING TABLE (for the bar figure)
    # ---------------------------------------------------------
    print("\n>>> GLOBAL MODEL RANKING (mean over both arms) <<<")
    ranking = df.groupby('Model')[['RMSE', 'MSJ']].agg(['mean', 'std'])

    ranking.columns = ['RMSE_Mean', 'RMSE_Std', 'MSJ_Mean', 'MSJ_Std']
    ranking = ranking.sort_values('RMSE_Mean')

    print(ranking)

    # Save a clean CSV to copy into Excel / LaTeX.
    out_file = os.path.join(cfg.CSV_OUT_DIR, 'THESIS_NUMERIC_DATA.csv')
    ranking.to_csv(out_file)
    print(f"\nFile saved for your report: {out_file}")


if __name__ == "__main__":
    main()
