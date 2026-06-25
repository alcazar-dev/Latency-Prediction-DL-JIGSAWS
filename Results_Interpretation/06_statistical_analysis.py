"""
06_statistical_analysis.py
==========================

Aggregate every per-trial ``metrics.csv`` produced by stage 5 into global
summaries and box plots.

It walks ``csv_specific_videos/<trial>/<arm>/metrics.csv``, concatenates them
into a master table, computes per-(arm, model) statistics (mean/std/min/max of
RMSE, MAE, MSJ), prints the top-3 models per arm, and renders RMSE and MSJ box
plots.

Outputs
-------
* ``csv_results/MASTER_METRICS_ALL_VIDEOS.csv``
* ``csv_results/STATISTICAL_SUMMARY.csv``
* ``plots/Boxplot_RMSE_Global.png`` and ``plots/Boxplot_MSJ_Global.png``
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config as cfg


def main():
    print("--- RUNNING SCRIPT: 06_statistical_analysis ---")
    print("Goal: aggregate every trial's 'metrics.csv' and draw global conclusions.")

    # 1. Collect every metrics.csv.
    all_metrics = []
    root_dir = cfg.CSV_SPECIFIC_DIR

    if not os.path.exists(root_dir):
        print(f"Error: directory {root_dir} does not exist. Run stage 05 first.")
        return

    print(f"Searching for files in: {root_dir}...")

    # Walk: csv_specific/<trial>/<arm>/metrics.csv
    for video_id in os.listdir(root_dir):
        video_path = os.path.join(root_dir, video_id)
        if not os.path.isdir(video_path):
            continue

        for arm_name in os.listdir(video_path):
            arm_path = os.path.join(video_path, arm_name)
            if not os.path.isdir(arm_path):
                continue

            metrics_file = os.path.join(arm_path, 'metrics.csv')
            if os.path.exists(metrics_file):
                try:
                    df = pd.read_csv(metrics_file)
                    # Add context columns.
                    df['Video'] = video_id
                    df['Arm'] = arm_name

                    # Try to infer the task from the trial id (e.g. 'Suturing_G002').
                    parts = video_id.split('_')
                    if len(parts) >= 2:
                        df['Task'] = parts[0]

                    all_metrics.append(df)
                except Exception as e:
                    print(f"Error reading {metrics_file}: {e}")

    if not all_metrics:
        print("No metrics.csv files found. Did you run stage 05?")
        return

    # 2. Build the master DataFrame.
    master_df = pd.concat(all_metrics, ignore_index=True)
    print(f"\nData collected: {len(master_df)} total rows.")

    master_csv_path = os.path.join(cfg.CSV_OUT_DIR, 'MASTER_METRICS_ALL_VIDEOS.csv')
    master_df.to_csv(master_csv_path, index=False)
    print(f"Master table saved to: {master_csv_path}")

    # 3. Statistical analysis (mean/std per model and arm).
    summary = master_df.groupby(['Arm', 'Model'])[['RMSE', 'MAE', 'MSJ']].agg(['mean', 'std', 'min', 'max'])

    # Flatten the column names for export.
    summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
    summary = summary.reset_index()

    summary_path = os.path.join(cfg.CSV_OUT_DIR, 'STATISTICAL_SUMMARY.csv')
    summary.to_csv(summary_path, index=False)
    print(f"\nStatistical summary saved to: {summary_path}")

    print("\n--- TOP 3 MODELS PER ARM (lowest mean RMSE) ---")
    for arm in master_df['Arm'].unique():
        print(f"\n[{arm}]")
        arm_data = summary[summary['Arm'] == arm].sort_values('RMSE_mean')
        print(arm_data[['Model', 'RMSE_mean', 'RMSE_std', 'MSJ_mean']].head(3))

    # 4. Box plots.
    sns.set_style("whitegrid")

    # A. RMSE box plot (accuracy).
    plt.figure(figsize=(14, 8))
    sns.boxplot(x='Model', y='RMSE', hue='Arm', data=master_df, palette="Set3", showfliers=False)
    plt.title('Position-error (RMSE) distribution by model and arm')
    plt.ylabel('RMSE (mm) - lower is better')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.PLOT_DIR, 'Boxplot_RMSE_Global.png'))
    print("Plot generated: Boxplot_RMSE_Global.png")

    # B. MSJ box plot (smoothness).
    plt.figure(figsize=(14, 8))
    sns.boxplot(x='Model', y='MSJ', hue='Arm', data=master_df, palette="Set2", showfliers=False)
    plt.title('Smoothness (MSJ) distribution by model and arm')
    plt.ylabel('MSJ (jerk) - lower is smoother')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.PLOT_DIR, 'Boxplot_MSJ_Global.png'))
    print("Plot generated: Boxplot_MSJ_Global.png")

    print("\n--- 06_statistical_analysis COMPLETE ---")


if __name__ == "__main__":
    main()
