"""
14_scatter_data.py
==================

Export the numeric coordinates behind the trade-off scatter plots (script 13).

Groups the master metrics by (Task, Model) and averages RMSE and MSJ, then
appends one Human "Ground Truth" row per task at RMSE = 0 with the human MSJ,
and writes the sorted table to CSV for use in tables / LaTeX.

Output
------
* ``csv_results/SCATTER_PLOT_COORDINATES.csv``
"""

import os

import pandas as pd

import config as cfg


def main():
    print("--- EXTRACTING NUMERIC SCATTER-PLOT COORDINATES ---")

    # 1. Load the master table (all raw data).
    master_path = os.path.join(cfg.CSV_OUT_DIR, 'MASTER_METRICS_ALL_VIDEOS.csv')
    if not os.path.exists(master_path):
        print(f"Error: {master_path} not found")
        return

    df = pd.read_csv(master_path)

    # 2. Load the human baseline (to include it as a reference row).
    baseline_path = os.path.join(cfg.CSV_OUT_DIR, 'HUMAN_BASELINE_MSJ.csv')
    baseline_dict = {}
    if os.path.exists(baseline_path):
        bs_df = pd.read_csv(baseline_path)
        baseline_dict = dict(zip(bs_df['Task'], bs_df['Baseline_MSJ']))

    # 3. Average RMSE and MSJ per task and model (same as the plotting script).
    grouped = df.groupby(['Task', 'Model'])[['RMSE', 'MSJ']].mean().reset_index()

    # 4. Add the Human (Ground Truth) reference rows.
    human_rows = []
    tasks = df['Task'].unique()
    for task in tasks:
        msj_val = baseline_dict.get(task, 524.0)
        human_rows.append({
            'Task': task,
            'Model': 'Ground Truth (Human)',
            'RMSE': 0.0,   # The human is the reference: zero error relative to itself.
            'MSJ': msj_val
        })

    df_human = pd.DataFrame(human_rows)
    final_df = pd.concat([grouped, df_human], ignore_index=True)

    # 5. Sort for readability.
    final_df = final_df.sort_values(by=['Task', 'RMSE'])

    # 6. Save and show.
    out_path = os.path.join(cfg.CSV_OUT_DIR, 'SCATTER_PLOT_COORDINATES.csv')
    final_df.to_csv(out_path, index=False)

    print("\n" + "=" * 80)
    print(f"DATA WRITTEN TO: {out_path}")
    print("=" * 80)
    print(final_df)
    print("-" * 80)
    print("Copy these values into your results tables / comparisons.")


if __name__ == "__main__":
    main()
