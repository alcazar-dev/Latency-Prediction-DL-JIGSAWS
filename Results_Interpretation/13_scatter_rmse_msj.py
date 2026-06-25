"""
13_scatter_rmse_msj.py
======================

Per-task RMSE-vs-MSJ trade-off scatter plots (accuracy vs. naturalness).

For each task it averages the master metrics per model, plots each model in the
RMSE (x) / MSJ (y) plane, marks the human Ground Truth as a green star at
(0, human_MSJ), and annotates the human "Bio-Fidelity" line and the
over-smoothing (robotic) region near MSJ = 0.

Output
------
* ``plots/TradeOff_Scatter_<task>.png``
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config as cfg


def main():
    print("--- GENERATING TRADE-OFF SCATTER PLOTS ---")

    # 1. Load the master metrics.
    master_path = os.path.join(cfg.CSV_OUT_DIR, 'MASTER_METRICS_ALL_VIDEOS.csv')
    if not os.path.exists(master_path):
        print(f"Error: {master_path} not found")
        return

    df = pd.read_csv(master_path)

    # 2. Load the human baseline (fall back to a global 524 if missing).
    baseline_path = os.path.join(cfg.CSV_OUT_DIR, 'HUMAN_BASELINE_MSJ.csv')
    baseline_dict = {}
    if os.path.exists(baseline_path):
        bs_df = pd.read_csv(baseline_path)
        baseline_dict = dict(zip(bs_df['Task'], bs_df['Baseline_MSJ']))

    # 3. Style.
    sns.set_theme(style="whitegrid", context="talk")  # 'talk' = larger fonts for papers.
    tasks = sorted(df['Task'].unique())

    # Color map (consistent with the other plots).
    model_colors = {
        'LSTM': 'blue',
        'GRU': 'red',
        'CNN': 'orange',
        'KALMAN': 'purple',
        'UKF_Baseline': 'brown',
        'LSTM-KF_Hybrid': 'cyan',
        'AR_Model (MA)': 'gray'
    }

    # 4. One figure per task.
    for task in tasks:
        print(f"   -> Processing: {task}")
        plt.figure(figsize=(12, 10))

        # Filter the task and average per model.
        task_df = df[df['Task'] == task]
        summary = task_df.groupby('Model')[['RMSE', 'MSJ']].mean().reset_index()

        # Human baseline for this task.
        human_msj = baseline_dict.get(task, 524.0)

        # A. DRAW MODELS.
        sns.scatterplot(
            data=summary,
            x='RMSE',
            y='MSJ',
            hue='Model',
            style='Model',  # Different markers for accessibility.
            s=400,          # Large markers.
            palette=model_colors,
            zorder=5
        )

        # B. DRAW HUMAN GROUND TRUTH at (0, human_msj).
        plt.scatter([0], [human_msj], color='green', s=600, marker='*', label='Ground Truth (Ideal)', zorder=6, edgecolors='black')

        # C. LABELS AND ZONES.
        for i, row in summary.iterrows():
            plt.text(
                row['RMSE'] + (summary['RMSE'].max() * 0.02),
                row['MSJ'],
                row['Model'],
                fontsize=11,
                color='black',
                weight='bold',
                va='center'
            )

        # Human reference line.
        plt.axhline(y=human_msj, color='green', linestyle='--', alpha=0.5)
        plt.text(summary['RMSE'].max(), human_msj + 5, ' Bio-Fidelity (Human)', color='green', va='bottom', ha='right', fontsize=12, fontweight='bold')

        # Over-smoothing zone (near 0).
        plt.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
        plt.text(summary['RMSE'].max(), 5, ' Over-smoothing (Robotic)', color='gray', va='bottom', ha='right', fontsize=10, fontstyle='italic')

        # Titles and axes.
        plt.title(f'Accuracy vs. Naturalness trade-off: {task}', fontsize=18, fontweight='bold', pad=20)
        plt.xlabel(r'Position error (RMSE) [mm] $\leftarrow$ (Better)', fontsize=14, fontweight='bold')
        plt.ylabel(r'Smoothness (MSJ) $\leftarrow$ (More natural)', fontsize=14, fontweight='bold')

        # Limits so the star at 0 is visible.
        plt.xlim(left=-0.001)
        plt.ylim(bottom=-10)

        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., title='Model')

        plt.tight_layout()

        save_path = os.path.join(cfg.PLOT_DIR, f'TradeOff_Scatter_{task}.png')
        plt.savefig(save_path, dpi=300)
        print(f"      Saved: {save_path}")
        plt.close()


if __name__ == "__main__":
    main()
