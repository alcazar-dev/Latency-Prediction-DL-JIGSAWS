"""
17_statistics_jerk.py
=====================

Significance testing on the smoothness (jerk) distributions.

For each task it loads ``model_predictions_<task>.npz`` and builds a per-sample
squared-jerk distribution for the ground truth and for each deep model, then
runs one-sided Wilcoxon signed-rank tests:

* LSTM vs CNN  (is the LSTM smoother than the CNN?)
* LSTM vs Human (does the LSTM filter tremor, i.e. become smoother than human?)

Output
------
* ``csv_results/jerk_statistics.csv``

NOTE
----
Like script 16, this reads its paths from ``config.py`` for portability instead
of the original hard-coded absolute directory.
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import config as cfg

# --- CONFIGURATION (sourced from config.py for portability) -------------------
BASE_DIR = cfg.OUTPUT_DIR
TASKS = ['Suturing', 'Knot_Tying', 'Needle_Passing']
DT = 1.0 / 30.0  # 30 Hz.


def get_jerk_distribution(trajectory, dt):
    """Return the per-sample squared-jerk magnitude of a trajectory.

    Applies three successive finite differences (velocity, acceleration, jerk)
    and sums the squared jerk over the axes, giving a 1D distribution of length
    ``N_samples - 3``.
    """
    # 1st derivative: velocity.
    vel = np.diff(trajectory, axis=0) / dt
    # 2nd derivative: acceleration.
    acc = np.diff(vel, axis=0) / dt
    # 3rd derivative: jerk.
    jerk = np.diff(acc, axis=0) / dt

    # Squared jerk magnitude per time step. Shape: (N_samples - 3,).
    jerk_squared_magnitude = np.sum(jerk ** 2, axis=1)
    return jerk_squared_magnitude


def run_jerk_statistics():
    print("--- SMOOTHNESS STATISTICAL ANALYSIS (JERK / BIO-FIDELITY) ---")
    results = []

    for task in TASKS:
        print(f"\nProcessing: {task}")
        file_path = os.path.join(BASE_DIR, f"model_predictions_{task}.npz")

        if not os.path.exists(file_path):
            continue

        data = np.load(file_path)
        y_true = data['y_test']  # Human.

        # 1. Jerk distributions.
        jerk_human = get_jerk_distribution(y_true, DT)

        models_jerk = {}
        for name in ['preds_lstm', 'preds_cnn', 'preds_gru']:
            if name in data:
                models_jerk[name] = get_jerk_distribution(data[name], DT)

        # 2. COMPARISON 1: is the LSTM smoother than the CNN? (H: LSTM < CNN)
        if 'preds_lstm' in models_jerk and 'preds_cnn' in models_jerk:
            stat, p_val = wilcoxon(models_jerk['preds_lstm'], models_jerk['preds_cnn'], alternative='less')
            winner = "LSTM is smoother" if p_val < 0.05 else "Equal / CNN smoother"

            results.append({
                "Task": task,
                "Comparison": "LSTM vs CNN (Smoothness)",
                "P-Value": p_val,
                "Conclusion": winner
            })
            print(f"  > LSTM vs CNN: {winner} (p={p_val:.4e})")

        # 3. COMPARISON 2: is the LSTM smoother than the HUMAN? (H: LSTM < Human)
        if 'preds_lstm' in models_jerk:
            # Align lengths if they differ by a frame or two due to diff().
            min_len = min(len(jerk_human), len(models_jerk['preds_lstm']))
            stat, p_val = wilcoxon(models_jerk['preds_lstm'][:min_len], jerk_human[:min_len], alternative='less')

            is_smoother = "YES (filters tremor)" if p_val < 0.05 else "NO (equal/worse)"
            results.append({
                "Task": task,
                "Comparison": "LSTM vs HUMAN (Tremor Reduction)",
                "P-Value": p_val,
                "Conclusion": is_smoother
            })
            print(f"  > LSTM vs Human: {is_smoother} (p={p_val:.4e})")

    # Save the table.
    df = pd.DataFrame(results)
    csv_path = os.path.join(BASE_DIR, "csv_results", "jerk_statistics.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    run_jerk_statistics()
