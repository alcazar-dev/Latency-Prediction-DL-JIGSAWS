"""
11_detailed_axis_analysis.py
============================

Per-axis error analysis for selected expert trials.

For each expert trial / arm / model / axis (X, Y, Z) it reads the
``trajectories.csv`` written by stage 05 and computes:

* ``Dist_Diff_mm``   - mean absolute position error (MAE).
* ``Rate_Diff_mm_s`` - mean absolute velocity error (via ``np.gradient``).
* ``Rate_Similarity``- Pearson correlation of the velocity profiles (shape match).

It then prints per-axis and per-model summaries to highlight which axis is the
hardest to predict.

Output
------
* ``csv_results/DETAILED_AXIS_ANALYSIS.csv``
"""

import os

import numpy as np
import pandas as pd

import config as cfg

# Specific expert trials used for this analysis.
EXPERT_VIDEOS = [
    'Suturing_E001',
    'Knot_Tying_E004',
    'Needle_Passing_D005'
]

ARMS = ['Right_PSM1', 'Left_PSM2']
AXES = ['X', 'Y', 'Z']


def calculate_axis_metrics(real, pred, dt):
    """Compute detailed metrics for a single axis (1D arrays).

    Returns:
        (mae_pos, mae_vel, corr_vel) where ``corr_vel`` is the Pearson
        correlation between the real and predicted velocity profiles.
    """
    # 1. Position error (MAE: more interpretable than RMSE as "average distance").
    pos_diff = np.abs(real - pred)
    mae_pos = np.mean(pos_diff)

    # 2. Rate of change (velocity) via a simple finite difference.
    vel_real = np.gradient(real, dt)
    vel_pred = np.gradient(pred, dt)

    # Velocity magnitude error.
    vel_diff = np.abs(vel_real - vel_pred)
    mae_vel = np.mean(vel_diff)

    # Velocity-shape similarity (Pearson correlation): tells us whether the two
    # accelerate/decelerate at the same time even if magnitudes differ slightly.
    if np.std(vel_real) == 0 or np.std(vel_pred) == 0:
        corr_vel = 0.0  # Avoid divide-by-zero when there is no motion.
    else:
        corr_vel = np.corrcoef(vel_real, vel_pred)[0, 1]

    return mae_pos, mae_vel, corr_vel


def main():
    print("--- DETAILED PER-AXIS ANALYSIS (Experts) ---")
    print(f"Trials to analyze: {EXPERT_VIDEOS}")

    results = []

    for video_id in EXPERT_VIDEOS:
        print(f"\nProcessing trial: {video_id}...")

        for arm in ARMS:
            # Path to the trajectories file produced by stage 05.
            csv_path = os.path.join(cfg.CSV_SPECIFIC_DIR, video_id, arm, 'trajectories.csv')

            if not os.path.exists(csv_path):
                print(f"   [WARN] {csv_path} not found. Skipping.")
                continue

            print(f"   -> Analyzing arm: {arm}")
            df = pd.read_csv(csv_path)

            # Identify models from the column names. Columns look like
            # Real_X, Real_Y, Real_Z, Model1_X, ... We pull the model names from
            # the columns ending in _X (excluding 'Real').
            model_cols = [c.replace('_X', '') for c in df.columns if c.endswith('_X') and 'Real' not in c]

            for model in model_cols:
                for axis in AXES:
                    real_col = f"Real_{axis}"
                    pred_col = f"{model}_{axis}"

                    if real_col not in df.columns or pred_col not in df.columns:
                        continue

                    real_data = df[real_col].values
                    pred_data = df[pred_col].values

                    mae_pos, mae_vel, corr_vel = calculate_axis_metrics(real_data, pred_data, cfg.DT)

                    results.append({
                        'Video': video_id,
                        'Arm': arm,
                        'Model': model,
                        'Axis': axis,
                        'Dist_Diff_mm': mae_pos,    # Mean position difference.
                        'Rate_Diff_mm_s': mae_vel,  # Mean velocity difference.
                        'Rate_Similarity': corr_vel # Correlation (1.0 is perfect).
                    })

    if not results:
        print("No results generated.")
        return

    df_res = pd.DataFrame(results)

    out_path = os.path.join(cfg.CSV_OUT_DIR, 'DETAILED_AXIS_ANALYSIS.csv')
    df_res.to_csv(out_path, index=False)
    print(f"\nResults saved to: {out_path}")

    # --- INTERPRETATION SUMMARY ---
    print("\n" + "=" * 60)
    print("MEAN SUMMARY PER AXIS (where do models struggle most?)")
    print("=" * 60)

    summary_axis = df_res.groupby(['Axis', 'Model'])[['Dist_Diff_mm', 'Rate_Similarity']].mean()
    print(summary_axis)

    print("\n" + "=" * 60)
    print("SUMMARY PER MODEL (mean over all axes and trials)")
    print("=" * 60)
    summary_model = df_res.groupby(['Model'])[['Dist_Diff_mm', 'Rate_Diff_mm_s', 'Rate_Similarity']].mean().sort_values('Dist_Diff_mm')
    print(summary_model)


if __name__ == "__main__":
    main()
