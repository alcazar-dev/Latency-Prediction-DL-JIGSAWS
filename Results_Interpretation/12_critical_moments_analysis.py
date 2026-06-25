"""
12_critical_moments_analysis.py
===============================

Find each model's best and worst moments within selected expert trials.

For every expert trial / arm it reads the ``trajectories.csv`` from stage 05,
computes the instantaneous 3D Euclidean error between prediction and ground
truth, smooths it with a centered rolling mean over a ``WINDOW_SECONDS`` window,
and reports the timestamps (MM:SS.ms) and frame ranges of the lowest- and
highest-error windows. These timestamps feed script 15, which grabs the
corresponding video frames.

Output
------
* ``csv_results/CRITICAL_MOMENTS_TIMEFRAMES.csv``
"""

import os

import numpy as np
import pandas as pd

import config as cfg

# Configuration.
WINDOW_SECONDS = 1.0  # Window length (seconds) that defines a sustained "moment".
EXPERT_VIDEOS = [
    'Suturing_E001',
    'Knot_Tying_E004',
    'Needle_Passing_D005'
]
ARMS = ['Right_PSM1', 'Left_PSM2']


def format_time(seconds):
    """Convert seconds to an ``MM:SS.ms`` string."""
    m = int(seconds // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 100)
    return f"{m:02d}:{s:02d}.{ms:02d}"


def analyze_timeframes(df, dt):
    """Find the best/worst sustained-error windows for every model in ``df``."""
    results = []

    # Identify models (columns ending in _X that are not 'Real').
    model_names = [c.replace('_X', '') for c in df.columns if c.endswith('_X') and 'Real' not in c]

    # Ground-truth 3D trajectory.
    real_traj = df[['Real_X', 'Real_Y', 'Real_Z']].values

    window_size = int(WINDOW_SECONDS / dt)

    for model in model_names:
        pred_cols = [f"{model}_X", f"{model}_Y", f"{model}_Z"]
        if not all(col in df.columns for col in pred_cols):
            continue

        pred_traj = df[pred_cols].values

        # 1. Instantaneous Euclidean error (frame by frame).
        instant_error = np.linalg.norm(real_traj - pred_traj, axis=1)

        # 2. Smooth with a centered rolling mean to find sustained moments.
        rolling_error = pd.Series(instant_error).rolling(window=window_size, center=True).mean()

        # Drop the NaN edges introduced by the window.
        valid_indices = rolling_error.dropna().index

        if len(valid_indices) == 0:
            continue

        # 3. Indices of best (min) and worst (max) performance.
        best_idx = rolling_error.idxmin()
        worst_idx = rolling_error.idxmax()

        min_err_val = rolling_error[best_idx]
        max_err_val = rolling_error[worst_idx]

        # 4. Convert to timeframes (window center + frame range).
        half_win = window_size // 2

        t_best_sec = best_idx * dt
        t_worst_sec = worst_idx * dt

        f_best_start = max(0, best_idx - half_win)
        f_best_end = min(len(df), best_idx + half_win)

        f_worst_start = max(0, worst_idx - half_win)
        f_worst_end = min(len(df), worst_idx + half_win)

        results.append({
            'Model': model,
            'Best_Error_mm': min_err_val,
            'Best_Time_Center': format_time(t_best_sec),
            'Best_Frames': f"{f_best_start}-{f_best_end}",
            'Worst_Error_mm': max_err_val,
            'Worst_Time_Center': format_time(t_worst_sec),
            'Worst_Frames': f"{f_worst_start}-{f_worst_end}"
        })

    return pd.DataFrame(results)


def main():
    print("--- CRITICAL MOMENTS ANALYSIS (Timeframes) ---")
    print(f"Analysis window: {WINDOW_SECONDS} seconds")

    all_results = []

    for video_id in EXPERT_VIDEOS:
        print(f"\nProcessing trial: {video_id}...")

        for arm in ARMS:
            csv_path = os.path.join(cfg.CSV_SPECIFIC_DIR, video_id, arm, 'trajectories.csv')

            if not os.path.exists(csv_path):
                continue

            df = pd.read_csv(csv_path)

            df_moments = analyze_timeframes(df, cfg.DT)

            if not df_moments.empty:
                df_moments['Video'] = video_id
                df_moments['Arm'] = arm
                all_results.append(df_moments)

                # Console preview.
                print(f"   Arm: {arm}")
                for _, row in df_moments.iterrows():
                    print(f"      [{row['Model']}]")
                    print(f"         BEST:  {row['Best_Time_Center']} (Err: {row['Best_Error_mm']:.4f} mm)")
                    print(f"         WORST: {row['Worst_Time_Center']} (Err: {row['Worst_Error_mm']:.4f} mm)")

    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)

        # Reorder columns for readability.
        cols = ['Video', 'Arm', 'Model', 'Best_Time_Center', 'Best_Error_mm', 'Worst_Time_Center', 'Worst_Error_mm', 'Best_Frames', 'Worst_Frames']
        final_df = final_df[cols]

        out_path = os.path.join(cfg.CSV_OUT_DIR, 'CRITICAL_MOMENTS_TIMEFRAMES.csv')
        final_df.to_csv(out_path, index=False)
        print(f"\nFull report saved to: {out_path}")
        print("Use 'Best_Time_Center' / 'Worst_Time_Center' to locate the moments in your videos.")


if __name__ == "__main__":
    main()
