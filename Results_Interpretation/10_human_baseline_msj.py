"""
10_human_baseline_msj.py
========================

Compute the biological (human) Mean Squared Jerk baseline from expert trials.

For each task it identifies the expert trials (top quartile of skill score in
the ``meta_file``), scales their kinematics with the SAME per-task scaler used
by the models (so the jerk is comparable), extracts the target (PSM) positions
and computes the MSJ using the discrete third derivative. The averaged value is
the "human" smoothness reference used elsewhere (e.g. scripts 13/14).

Output
------
* ``csv_results/HUMAN_BASELINE_MSJ.csv``
"""

import os

import joblib
import numpy as np
import pandas as pd

import config as cfg


def calculate_msj(trajectory, dt):
    """Mean Squared Jerk via the discrete third derivative.

    Formula: Jerk = (p_t - 3 p_{t-1} + 3 p_{t-2} - p_{t-3}) / dt^3.
    Uses ``np.diff(..., n=3)`` along the time axis (rows), then averages the
    squared jerk over time and axes.
    """
    if len(trajectory) < 4:
        return 0.0

    # Third-order difference (== jerk * dt^3).
    diff_3 = np.diff(trajectory, n=3, axis=0)

    # Divide by dt^3 to recover the true jerk.
    jerk = diff_3 / (dt ** 3)

    # Square and average over time and the (x, y, z) axes.
    squared_jerk = jerk ** 2
    msj = np.mean(squared_jerk)
    return msj


def load_expert_files(task):
    """Return the kinematics file paths of the expert trials for ``task``.

    Experts are trials whose skill score is at or above the third quartile (Q3)
    of the task's score distribution.
    """
    meta_file = cfg.TASK_PATHS[task]['meta_file']
    kinematics_dir = cfg.TASK_PATHS[task]['kinematics_dir']

    # Load scores.
    try:
        # Assumed format: ID score ...
        meta_df = pd.read_csv(meta_file, sep=r'\s+', header=None, usecols=[0, 2], names=['id', 'score'])
        # Expert threshold (Q3).
        threshold = meta_df['score'].quantile(0.75)
        experts = meta_df[meta_df['score'] >= threshold]['id'].tolist()
        print(f"   [INFO] Task {task}: expert threshold (Q3) >= {threshold:.2f}. Experts found: {len(experts)}")
    except Exception as e:
        print(f"   [ERROR] Could not read meta_file for {task}: {e}")
        return []

    # Resolve the matching kinematics files.
    expert_files = []
    for video_id in experts:
        file_path = os.path.join(kinematics_dir, f"{video_id}.txt")
        if os.path.exists(file_path):
            expert_files.append(file_path)

    return expert_files


def main():
    print("--- BIOLOGICAL MSJ COMPUTATION (Human Baseline) ---")
    print(f"Sampling rate: {cfg.SAMPLING_RATE_HZ} Hz | dt: {cfg.DT:.4f} s")

    results = []

    for task in cfg.TASKS:
        print(f"\nProcessing task: {task}...")

        # 1. Load the scaler (CRITICAL).
        # We must use the SAME scaling as the models so the jerk is comparable.
        scaler_path = cfg.get_scaler_path(task)
        if not os.path.exists(scaler_path):
            print(f"   [SKIP] No scaler found for {task}. Run stage 01 first.")
            continue

        scaler = joblib.load(scaler_path)

        # 2. Get the list of EXPERT files.
        files = load_expert_files(task)
        if not files:
            continue

        msj_values = []

        for f in files:
            try:
                # Read raw kinematics.
                df = pd.read_csv(f, sep=r'\s+', header=None, engine='python')
                raw_data = df.iloc[:, cfg.FEATURE_COLUMNS_INDICES].values

                # Normalize into the model's latent space [0, 1].
                scaled_data = scaler.transform(raw_data)

                # Keep only the TARGET columns (PSM positions). We index with
                # TARGET_INDICES_IN_FEATURES because scaled_data only has features.
                target_data = scaled_data[:, cfg.TARGET_INDICES_IN_FEATURES]

                # MSJ for this trial.
                val = calculate_msj(target_data, cfg.DT)
                msj_values.append(val)

            except Exception as e:
                print(f"   Error processing {os.path.basename(f)}: {e}")

        if msj_values:
            mean_msj = np.mean(msj_values)
            std_msj = np.std(msj_values)
            print(f"   >>> MEAN MSJ (human baseline): {mean_msj:.4f} (+/- {std_msj:.4f})")
            results.append({'Task': task, 'Baseline_MSJ': mean_msj, 'Std': std_msj})
        else:
            print("   No values could be computed.")

    print("\n" + "=" * 50)
    print("FINAL SUMMARY (Human Baseline MSJ)")
    print("=" * 50)
    df_res = pd.DataFrame(results)
    print(df_res)

    df_res.to_csv(os.path.join(cfg.CSV_OUT_DIR, 'HUMAN_BASELINE_MSJ.csv'), index=False)


if __name__ == "__main__":
    main()
