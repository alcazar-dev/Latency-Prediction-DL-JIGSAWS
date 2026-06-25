"""
03_evaluation_and_results.py
============================

Stage 3 of the pipeline: turn the saved predictions into metrics and figures.

For each task it:

1. Loads the scaler and the saved predictions, and inverse-transforms both the
   ground truth and every model's predictions back to physical units.
2. Derives the LSTM-KF hybrid by passing the best deep model's output through a
   light constant-velocity Kalman smoother.
3. Splits the results per robot arm (Right_PSM1 / Left_PSM2) and, for each arm,
   computes RMSE, MAE and Mean Squared Jerk (MSJ), ranks the models, draws 2D
   and 3D trajectory comparisons, and writes the raw predictions and a metrics
   summary to CSV.

Outputs (per task / arm)
------------------------
* ``plots/<task>/<arm>/2D_Comparison_{X,Y,Z}.png`` and ``3D_Trajectory_All.png``
* ``csv_results/<task>/<arm>/Predictions_<task>_<arm>.csv``
* ``csv_results/<task>/<arm>/Metrics_Summary_<task>_<arm>.csv``
"""

import os

import joblib
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from filterpy.common import Q_discrete_white_noise
from filterpy.kalman import KalmanFilter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)
from sklearn.metrics import mean_absolute_error, mean_squared_error

import config as cfg


def inverse_transform_predictions(scaled_data, scaler):
    """Map scaled target predictions back to physical units.

    The scaler was fit on all ``N_FEATURES`` columns, so we embed the target
    columns into a zero matrix of the right width, inverse-transform, and slice
    the target columns back out.
    """
    n_samples = len(scaled_data)
    temp_array = np.zeros((n_samples, cfg.N_FEATURES))

    temp_array[:, cfg.TARGET_INDICES_IN_FEATURES] = scaled_data

    inversed_array = scaler.inverse_transform(temp_array)

    return inversed_array[:, cfg.TARGET_INDICES_IN_FEATURES]


def run_lstm_kf_hybrid(lstm_predictions_inv):
    """Smooth a deep model's (physical-unit) predictions with a constant-
    velocity Kalman filter to produce the LSTM-KF hybrid output."""
    print("--- Generating: LSTM-KF hybrid model ---")
    n_samples, n_dims = lstm_predictions_inv.shape
    kf_predictions = np.zeros((n_samples, n_dims))
    for dim in range(n_dims):
        kf = KalmanFilter(dim_x=2, dim_z=1)
        kf.x = np.array([lstm_predictions_inv[0, dim], 0.])
        kf.F = np.array([[1., cfg.DT], [0., 1.]])
        kf.H = np.array([[1., 0.]])
        kf.R = np.eye(1) * cfg.HYBRID_KF_R_NOISE
        kf.Q = Q_discrete_white_noise(dim=2, dt=cfg.DT, var=cfg.HYBRID_KF_Q_VAR)
        kf.P = np.eye(2) * 1.
        dim_preds = []
        for i in range(n_samples):
            z = lstm_predictions_inv[i, dim]
            kf.predict(); kf.update(z)
            dim_preds.append(kf.x[0])
        kf_predictions[:, dim] = np.array(dim_preds)
    return kf_predictions


def calculate_mean_squared_jerk(trajectory, dt):
    """Compute the Mean Squared Jerk (motion-smoothness proxy) of a trajectory.

    Jerk is the third time derivative of position; the MSJ averages its squared
    magnitude over time and axes. Lower is smoother.
    """
    if len(trajectory) < 4:
        return 0
    velocity = np.diff(trajectory, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    jerk = np.diff(acceleration, axis=0) / dt
    msj_per_axis = np.mean(jerk ** 2, axis=0)
    return np.mean(msj_per_axis)


def plot_trajectory_comparison_2d(y_true, predictions_dict, dim, title, filename):
    """Plot one position axis over time: ground truth vs. every model."""
    dim_names = ['Position X', 'Position Y', 'Position Z']
    start = 100; end = 300
    plt.figure(figsize=(15, 7))
    plt.plot(y_true[start:end, dim], label='Ground Truth', color='black', linewidth=2.5, linestyle='--')
    for name, preds in predictions_dict.items():
        plt.plot(preds[start:end, dim], label=name, alpha=0.8, linewidth=1.5)
    plt.title(f'{title} ({dim_names[dim]})'); plt.xlabel('Time step'); plt.ylabel('Position')
    plt.legend(loc='upper right'); plt.grid(True, linestyle=':')
    plt.savefig(filename); print(f"2D plot saved to: {filename}"); plt.close()


def plot_trajectory_3d_all_models(y_true, predictions_dict, title, filename):
    """Plot the 3D trajectory: ground truth vs. every model."""
    start = 100; end = 300
    fig = plt.figure(figsize=(12, 10)); ax = fig.add_subplot(111, projection='3d')
    ax.plot(y_true[start:end, 0], y_true[start:end, 1], y_true[start:end, 2],
            label='Ground Truth', color='black', linewidth=2.5, linestyle='--')
    for name, preds in predictions_dict.items():
        ax.plot(preds[start:end, 0], preds[start:end, 1], preds[start:end, 2],
                label=name, alpha=0.7, linewidth=1)
    ax.set_title(title); ax.set_xlabel('Position X'); ax.set_ylabel('Position Y'); ax.set_zlabel('Position Z')
    ax.legend(loc='upper right', prop={'size': 8})
    plt.savefig(filename); print(f"3D plot (all models) saved to: {filename}"); plt.close()


def animate_trajectory_3d(y_true, predictions_dict, title, filename):
    """Render a rotating 3D trajectory comparison as an animated GIF."""
    print(f"\nGenerating 3D animation for {title}...")
    start = 100; end = 300
    fig = plt.figure(figsize=(12, 10)); ax = fig.add_subplot(111, projection='3d')
    ax.plot(y_true[start:end, 0], y_true[start:end, 1], y_true[start:end, 2],
            label='Ground Truth', color='black', linewidth=2.5, linestyle='--')
    for name, preds in predictions_dict.items():
        ax.plot(preds[start:end, 0], preds[start:end, 1], preds[start:end, 2],
                label=name, alpha=0.7, linewidth=1)
    ax.set_title(title); ax.set_xlabel('Position X'); ax.set_ylabel('Position Y'); ax.set_zlabel('Position Z')
    ax.legend(loc='upper right', prop={'size': 8})

    def animate(i):
        ax.view_init(elev=20, azim=i * 2)
        return fig,

    ani = animation.FuncAnimation(fig, animate, frames=180, interval=50, blit=True)
    try:
        ani.save(filename, writer='pillow', fps=15)
        print(f"3D animation (GIF) saved to: {filename}")
    except Exception as e:
        print(f"Error saving GIF: {e}. Make sure 'pillow' is installed (pip install pillow)")
    plt.close()


def main():
    print(f"--- RUNNING SCRIPT: 03_evaluation_and_results (ORGANIZED MODE) ---")

    for task in cfg.TASKS:
        print(f"\n=== Processing task: {task} ===")
        scaler_path = cfg.get_scaler_path(task)
        results_path = cfg.get_results_path(task)

        try:
            scaler = joblib.load(scaler_path)
            results = np.load(results_path)
        except FileNotFoundError:
            continue

        # 1. Inverse-transform the WHOLE set back to physical units.
        y_test_scaled = results['y_test']
        y_test_inv_full = inverse_transform_predictions(y_test_scaled, scaler)

        predictions_inv_full = {}
        for name, preds_scaled in results.items():
            if name == 'y_test':
                continue
            clean_name = name.replace('preds_', '').replace('_', ' ').upper()

            if clean_name == 'AR':
                clean_name = 'AR_Model (MA)'  # Cosmetic renaming.
            if clean_name == 'UKF':
                clean_name = 'UKF_Baseline'

            predictions_inv_full[clean_name] = inverse_transform_predictions(preds_scaled, scaler)

        # Note: the hybrid is built on top of the best deep model (CNN here).
        predictions_inv_full['LSTM-KF_Hybrid'] = run_lstm_kf_hybrid(predictions_inv_full['CNN'])

        for arm_name, arm_info in cfg.ARM_MAPPING.items():
            arm_indices = arm_info['indices']

            # Skip arms with no data (e.g. if you trained a single arm).
            if max(arm_indices) >= y_test_inv_full.shape[1]:
                print(f"Skipping {arm_name}: indices out of range (single-arm training?)")
                continue

            print(f"\n   >>> Generating results for: {arm_name} <<<")

            # A. Create per-arm output folders.
            path_plots_arm = os.path.join(cfg.PLOT_DIR, task, arm_name)
            path_csv_arm = os.path.join(cfg.CSV_OUT_DIR, task, arm_name)
            os.makedirs(path_plots_arm, exist_ok=True)
            os.makedirs(path_csv_arm, exist_ok=True)

            # B. Slice out this arm's data only.
            y_true_arm = y_test_inv_full[:, arm_indices]
            preds_arm = {k: v[:, arm_indices] for k, v in predictions_inv_full.items()}

            # C. Compute metrics (this arm only).
            print("-" * 70)
            print(f"{'Model (' + arm_name + ')':<25} | {'RMSE':<10} | {'MAE':<10} | {'MSJ':<12}")
            print("-" * 70)

            msj_real = calculate_mean_squared_jerk(y_true_arm, cfg.DT)
            print(f"{'GROUND TRUTH':<25} | {'N/A':<10} | {'N/A':<10} | {msj_real:<12.4f}")

            # Rank models by RMSE for this arm.
            sorted_models = sorted(preds_arm.items(), key=lambda i: np.sqrt(mean_squared_error(y_true_arm, i[1])))

            row_data_csv = []  # Collect a metrics summary.

            for name, p_data in sorted_models:
                rmse = np.sqrt(mean_squared_error(y_true_arm, p_data))
                mae = mean_absolute_error(y_true_arm, p_data)
                msj = calculate_mean_squared_jerk(p_data, cfg.DT)
                print(f"{name:<25} | {rmse:<10.4f} | {mae:<10.4f} | {msj:<12.4f}")
                row_data_csv.append({'Model': name, 'RMSE': rmse, 'MAE': mae, 'MSJ': msj})

            # D. Generate plots (saved in the arm folder).
            print(f"      Generating plots in: {path_plots_arm}...")

            # 2D plots per local axis (X, Y, Z of this arm).
            dims_labels = ['X', 'Y', 'Z']
            for local_dim in range(3):
                title = f'{task} - {arm_name} - Axis {dims_labels[local_dim]}'
                fname = os.path.join(path_plots_arm, f'2D_Comparison_{dims_labels[local_dim]}.png')
                plot_trajectory_comparison_2d(y_true_arm, preds_arm, local_dim, title, fname)

            # 3D plot.
            fname_3d = os.path.join(path_plots_arm, f'3D_Trajectory_All.png')
            plot_trajectory_3d_all_models(y_true_arm, preds_arm, f'{task} - {arm_name} (3D)', fname_3d)

            # E. Save CSVs (raw predictions for this arm only).
            df_arm = pd.DataFrame(y_true_arm, columns=['Real_X', 'Real_Y', 'Real_Z'])

            for name, p_data in preds_arm.items():
                suffix = name.replace(' ', '_')
                cols = [f'{suffix}_X', f'{suffix}_Y', f'{suffix}_Z']
                df_temp = pd.DataFrame(p_data, columns=cols)
                df_arm = pd.concat([df_arm, df_temp], axis=1)

            csv_file = os.path.join(path_csv_arm, f'Predictions_{task}_{arm_name}.csv')
            df_arm.to_csv(csv_file, index=False)
            print(f"      CSV saved: {csv_file}")

            # Save the metrics table.
            pd.DataFrame(row_data_csv).to_csv(os.path.join(path_csv_arm, f'Metrics_Summary_{task}_{arm_name}.csv'), index=False)

    print(f"\n--- PROCESS FINISHED ---")


if __name__ == "__main__":
    main()
