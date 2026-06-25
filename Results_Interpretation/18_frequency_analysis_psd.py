"""
18_frequency_analysis_psd.py
============================

Spectral (Power Spectral Density) analysis of the predicted trajectories.

For each task it loads ``model_predictions_<task>.npz``, computes the PSD with
Welch's method (averaged over the 3 axes) for the human ground truth, the LSTM
and the CNN, and plots them on a semilog axis with a vertical marker at 3 Hz
(approximate tremor onset). It also exports the raw PSD curves to CSV.

Output
------
* ``plots/psd_analysis/PSD_<task>.png``
* ``csv_results/psd_spectral_data.csv``

NOTE
----
Like scripts 16 and 17, this reads its paths from ``config.py`` for portability.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

import config as cfg

# --- CONFIGURATION (sourced from config.py for portability) -------------------
BASE_DIR = cfg.OUTPUT_DIR
PLOT_DIR = os.path.join(BASE_DIR, "plots", "psd_analysis")
CSV_DIR = os.path.join(BASE_DIR, "csv_results")
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

TASKS = ['Suturing', 'Knot_Tying', 'Needle_Passing']
FS = 30.0  # Sampling frequency (30 Hz of the da Vinci).


def calculate_average_psd(trajectory, fs):
    """Compute the PSD averaged across the 3 axes (x, y, z).

    Returns:
        (freqs, psd_avg) with the frequency bins and the mean PSD.
    """
    psd_accum = None
    freqs = None

    # trajectory shape: (Samples, 3)
    for axis in range(3):
        signal = trajectory[:, axis]
        # nperseg=256 gives good resolution for short signals.
        f, Pxx = welch(signal, fs=fs, nperseg=256, scaling='density')

        if psd_accum is None:
            psd_accum = Pxx
            freqs = f
        else:
            psd_accum += Pxx

    psd_avg = psd_accum / 3.0
    return freqs, psd_avg


def run_psd_analysis():
    print("--- GENERATING FREQUENCY ANALYSIS (PSD + CSV) ---")

    all_psd_data = []

    for task in TASKS:
        print(f"Processing: {task}...")
        file_path = os.path.join(BASE_DIR, f"model_predictions_{task}.npz")

        if not os.path.exists(file_path):
            print(f"  [ERROR] Not found: {file_path}")
            continue

        data = np.load(file_path)
        y_true = data['y_test']

        preds_lstm = data['preds_lstm'] if 'preds_lstm' in data else None
        preds_cnn = data['preds_cnn'] if 'preds_cnn' in data else None

        if preds_lstm is None or preds_cnn is None:
            print("  Missing models in the file. Skipping.")
            continue

        # --- COMPUTE PSD ---
        f_human, p_human = calculate_average_psd(y_true, FS)
        f_lstm, p_lstm = calculate_average_psd(preds_lstm, FS)
        f_cnn, p_cnn = calculate_average_psd(preds_cnn, FS)

        # --- STORE CSV ROWS ---
        # The frequency bins are identical (same nperseg/fs), so one row per bin.
        for i in range(len(f_human)):
            all_psd_data.append({
                "Task": task,
                "Frequency_Hz": f_human[i],
                "PSD_Human": p_human[i],
                "PSD_LSTM": p_lstm[i],
                "PSD_CNN": p_cnn[i]
            })

        # --- PLOT ---
        plt.figure(figsize=(10, 6))
        plt.semilogy(f_human, p_human, label='Human (GT)', color='black', alpha=0.6, linewidth=2)
        plt.semilogy(f_cnn, p_cnn, label='CNN (1D)', color='red', linestyle='--', linewidth=1.5)
        plt.semilogy(f_lstm, p_lstm, label='LSTM', color='blue', linewidth=2)

        plt.title(f'Spectral analysis: {task}', fontsize=14)
        plt.xlabel('Frequency [Hz]', fontsize=12)
        plt.ylabel('Power spectral density [$m^2/Hz$]', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, which="both", ls="-", alpha=0.5)
        plt.axvline(x=3, color='gray', linestyle=':', label='Tremor onset')

        out_name = os.path.join(PLOT_DIR, f"PSD_{task}.png")
        plt.savefig(out_name, dpi=300)
        plt.close()
        print(f"  Plot saved to: {out_name}")

    # --- EXPORT CSV ---
    df = pd.DataFrame(all_psd_data)
    csv_path = os.path.join(CSV_DIR, "psd_spectral_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nRaw data saved to: {csv_path}")


if __name__ == "__main__":
    run_psd_analysis()
