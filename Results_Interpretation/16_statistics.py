"""
16_statistics.py
================

Significance testing on the per-sample prediction errors.

For each task it loads ``model_predictions_<task>.npz`` (from stage 02),
computes the per-sample MSE of each model, then runs:

* a Friedman test across all models (global difference), and
* pairwise Wilcoxon signed-rank tests of the champion (LSTM) against every
  other model.

Output
------
* ``csv_results/statistical_results_summary.csv``

NOTE
----
The original script hard-coded an absolute Windows output directory. For
portability this version reads the locations from ``config.py`` instead, so it
stays consistent with the rest of the pipeline. (It therefore requires
``config.py`` to be importable - see the README.)
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

import config as cfg

# --- PATH CONFIGURATION (sourced from config.py for portability) --------------
BASE_DIR = cfg.OUTPUT_DIR
OUTPUT_CSV_PATH = os.path.join(BASE_DIR, "csv_results", "statistical_results_summary.csv")

TASKS = ['Suturing', 'Knot_Tying', 'Needle_Passing']
MODELS_TO_COMPARE = ['preds_lstm', 'preds_cnn', 'preds_gru', 'preds_ar']


def run_statistical_tests():
    print("--- STARTING STATISTICAL ANALYSIS (generating CSV) ---")

    # Accumulate every result, then build the CSV.
    all_results_data = []

    for task in TASKS:
        print(f"\nPROCESSING TASK: {task}")
        file_path = os.path.join(BASE_DIR, f"model_predictions_{task}.npz")

        if not os.path.exists(file_path):
            print(f"[ERROR] Not found: {file_path}")
            continue

        try:
            data = np.load(file_path)
            y_true = data['y_test']
            model_errors = {}

            # Per-sample errors.
            for model_name in MODELS_TO_COMPARE:
                if model_name in data:
                    preds = data[model_name]
                    # Per-sample MSE.
                    mse_per_sample = np.mean((y_true - preds) ** 2, axis=1)
                    model_errors[model_name] = mse_per_sample

            # --- TEST 1: FRIEDMAN (global) ---
            if len(model_errors) >= 3:
                stat, p_global = friedmanchisquare(*model_errors.values())

                all_results_data.append({
                    "Task": task,
                    "Test_Type": "Friedman (Global)",
                    "Comparison": "All Models",
                    "P-Value": p_global,  # Store the exact float.
                    "Statistic": stat,
                    "Winner_or_Result": "Significant" if p_global < 0.05 else "No Diff"
                })
                print(f"> Friedman P-value: {p_global:.4e}")

            # --- TEST 2: WILCOXON (vs LSTM) ---
            champion = 'preds_lstm'
            if champion in model_errors:
                champion_err = model_errors[champion]

                for rival, rival_err in model_errors.items():
                    if rival == champion:
                        continue

                    # Two-sided test.
                    stat, p_val = wilcoxon(champion_err, rival_err, alternative='two-sided')

                    if p_val > 0.05:
                        winner = "Tie"
                    else:
                        if np.mean(champion_err) < np.mean(rival_err):
                            winner = f"{champion} Wins"
                        else:
                            winner = f"{rival} Wins"

                    all_results_data.append({
                        "Task": task,
                        "Test_Type": "Wilcoxon (Pairwise)",
                        "Comparison": f"{champion} vs {rival}",
                        "P-Value": p_val,
                        "Statistic": stat,
                        "Winner_or_Result": winner
                    })
                    print(f"> Wilcoxon {rival}: {winner} (p={p_val:.4e})")

        except Exception as e:
            print(f"Error in {task}: {e}")

    # --- SAVE FINAL CSV ---
    os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)

    df = pd.DataFrame(all_results_data)
    df = df[["Task", "Test_Type", "Comparison", "Winner_or_Result", "P-Value", "Statistic"]]

    df.to_csv(OUTPUT_CSV_PATH, index=False)
    print("\n" + "=" * 60)
    print(f"DONE! CSV file saved to:\n{OUTPUT_CSV_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    run_statistical_tests()
