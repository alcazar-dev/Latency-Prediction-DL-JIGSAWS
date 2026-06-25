"""
07_hyperparameter_report.py
===========================

Read back the best hyperparameters chosen during stage 2 and export them as a
single table.

For the deep models it re-opens the existing Keras Tuner projects (without
overwriting them) and reads the best trial; for the filters it loads the saved
``skopt`` parameter files. The hyper-model builders below MUST stay identical to
those in ``02_modeling_and_baselines.py`` so Keras Tuner can reload the projects.

Output
------
* ``csv_results/HYPERPARAMETERS_TABLE.csv``
"""

import os

import joblib
import keras_tuner as kt
import pandas as pd
from tensorflow.keras.layers import (LSTM, Conv1D, Dense, Dropout, Flatten, GRU)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

import config as cfg


# --- 1. REPLICATE THE HYPER-MODEL DEFINITIONS --------------------------------
# These must be IDENTICAL to the ones in 02_modeling_and_baselines.py so Keras
# Tuner can reload each project correctly.

def build_lstm_hypermodel(hp):
    """Tunable two-layer LSTM (mirror of stage 2)."""
    model = Sequential()
    hp_units_1 = hp.Int('units_layer_1', min_value=32, max_value=128, step=32)
    model.add(LSTM(units=hp_units_1, input_shape=cfg.INPUT_SHAPE, return_sequences=True))
    hp_dropout_1 = hp.Float('dropout_1', min_value=0.1, max_value=0.5, step=0.1)
    model.add(Dropout(rate=hp_dropout_1))
    hp_units_2 = hp.Int('units_layer_2', min_value=16, max_value=64, step=16)
    model.add(LSTM(units=hp_units_2))
    hp_dropout_2 = hp.Float('dropout_2', min_value=0.1, max_value=0.5, step=0.1)
    model.add(Dropout(rate=hp_dropout_2))
    model.add(Dense(cfg.N_TARGETS))
    hp_learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])
    model.compile(optimizer=Adam(learning_rate=hp_learning_rate), loss='mse')
    return model


def build_gru_hypermodel(hp):
    """Tunable two-layer GRU (mirror of stage 2)."""
    model = Sequential()
    hp_units_1 = hp.Int('units_layer_1', min_value=32, max_value=128, step=32)
    model.add(GRU(units=hp_units_1, input_shape=cfg.INPUT_SHAPE, return_sequences=True))
    hp_dropout_1 = hp.Float('dropout_1', min_value=0.1, max_value=0.5, step=0.1)
    model.add(Dropout(rate=hp_dropout_1))
    hp_units_2 = hp.Int('units_layer_2', min_value=16, max_value=64, step=16)
    model.add(GRU(units=hp_units_2))
    hp_dropout_2 = hp.Float('dropout_2', min_value=0.1, max_value=0.5, step=0.1)
    model.add(Dropout(rate=hp_dropout_2))
    model.add(Dense(cfg.N_TARGETS))
    hp_learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])
    model.compile(optimizer=Adam(learning_rate=hp_learning_rate), loss='mse')
    return model


def build_cnn_hypermodel(hp):
    """Tunable two-layer 1D-CNN (mirror of stage 2)."""
    model = Sequential()
    hp_filters_1 = hp.Int('filters_layer_1', min_value=32, max_value=128, step=32)
    model.add(Conv1D(filters=hp_filters_1, kernel_size=3, activation='relu', input_shape=cfg.INPUT_SHAPE))
    hp_filters_2 = hp.Int('filters_layer_2', min_value=16, max_value=64, step=16)
    model.add(Conv1D(filters=hp_filters_2, kernel_size=3, activation='relu'))
    model.add(Flatten())
    hp_dense_units = hp.Int('dense_units', min_value=32, max_value=100, step=16)
    model.add(Dense(units=hp_dense_units, activation='relu'))
    model.add(Dense(cfg.N_TARGETS))
    hp_learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])
    model.compile(optimizer=Adam(learning_rate=hp_learning_rate), loss='mse')
    return model


# --- 2. DATA EXTRACTION -------------------------------------------------------

def get_dl_best_params(task, model_name, build_fn):
    """Reload an existing tuner project and return its best hyperparameters."""
    try:
        tuner = kt.BayesianOptimization(
            build_fn,
            objective='val_loss',
            max_trials=cfg.DL_TUNER_TRIALS,
            directory=cfg.KERAS_TUNER_DIR,
            project_name=f'{model_name.lower()}_{task}',
            overwrite=False  # IMPORTANT: read-only, do not overwrite.
        )

        # Check that results exist.
        if not os.path.exists(os.path.join(cfg.KERAS_TUNER_DIR, f'{model_name.lower()}_{task}')):
            return "No Tuning Data"

        best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
        return best_hps.values  # Returns a dict.
    except Exception as e:
        return f"Error: {str(e)}"


def get_filter_best_params(task, filter_type):
    """Load the skopt ``.gz`` parameter file for a filter, if present."""
    filename = f'{filter_type.lower()}_best_params_{task}.gz'
    path = os.path.join(cfg.SKOPT_TUNER_DIR, filename)

    if os.path.exists(path):
        try:
            # skopt stores a list/tuple [q_var, r_noise].
            params = joblib.load(path)
            return {'Q_var': params[0], 'R_noise': params[1]}
        except Exception as e:
            return f"Read error: {e}"
    else:
        return "No Tuning Data"


def main():
    print("--- GENERATING BEST-HYPERPARAMETERS REPORT ---")

    all_records = []

    for task in cfg.TASKS:
        print(f"Processing task: {task}...")

        # 1. LSTM
        hps = get_dl_best_params(task, 'lstm', build_lstm_hypermodel)
        all_records.append({'Task': task, 'Model': 'LSTM', 'Hyperparameters': str(hps)})

        # 2. GRU
        hps = get_dl_best_params(task, 'gru', build_gru_hypermodel)
        all_records.append({'Task': task, 'Model': 'GRU', 'Hyperparameters': str(hps)})

        # 3. CNN
        hps = get_dl_best_params(task, 'cnn', build_cnn_hypermodel)
        all_records.append({'Task': task, 'Model': 'CNN', 'Hyperparameters': str(hps)})

        # 4. Kalman filter
        hps = get_filter_best_params(task, 'kf')
        all_records.append({'Task': task, 'Model': 'Kalman Filter', 'Hyperparameters': str(hps)})

        # 5. UKF
        hps = get_filter_best_params(task, 'ukf')
        all_records.append({'Task': task, 'Model': 'UKF', 'Hyperparameters': str(hps)})

    df = pd.DataFrame(all_records)

    # Pretty console formatting.
    pd.set_option('display.max_colwidth', None)
    pd.set_option('display.width', 1000)

    print("\n" + "=" * 80)
    print("SUMMARY OF OPTIMAL HYPERPARAMETERS")
    print("=" * 80)
    print(df)

    output_file = os.path.join(cfg.CSV_OUT_DIR, 'HYPERPARAMETERS_TABLE.csv')
    df.to_csv(output_file, index=False)
    print(f"\nTable saved successfully to: {output_file}")


if __name__ == "__main__":
    main()
