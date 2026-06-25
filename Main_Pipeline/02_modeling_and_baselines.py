"""
02_modeling_and_baselines.py
============================

Stage 2 of the pipeline: tune, train and evaluate every predictor.

For each task this script:

1. Loads the windowed tensors produced by stage 1.
2. Tunes the classical filter baselines (Kalman, UKF) with Bayesian
   optimization (``skopt.gp_minimize``) on the validation split.
3. Tunes and trains the deep models (LSTM, GRU, CNN-1D) with Keras Tuner
   (Bayesian optimization), optionally followed by an expert fine-tuning phase
   at a reduced learning rate.
4. Adds an Auto-Regressive (AR) baseline.
5. Runs every model on the held-out test set and saves all predictions.

Outputs (per task)
------------------
* ``models/{lstm,gru,cnn_1d}_model_<task>.h5`` - trained deep models.
* ``skopt_tuner/{kf,ukf}_best_params_<task>.gz`` - best filter noise params.
* ``model_predictions_<task>.npz``             - y_test plus every model's preds.
"""

import os
from math import sqrt

import joblib
import keras_tuner as kt
import numpy as np
import tensorflow as tf  # noqa: F401  (imported for side effects / GPU setup)
from filterpy.common import Q_discrete_white_noise
from filterpy.kalman import (KalmanFilter, MerweScaledSigmaPoints,
                             UnscentedKalmanFilter)
from skopt import gp_minimize
from skopt.space import Real
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from statsmodels.tsa.ar_model import AutoReg
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (LSTM, Conv1D, Dense, Dropout, Flatten, GRU)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

import config as cfg


# --- 1. Hyper-model definitions (for Keras Tuner) -----------------------------

def build_lstm_hypermodel(hp):
    """Build a tunable two-layer LSTM regressor for Keras Tuner."""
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
    """Build a tunable two-layer GRU regressor for Keras Tuner."""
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
    """Build a tunable two-layer 1D-CNN regressor for Keras Tuner."""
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


# --- 2. Baseline filter models ------------------------------------------------

def run_kalman_filter_predictor(X_data, horizon_steps, q_var, r_noise):
    """Predict each target dimension ``horizon_steps`` ahead with a constant-
    velocity Kalman filter.

    A separate 1D constant-velocity KF tracks the last observed position of each
    target dimension; the state is then propagated ``horizon_steps`` into the
    future using the powered transition matrix.
    """
    observed_positions = X_data[:, -1, cfg.TARGET_INDICES_IN_FEATURES]
    n_samples, n_dims = observed_positions.shape
    predictions = np.zeros((n_samples, n_dims))
    for dim in range(n_dims):
        kf = KalmanFilter(dim_x=2, dim_z=1)
        kf.x = np.array([0., 0.]); kf.F = np.array([[1., cfg.DT], [0., 1.]]); kf.H = np.array([[1., 0.]])
        kf.R = np.eye(1) * r_noise; kf.Q = Q_discrete_white_noise(dim=2, dt=cfg.DT, var=q_var); kf.P = np.eye(2) * 1.
        dim_preds = []
        F_k = np.linalg.matrix_power(kf.F, horizon_steps)
        for i in range(n_samples):
            z = observed_positions[i, dim]
            kf.predict(); kf.update(z)
            x_predicted_future = F_k @ kf.x
            dim_preds.append(x_predicted_future[0])
        predictions[:, dim] = np.array(dim_preds)
    return predictions


def f_ca(x, dt):
    """Constant-acceleration state transition for the UKF."""
    F = np.array([[1, dt, 0.5 * dt ** 2], [0, 1, dt], [0, 0, 1]])
    return F @ x


def h_ca(x):
    """Measurement function for the UKF (observe position only)."""
    return np.array([x[0]])


def run_ukf_predictor(X_data, horizon_steps, q_var, r_noise):
    """Predict each target dimension ``horizon_steps`` ahead with a constant-
    acceleration Unscented Kalman Filter."""
    observed_positions = X_data[:, -1, cfg.TARGET_INDICES_IN_FEATURES]
    n_samples, n_dims = observed_positions.shape
    predictions = np.zeros((n_samples, n_dims))
    points = MerweScaledSigmaPoints(n=3, alpha=cfg.UKF_ALPHA, beta=cfg.UKF_BETA, kappa=cfg.UKF_KAPPA)
    for dim in range(n_dims):
        ukf = UnscentedKalmanFilter(dim_x=3, dim_z=1, dt=cfg.DT, hx=h_ca, fx=f_ca, points=points)
        ukf.x = np.array([0., 0., 0.]); ukf.R = np.eye(1) * r_noise; ukf.Q = Q_discrete_white_noise(dim=3, dt=cfg.DT, var=q_var); ukf.P = np.eye(3) * 1.
        dim_preds = []
        F_k = np.linalg.matrix_power(np.array([[1, cfg.DT, 0.5 * cfg.DT ** 2], [0, 1, cfg.DT], [0, 0, 1]]), horizon_steps)
        for i in range(n_samples):
            z = observed_positions[i, dim]
            ukf.predict(); ukf.update(z)
            x_predicted_future = F_k @ ukf.x
            dim_preds.append(x_predicted_future[0])
        predictions[:, dim] = np.array(dim_preds)
    return predictions


# --- 3. Filter-tuning objective functions -------------------------------------
search_space_filters = [
    Real(cfg.FILTER_Q_SPACE[0], cfg.FILTER_Q_SPACE[1], cfg.FILTER_Q_SPACE[2], name='q_var'),
    Real(cfg.FILTER_R_SPACE[0], cfg.FILTER_R_SPACE[1], cfg.FILTER_R_SPACE[2], name='r_noise')
]
# Globals injected by main() so the skopt objective functions can see the
# validation split without changing skopt's calling convention.
_X_val_global = None
_y_val_global = None


def objective_function_kf(params):
    """skopt objective: validation RMSE of the KF for given (q_var, r_noise)."""
    q_var, r_noise = params[0], params[1]
    preds = run_kalman_filter_predictor(_X_val_global, cfg.PREDICTION_STEPS, q_var, r_noise)
    return sqrt(mean_squared_error(_y_val_global, preds))


def objective_function_ukf(params):
    """skopt objective: validation RMSE of the UKF for given (q_var, r_noise)."""
    q_var, r_noise = params[0], params[1]
    preds = run_ukf_predictor(_X_val_global, cfg.PREDICTION_STEPS, q_var, r_noise)
    return sqrt(mean_squared_error(_y_val_global, preds))


# --- 4. Auto-Regressive (AR) baseline -----------------------------------------

def run_autoregression_model(X_train_data, X_test_data, lookback, horizon_steps):
    """Fit a per-dimension AR model on the training positions and forecast the
    test positions ``horizon_steps`` ahead."""
    print("\n--- Evaluating: Auto-Regression (AR) ---")
    train_positions = X_train_data[:, -1, cfg.TARGET_INDICES_IN_FEATURES]
    test_positions = X_test_data[:, -1, cfg.TARGET_INDICES_IN_FEATURES]
    n_samples_test, n_dims = test_positions.shape
    predictions = np.zeros((n_samples_test, n_dims))
    for dim in range(n_dims):
        print(f"  Training AR for dimension {dim + 1}/{n_dims}...")
        ar_model = AutoReg(train_positions[:, dim], lags=lookback)
        ar_fit = ar_model.fit()
        dim_preds = []
        for i in range(n_samples_test):
            history = X_test_data[i, :, dim]
            pred = ar_fit.predict(start=len(history), end=len(history) + horizon_steps - 1)
            dim_preds.append(pred[-1])
        predictions[:, dim] = np.array(dim_preds)
    return predictions


# --- 5. Main routine (training + fine-tuning) ---------------------------------

def main():
    print(f"--- RUNNING SCRIPT: 02_modeling_and_baselines ---")

    global _X_val_global, _y_val_global
    callbacks_dl = [EarlyStopping(monitor='val_loss', patience=cfg.PATIENCE)]

    for task in cfg.TASKS:
        print(f"\n--- Processing task: {task} ---")

        # 1. Load the PRE-TRAINING data (all subjects).
        data_path = cfg.get_processed_data_path(task)
        try:
            data = np.load(data_path)
            X_train, y_train = data['X_train'], data['y_train']
            X_test, y_test = data['X_test'], data['y_test']
        except FileNotFoundError:
            print(f"Error: {data_path} not found. Run 01_preprocessing first.")
            continue

        if len(X_train) == 0 or len(X_test) == 0:
            print(f"Warning: no train/test data for {task}. Skipping.")
            continue

        X_train_main, X_val, y_train_main, y_val = train_test_split(
            X_train, y_train, test_size=cfg.VALIDATION_SIZE, shuffle=False
        )
        _X_val_global = X_val
        _y_val_global = y_val
        predictions = {}

        # 2. Load the FINE-TUNING data (experts only), if enabled.
        X_train_finetune, y_train_finetune = None, None
        if cfg.USE_FINE_TUNING:
            try:
                finetune_data_path = cfg.get_processed_data_path(task, finetune=True)
                data_finetune = np.load(finetune_data_path)
                X_train_finetune = data_finetune['X_train_finetune']
                y_train_finetune = data_finetune['y_train_finetune']
                if len(X_train_finetune) > 0:
                    print(f"Fine-tuning data loaded: {X_train_finetune.shape}")
                else:
                    print("Warning: fine-tuning file is empty. Disabling fine-tuning.")
                    cfg.USE_FINE_TUNING = False
            except FileNotFoundError:
                print(f"Warning: {finetune_data_path} not found. Disabling fine-tuning for {task}.")
                cfg.USE_FINE_TUNING = False

        # --- 3. Tune the filters (on the 'All data' validation split) ---
        print(f"\nTuning KF for {task} (using 'All data')...")
        result_kf = gp_minimize(
            func=objective_function_kf,
            dimensions=search_space_filters,
            n_calls=cfg.FILTER_TUNER_TRIALS,
            n_initial_points=cfg.FILTER_TUNER_N_INITIAL_POINTS,
            random_state=42, n_jobs=-1
        )
        best_q_kf, best_r_kf = result_kf.x
        print(f"Best KF HPs: Q_var={best_q_kf:.6f}, R_noise={best_r_kf:.6f} (RMSE: {result_kf.fun:.6f})")
        joblib.dump(result_kf.x, os.path.join(cfg.SKOPT_TUNER_DIR, f'kf_best_params_{task}.gz'))

        print(f"\nTuning UKF for {task} (using 'All data')...")
        result_ukf = gp_minimize(
            func=objective_function_ukf,
            dimensions=search_space_filters,
            n_calls=cfg.FILTER_TUNER_TRIALS,
            n_initial_points=cfg.FILTER_TUNER_N_INITIAL_POINTS,
            random_state=42, n_jobs=-1
        )
        best_q_ukf, best_r_ukf = result_ukf.x
        print(f"Best UKF HPs: Q_var={best_q_ukf:.6f}, R_noise={best_r_ukf:.6f} (RMSE: {result_ukf.fun:.6f})")
        joblib.dump(result_ukf.x, os.path.join(cfg.SKOPT_TUNER_DIR, f'ukf_best_params_{task}.gz'))

        # --- 4. Tune and train the deep models ---
        # 4.1 LSTM
        print(f"\nTuning LSTM for {task} (using 'All data')...")
        tuner_lstm = kt.BayesianOptimization(
            build_lstm_hypermodel, objective='val_loss', max_trials=cfg.DL_TUNER_TRIALS,
            directory=cfg.KERAS_TUNER_DIR, project_name=f'lstm_{task}', overwrite=True
        )
        tuner_lstm.search(X_train_main, y_train_main, epochs=cfg.EPOCHS_TUNING, validation_data=(X_val, y_val), callbacks=callbacks_dl, verbose=1)

        best_hps_lstm = tuner_lstm.get_best_hyperparameters(num_trials=1)[0]
        print(f"Best LSTM HPs: {best_hps_lstm.values}")

        print("--- Phase 1: pre-training the final LSTM ('All data')... ---")
        model_lstm = tuner_lstm.hypermodel.build(best_hps_lstm)
        model_lstm.fit(X_train, y_train, epochs=cfg.EPOCHS_FINAL, validation_split=0.2, callbacks=callbacks_dl, verbose=0)

        if cfg.USE_FINE_TUNING and X_train_finetune is not None:
            print("--- Phase 2: fine-tuning the final LSTM ('Experts')... ---")
            # Lower the learning rate for fine-tuning.
            old_lr = best_hps_lstm.get('learning_rate')
            new_lr = old_lr * cfg.FINE_TUNING_LEARNING_RATE_MULTIPLIER
            model_lstm.optimizer.learning_rate.assign(new_lr)
            print(f"  Learning rate reduced from {old_lr} to {new_lr}")

            model_lstm.fit(X_train_finetune, y_train_finetune, epochs=cfg.EPOCHS_FINETUNE, validation_split=0.2, callbacks=callbacks_dl, verbose=0)

        model_lstm.save(os.path.join(cfg.MODEL_DIR, f'lstm_model_{task}.h5'))
        print("Final LSTM model saved.")

        # 4.2 GRU
        print(f"\nTuning GRU for {task} (using 'All data')...")
        tuner_gru = kt.BayesianOptimization(
            build_gru_hypermodel, objective='val_loss', max_trials=cfg.DL_TUNER_TRIALS,
            directory=cfg.KERAS_TUNER_DIR, project_name=f'gru_{task}', overwrite=True
        )
        tuner_gru.search(X_train_main, y_train_main, epochs=cfg.EPOCHS_TUNING, validation_data=(X_val, y_val), callbacks=callbacks_dl, verbose=1)

        best_hps_gru = tuner_gru.get_best_hyperparameters(num_trials=1)[0]
        print(f"Best GRU HPs: {best_hps_gru.values}")

        print("--- Phase 1: pre-training the final GRU ('All data')... ---")
        model_gru = tuner_gru.hypermodel.build(best_hps_gru)
        model_gru.fit(X_train, y_train, epochs=cfg.EPOCHS_FINAL, validation_split=0.2, callbacks=callbacks_dl, verbose=0)

        if cfg.USE_FINE_TUNING and X_train_finetune is not None:
            print("--- Phase 2: fine-tuning the final GRU ('Experts')... ---")
            old_lr = best_hps_gru.get('learning_rate')
            new_lr = old_lr * cfg.FINE_TUNING_LEARNING_RATE_MULTIPLIER
            model_gru.optimizer.learning_rate.assign(new_lr)
            print(f"  Learning rate reduced from {old_lr} to {new_lr}")
            model_gru.fit(X_train_finetune, y_train_finetune, epochs=cfg.EPOCHS_FINETUNE, validation_split=0.2, callbacks=callbacks_dl, verbose=0)

        model_gru.save(os.path.join(cfg.MODEL_DIR, f'gru_model_{task}.h5'))
        print("Final GRU model saved.")

        # 4.3 CNN
        print(f"\nTuning CNN for {task} (using 'All data')...")
        tuner_cnn = kt.BayesianOptimization(
            build_cnn_hypermodel, objective='val_loss', max_trials=cfg.DL_TUNER_TRIALS,
            directory=cfg.KERAS_TUNER_DIR, project_name=f'cnn_{task}', overwrite=True
        )
        tuner_cnn.search(X_train_main, y_train_main, epochs=cfg.EPOCHS_TUNING, validation_data=(X_val, y_val), callbacks=callbacks_dl, verbose=1)

        best_hps_cnn = tuner_cnn.get_best_hyperparameters(num_trials=1)[0]
        print(f"Best CNN HPs: {best_hps_cnn.values}")

        print("--- Phase 1: pre-training the final CNN ('All data')... ---")
        model_cnn = tuner_cnn.hypermodel.build(best_hps_cnn)
        model_cnn.fit(X_train, y_train, epochs=cfg.EPOCHS_FINAL, validation_split=0.2, callbacks=callbacks_dl, verbose=0)

        if cfg.USE_FINE_TUNING and X_train_finetune is not None:
            print("--- Phase 2: fine-tuning the final CNN ('Experts')... ---")
            old_lr = best_hps_cnn.get('learning_rate')
            new_lr = old_lr * cfg.FINE_TUNING_LEARNING_RATE_MULTIPLIER
            model_cnn.optimizer.learning_rate.assign(new_lr)
            print(f"  Learning rate reduced from {old_lr} to {new_lr}")
            model_cnn.fit(X_train_finetune, y_train_finetune, epochs=cfg.EPOCHS_FINETUNE, validation_split=0.2, callbacks=callbacks_dl, verbose=0)

        model_cnn.save(os.path.join(cfg.MODEL_DIR, f'cnn_1d_model_{task}.h5'))
        print("Final 1D-CNN model saved.")

        # --- 5. Final run on the test set (using the 'All data' models) ---
        print("\nRunning final predictions on the test set...")
        predictions['preds_lstm'] = model_lstm.predict(X_test)
        predictions['preds_gru'] = model_gru.predict(X_test)
        predictions['preds_cnn'] = model_cnn.predict(X_test)

        predictions['preds_kalman'] = run_kalman_filter_predictor(X_test, cfg.PREDICTION_STEPS, q_var=best_q_kf, r_noise=best_r_kf)
        predictions['preds_ukf'] = run_ukf_predictor(X_test, cfg.PREDICTION_STEPS, q_var=best_q_ukf, r_noise=best_r_ukf)
        predictions['preds_ar'] = run_autoregression_model(X_train_main, X_test, cfg.LOOKBACK_STEPS, cfg.PREDICTION_STEPS)

        # 6. Save every prediction together with the ground truth.
        results_path = cfg.get_results_path(task)
        np.savez_compressed(
            results_path,
            y_test=y_test,
            **predictions
        )
        print(f"\nAll predictions for {task} saved to {results_path}")

    print(f"\n--- 02_modeling_and_baselines COMPLETE (tasks: {cfg.TASKS}) ---")


if __name__ == "__main__":
    main()
