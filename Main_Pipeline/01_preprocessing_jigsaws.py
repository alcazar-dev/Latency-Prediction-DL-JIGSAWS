"""
01_preprocessing_jigsaws.py
===========================

Stage 1 of the pipeline: turn the raw JIGSAWS kinematics into windowed tensors.

For every task it:

1. Loads the per-trial kinematics and the skill scores from the ``meta_file``.
2. Splits the trials by *subject* (Leave-Subject-Out): the test subjects never
   appear in training, which prevents optimistic leakage between trials of the
   same surgeon.
3. Fits a ``MinMaxScaler`` on the training features only and saves it.
4. Builds sliding-window ``(X, y)`` tensors that map a ``LOOKBACK_STEPS`` history
   to the system state ``PREDICTION_STEPS`` frames into the future.
5. Saves the train/test tensors, plus an optional experts-only set used for the
   fine-tuning stage.

Outputs (per task)
------------------
* ``data/scaler_<task>.gz``                     - fitted MinMaxScaler.
* ``data/processed_data_<task>.npz``            - X_train, y_train, X_test, y_test.
* ``data/processed_data_finetune_<task>.npz``   - experts-only tensors (optional).
"""

import glob
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config as cfg


def load_data_structure(kinematics_dir, meta_file_path, task_name):
    """Load every trial of a task together with its skill metadata.

    Args:
        kinematics_dir: Folder containing the ``<task>_*.txt`` kinematics files.
        meta_file_path: Path to the whitespace-separated ``meta_file`` of scores.
        task_name: Task name used to glob the kinematics files.

    Returns:
        A list of dicts, one per trial, with keys ``id``, ``subject``,
        ``is_expert`` and ``df`` (the raw kinematics as a DataFrame).
    """
    print(f"   -> Loading metadata from: {meta_file_path}")

    # 1. Load the meta_file (skill scores).
    score_dict = {}
    try:
        meta_df = pd.read_csv(
            meta_file_path,
            sep=r'\s+',
            header=None,
            usecols=[cfg.META_FILE_ID_COLUMN, cfg.META_FILE_SCORE_COLUMN],
            names=['id', 'score']
        )
        meta_df['score'] = pd.to_numeric(meta_df['score'], errors='coerce')
        score_dict = meta_df.set_index('id')['score'].to_dict()
    except Exception as e:
        print(f"      [WARN] Could not load meta_file: {e}. Assuming NO experts.")
        cfg.USE_FINE_TUNING = False

    # 2. List the kinematics files.
    search_path = os.path.join(kinematics_dir, f"{task_name}_*.txt")
    all_files = glob.glob(search_path)
    all_files.sort()

    if not all_files:
        raise ValueError(f"No files found at: {search_path}")

    structured_data = []

    for f in all_files:
        try:
            # ID example: 'Suturing_G002'
            file_id = os.path.basename(f).replace('.txt', '')
            parts = file_id.split('_')

            # The subject is encoded as the first letter of the trial suffix
            # (e.g. 'G002' -> subject 'G').
            if len(parts) >= 2:
                subject_id = parts[-1][0]
            else:
                subject_id = 'Unknown'

            # Read the kinematics file (whitespace separated, no header).
            df = pd.read_csv(f, sep=r'\s+', header=None, engine='python')

            # Optional debug truncation.
            if cfg.DEBUG_MODE and cfg.DEBUG_DATA_LIMIT:
                df = df.iloc[:cfg.DEBUG_DATA_LIMIT]

            # Flag experts using the score threshold.
            is_expert = False
            if file_id in score_dict:
                if score_dict[file_id] >= cfg.FINE_TUNING_SCORE_THRESHOLD:
                    is_expert = True

            structured_data.append({
                'id': file_id,
                'subject': subject_id,
                'is_expert': is_expert,
                'df': df
            })

        except Exception as e:
            print(f"      Error reading {f}: {e}")

    print(f"   -> Files loaded: {len(structured_data)}")
    return structured_data


def create_windowed_sequences(data, lookback, horizon, target_indices):
    """Build sliding-window samples from a single (already scaled) trial.

    Each input ``X[i]`` is a ``lookback``-frame window of all features, and each
    label ``y[i]`` is the target vector ``horizon`` frames after the window ends.

    Args:
        data: 2D array of shape (T, N_FEATURES) for one trial.
        lookback: Number of history frames per window.
        horizon: Prediction horizon in frames.
        target_indices: Column indices (within the feature vector) of the targets.

    Returns:
        Tuple ``(X, y)`` of arrays. Empty arrays if the trial is too short.
    """
    if len(data) <= (lookback + horizon):
        return np.array([]), np.array([])

    X, y = [], []
    target_data = data[:, target_indices]

    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i:(i + lookback), :])
        y.append(target_data[i + lookback + horizon - 1, :])

    return np.array(X), np.array(y)


def process_video_batch(data_list, scaler):
    """Scale and window a list of trials, then concatenate them.

    Args:
        data_list: List of trial dicts (see :func:`load_data_structure`).
        scaler: An already-fitted scaler used to transform the features.

    Returns:
        Tuple ``(X, y)`` with all trials stacked along axis 0.
    """
    X_list, y_list = [], []

    for item in data_list:
        df = item['df']

        # 1. Extract the feature columns.
        raw_values = df.iloc[:, cfg.FEATURE_COLUMNS_INDICES].values

        # 2. Transform with the already-fitted scaler.
        scaled_values = scaler.transform(raw_values)

        # 3. Window the scaled trial.
        X_vid, y_vid = create_windowed_sequences(
            scaled_values,
            cfg.LOOKBACK_STEPS,
            cfg.PREDICTION_STEPS,
            cfg.TARGET_INDICES_IN_FEATURES
        )

        if len(X_vid) > 0:
            X_list.append(X_vid)
            y_list.append(y_vid)

    if not X_list:
        return np.array([]), np.array([])

    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)


def main():
    print(f"--- 01_preprocessing (Leave-One-Subject-Out & windowing) ---")

    for task in cfg.TASKS:
        print(f"\n=== Processing task: {task} ===")

        try:
            # 1. Load the data structure (trials not yet concatenated).
            data_struct = load_data_structure(
                cfg.TASK_PATHS[task]['kinematics_dir'],
                cfg.TASK_PATHS[task]['meta_file'],
                task
            )
        except ValueError as e:
            print(e)
            continue

        # 2. SPLIT BY SUBJECT (Leave-Subject-Out strategy).
        all_subjects = sorted(list(set([d['subject'] for d in data_struct])))
        print(f"   -> Subjects found: {all_subjects}")

        # 80% train / 20% test, split on subjects.
        split_idx = int(len(all_subjects) * (1 - cfg.TEST_SIZE))
        train_subjects = all_subjects[:split_idx]
        test_subjects = all_subjects[split_idx:]

        print(f"   -> Train subjects: {train_subjects}")
        print(f"   -> Test subjects:  {test_subjects}")

        train_list = [d for d in data_struct if d['subject'] in train_subjects]
        test_list = [d for d in data_struct if d['subject'] in test_subjects]

        # Experts are taken from the training set only (no cheating).
        finetune_list = [d for d in train_list if d['is_expert']]

        print(f"   -> Train files: {len(train_list)} | Test files: {len(test_list)} | Experts (in train): {len(finetune_list)}")

        if len(train_list) == 0:
            print("Error: no training data. Check the dataset paths.")
            continue

        # 3. FIT THE SCALER (on training data only).
        print("   -> Fitting scaler...")
        temp_train_df = pd.concat([d['df'] for d in train_list], ignore_index=True)
        train_features_raw = temp_train_df.iloc[:, cfg.FEATURE_COLUMNS_INDICES].values

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(train_features_raw)  # FIT on TRAIN only.

        joblib.dump(scaler, cfg.get_scaler_path(task))

        # 4. TRANSFORM AND WINDOW (batch processing).
        print("   -> Generating X, y tensors...")

        # Train.
        X_train, y_train = process_video_batch(train_list, scaler)

        # Test (using the train-fitted scaler).
        X_test, y_test = process_video_batch(test_list, scaler)

        print(f"      Final shapes -> X_train: {X_train.shape}, X_test: {X_test.shape}")

        # Save (keeping the format expected by later scripts).
        np.savez_compressed(
            cfg.get_processed_data_path(task),
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test
        )

        # 5. PROCESS EXPERTS (for fine-tuning).
        if cfg.USE_FINE_TUNING and finetune_list:
            print("   -> Generating expert (fine-tuning) tensors...")
            X_ft, y_ft = process_video_batch(finetune_list, scaler)

            np.savez_compressed(
                cfg.get_processed_data_path(task, finetune=True),
                X_train_finetune=X_ft, y_train_finetune=y_ft
            )
            print(f"      Fine-tuning shapes -> X_ft: {X_ft.shape}")
        else:
            if cfg.USE_FINE_TUNING:
                print("      [WARN] No experts in the training set. Skipping fine-tuning.")

    print(f"\n--- PROCESS COMPLETED SUCCESSFULLY ---")


if __name__ == "__main__":
    main()
