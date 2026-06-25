"""
config.py
=========

Central configuration for the JIGSAWS latency-compensation pipeline.

This module is imported by every script in the project (``import config as cfg``)
and is the single source of truth for:

* Which surgical tasks and skill levels to process.
* Filesystem paths to the raw JIGSAWS dataset (inputs).
* Filesystem paths to the generated artifacts (outputs).
* Pre-processing, model, fine-tuning, tuning and visualization parameters.
* The kinematic column indices used as model inputs (features) and outputs
  (targets), as well as the per-arm grouping of the targets.

Everything below the "AUTOMATIC CALCULATIONS" banner is derived from the values
above it and normally should not be edited by hand.

NOTE ON PORTABILITY
-------------------
The dataset paths in ``TASK_PATHS`` are Windows absolute paths (e.g.
``D:\\Estancia\\JIGSAWS\\...``) left over from the original experiments. Update
them to point at your own copy of the JIGSAWS dataset before running the
pipeline. The output paths are computed relative to this file, so they are
portable as-is.
"""

import os

import numpy as np
import pandas as pd  # noqa: F401  (kept for backward compatibility / downstream use)

# Absolute path to the directory that contains this file.
SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))

# --- 1. DEBUG / DRY-RUN MODE ---------------------------------------------------
# Set to True for a fast smoke-test of the whole pipeline (tiny data slices,
# very few epochs and trials). Set to False for the full, paper-grade run.
#
#   DEBUG_MODE = True   # quick dry run
DEBUG_MODE = False      # full run

# --- 2. EXPERIMENT CONFIGURATION ----------------------------------------------
# Surgical tasks and skill levels used for the final experiments.
#   Skill codes: 'N' = Novice, 'I' = Intermediate, 'E' = Expert.
TASKS_FINAL = ['Suturing', 'Knot_Tying', 'Needle_Passing']
SKILLS_FINAL = ['N', 'I', 'E']

# --- 3. INPUT PATHS ------------------------------------------------------------
# Per-task locations of the raw JIGSAWS files. Adapt these to your machine.
TASK_PATHS = {
    'Suturing': {
        'base': 'D:\\Estancia\\JIGSAWS\\Suturing\\Suturing',
        'meta_file': 'D:\\Estancia\\JIGSAWS\\Suturing\\Suturing\\meta_file_Suturing.txt',
        'video_dir': 'D:\\Estancia\\JIGSAWS\\Suturing\\Suturing\\video',
        'kinematics_dir': 'D:\\Estancia\\JIGSAWS\\Suturing\\Suturing\\kinematics\\AllGestures',
        'transcriptions_dir': 'D:\\Estancia\\JIGSAWS\\Suturing\\Suturing\\transcriptions',
        'calibration_file': 'D:\\Estancia\\JIGSAWS\\meta_file_Suturing.avi.yml'
    },
    'Knot_Tying': {
        'base': 'D:\\Estancia\\JIGSAWS\\Knot_Tying\\Knot_Tying',
        'meta_file': 'D:\\Estancia\\JIGSAWS\\Knot_Tying\\Knot_Tying\\meta_file_Knot_Tying.txt',
        'video_dir': 'D:\\Estancia\\JIGSAWS\\Knot_Tying\\Knot_Tying\\video',
        'kinematics_dir': 'D:\\Estancia\\JIGSAWS\\Knot_Tying\\Knot_Tying\\kinematics\\AllGestures',
        'transcriptions_dir': 'D:\\Estancia\\JIGSAWS\\Knot_Tying\\Knot_Tying\\transcriptions',
        'calibration_file': 'D:\\Estancia\\JIGSAWS\\meta_file_Knot_Tying.avi.yml'
    },
    'Needle_Passing': {
        'base': 'D:\\Estancia\\JIGSAWS\\Needle_Passing\\Needle_Passing',
        'meta_file': 'D:\\Estancia\\JIGSAWS\\Needle_Passing\\Needle_Passing\\meta_file_Needle_Passing.txt',
        'video_dir': 'D:\\Estancia\\JIGSAWS\\Needle_Passing\\Needle_Passing\\video',
        'kinematics_dir': 'D:\\Estancia\\JIGSAWS\\Needle_Passing\\Needle_Passing\\kinematics\\AllGestures',
        'transcriptions_dir': 'D:\\Estancia\\JIGSAWS\\Needle_Passing\\Needle_Passing\\transcriptions',
        'calibration_file': 'D:\\Estancia\\JIGSAWS\\meta_file_Needle_Passing.avi.yml'
    }
}

# Master map of the specific trials rendered to video by script 04. The key is
# (task, skill, trial_id); the value points to the matching video and kinematics
# files. The active subset is filtered below according to TASKS / SKILLS.
_MASTER_VISUALIZATION_MAPPING = {
    ('Suturing', 'N', 'Suturing_G002'):       {'video': 'Suturing_G002_capture1.avi',     'kinematics': 'Suturing_G002.txt'},
    ('Suturing', 'I', 'Suturing_F002'):       {'video': 'Suturing_F002_capture1.avi',     'kinematics': 'Suturing_F002.txt'},
    ('Suturing', 'E', 'Suturing_E001'):       {'video': 'Suturing_E001_capture1.avi',     'kinematics': 'Suturing_E001.txt'},
    ('Knot_Tying', 'N', 'Knot_Tying_G002'):   {'video': 'Knot_Tying_G002_capture1.avi',   'kinematics': 'Knot_Tying_G002.txt'},
    ('Knot_Tying', 'I', 'Knot_Tying_C003'):   {'video': 'Knot_Tying_C003_capture1.avi',   'kinematics': 'Knot_Tying_C003.txt'},
    ('Knot_Tying', 'E', 'Knot_Tying_E004'):   {'video': 'Knot_Tying_E004_capture1.avi',   'kinematics': 'Knot_Tying_E004.txt'},
    ('Needle_Passing', 'N', 'Needle_Passing_I004'): {'video': 'Needle_Passing_I004_capture1.avi', 'kinematics': 'Needle_Passing_I004.txt'},
    ('Needle_Passing', 'I', 'Needle_Passing_F003'): {'video': 'Needle_Passing_F003_capture1.avi', 'kinematics': 'Needle_Passing_F003.txt'},
    ('Needle_Passing', 'E', 'Needle_Passing_D005'): {'video': 'Needle_Passing_D005_capture1.avi', 'kinematics': 'Needle_Passing_D005.txt'},
}

# --- 4. DYNAMIC FILTERING (debug vs. full) ------------------------------------
if DEBUG_MODE:
    print("=" * 50)
    print("!!! DEBUG MODE ACTIVE (DRY RUN) !!!")
    print("Fast parameters will be used to smoke-test the pipeline.")
    print("=" * 50)
    TASKS = ['Suturing']
    SKILLS = ['N']
else:
    TASKS = TASKS_FINAL
    SKILLS = SKILLS_FINAL

print(f"\n--- Task configuration loaded ---")
print(f"Tasks to process (scripts 01, 02, 03): {TASKS}")
print(f"Skill levels to visualize (script 04): {SKILLS}")
print("---------------------------------------\n")

# Keep only the visualization entries that match the active tasks/skills.
VISUALIZATION_MAPPING = {}
for (task, skill, video_id), info in _MASTER_VISUALIZATION_MAPPING.items():
    if task in TASKS and skill in SKILLS:
        VISUALIZATION_MAPPING[(task, skill, video_id)] = info

# --- 5. OUTPUT PATHS -----------------------------------------------------------
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output')

MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')
PLOT_DIR = os.path.join(OUTPUT_DIR, 'plots')
VIDEO_OUT_DIR = os.path.join(OUTPUT_DIR, 'videos')
DATA_OUT_DIR = os.path.join(OUTPUT_DIR, 'data')
CSV_OUT_DIR = os.path.join(OUTPUT_DIR, 'csv_results')
KERAS_TUNER_DIR = os.path.join(OUTPUT_DIR, 'keras_tuner')
SKOPT_TUNER_DIR = os.path.join(OUTPUT_DIR, 'skopt_tuner')

PLOT_SPECIFIC_DIR = os.path.join(OUTPUT_DIR, 'plots_specific_videos')
CSV_SPECIFIC_DIR = os.path.join(OUTPUT_DIR, 'csv_specific_videos')

OFFSET_TEST_DIR = os.path.join(OUTPUT_DIR, 'offset_test_frames')

# Create every output directory up front so downstream scripts can assume them.
for d in [MODEL_DIR, PLOT_DIR, VIDEO_OUT_DIR, DATA_OUT_DIR, CSV_OUT_DIR,
          KERAS_TUNER_DIR, SKOPT_TUNER_DIR, PLOT_SPECIFIC_DIR, CSV_SPECIFIC_DIR,
          OFFSET_TEST_DIR]:
    os.makedirs(d, exist_ok=True)


# --- Helper functions that build per-task artifact filenames ------------------
def get_scaler_path(task):
    """Return the path to the fitted MinMaxScaler for ``task``."""
    return os.path.join(DATA_OUT_DIR, f'scaler_{task}.gz')


def get_processed_data_path(task, finetune=False):
    """Return the path to the windowed tensors (.npz) for ``task``.

    Args:
        task: Task name (e.g. ``'Suturing'``).
        finetune: If True, return the experts-only fine-tuning tensors instead
            of the full pre-training tensors.
    """
    if finetune:
        return os.path.join(DATA_OUT_DIR, f'processed_data_finetune_{task}.npz')
    return os.path.join(DATA_OUT_DIR, f'processed_data_{task}.npz')


def get_results_path(task):
    """Return the path to the saved model predictions (.npz) for ``task``."""
    return os.path.join(OUTPUT_DIR, f'model_predictions_{task}.npz')


# --- 6. PRE-PROCESSING AND MODEL PARAMETERS -----------------------------------
SAMPLING_RATE_HZ = 30                  # da Vinci kinematics sampling rate.
DT = 1.0 / SAMPLING_RATE_HZ            # Time step between consecutive frames (s).
PREDICTION_HORIZON_MS = 200            # How far into the future we predict (ms).
PREDICTION_STEPS = int(np.round(PREDICTION_HORIZON_MS / (1000.0 / SAMPLING_RATE_HZ)))  # Horizon in frames.
LOOKBACK_STEPS = 20                    # Length of the input history window (frames ~= 660 ms).
TEST_SIZE = 0.2                        # Fraction of *subjects* held out for testing.
VALIDATION_SIZE = 0.2                  # Fraction of the training set used for validation.

# Modeling direction: HUMAN INTENTION (MTM) -> ROBOT MOTION (PSM).

# --- CONFIGURATION FOR: BOTH ARMS (BIMANUAL) ---
#
# 1. FEATURES (INPUTS): 18 columns in total (9 right hand + 9 left hand).
#    The indices below refer to columns in the raw JIGSAWS kinematics .txt file.
FEATURE_COLUMNS_INDICES = [
    # --- RIGHT HAND ---
    19, 20, 21,  # MTM Right position
    31, 32, 33,  # MTM Right velocity
    38, 39, 40,  # PSM1 Right position (context)

    # --- LEFT HAND ---
    0, 1, 2,     # MTM Left position
    12, 13, 14,  # MTM Left velocity
    57, 58, 59   # PSM2 Left position
]

# 2. TARGETS (OUTPUTS): 6 columns in total (3 right + 3 left).
TARGET_COLUMNS_INDICES = [
    38, 39, 40,  # PSM1 Right position
    57, 58, 59   # PSM2 Left position
]

# === ARM MAPPING (for organizing per-arm outputs) ============================
# These indices are RELATIVE to the prediction output (0..5), not to the raw
# text file. With 6 target columns (3 PSM1 + 3 PSM2):
#   0,1,2 -> first 3 target columns  (PSM1 - Right)
#   3,4,5 -> next 3 target columns   (PSM2 - Left)
ARM_MAPPING = {
    'Right_PSM1': {'indices': [0, 1, 2], 'color_suffix': '_R'},
    'Left_PSM2':  {'indices': [3, 4, 5], 'color_suffix': '_L'}
}
# NOTE: If you ever train a single arm, comment out the 'Left_PSM2' entry.

# ==============================================================================
# DO NOT EDIT BELOW THIS LINE (AUTOMATIC CALCULATIONS)
# ==============================================================================

N_FEATURES = len(FEATURE_COLUMNS_INDICES)
N_TARGETS = len(TARGET_COLUMNS_INDICES)
INPUT_SHAPE = (LOOKBACK_STEPS, N_FEATURES)

# Position of each target within the feature vector. Needed to (a) read the last
# observed target value out of an input window and (b) inverse-transform the
# scaled predictions back to physical units.
TARGET_INDICES_IN_FEATURES = [FEATURE_COLUMNS_INDICES.index(i) for i in TARGET_COLUMNS_INDICES]

# --- 6B. FINE-TUNING PARAMETERS -----------------------------------------------
USE_FINE_TUNING = True  # True enables the pre-training -> fine-tuning workflow.

# meta_file layout (assumed whitespace-separated text file).
META_FILE_ID_COLUMN = 0      # Trial ID column.
META_FILE_SCORE_COLUMN = 2   # Skill score column.
FINE_TUNING_SCORE_THRESHOLD = 18.0          # Minimum score to be considered an "expert".
FINE_TUNING_LEARNING_RATE_MULTIPLIER = 0.1  # LR is scaled by this during fine-tuning.

if DEBUG_MODE:
    USE_FINE_TUNING = True

# --- 7. TUNING PARAMETERS ------------------------------------------------------
if DEBUG_MODE:
    EPOCHS_TUNING = 2    # Epochs per Keras Tuner trial.
    EPOCHS_FINAL = 2     # Epochs for the final ("All data") training.
    EPOCHS_FINETUNE = 1  # Epochs for expert fine-tuning.

    PATIENCE = 1
    DL_TUNER_TRIALS = 2
    FILTER_TUNER_TRIALS = 2
    FILTER_TUNER_N_INITIAL_POINTS = 1

    DEBUG_DATA_LIMIT = 5000  # Cap on rows read per file in debug mode.
    DEBUG_FRAME_LIMIT = 50   # Cap on rendered frames in debug mode.
else:
    # --- Real parameters used for the paper ---
    EPOCHS_TUNING = 50    # Epochs per Keras Tuner trial.
    EPOCHS_FINAL = 100    # Epochs for the final ("All data") training.
    EPOCHS_FINETUNE = 25  # Epochs for expert fine-tuning.

    PATIENCE = 5
    DL_TUNER_TRIALS = 15
    FILTER_TUNER_TRIALS = 30
    FILTER_TUNER_N_INITIAL_POINTS = 10

# Search ranges for the Kalman/UKF process (Q) and measurement (R) noise.
FILTER_R_SPACE = (1e-6, 1e+1, 'log-uniform')
FILTER_Q_SPACE = (1e-6, 1e+1, 'log-uniform')

# Fixed filter hyperparameters.
UKF_ALPHA = 0.1
UKF_BETA = 2.0
UKF_KAPPA = 0.0
HYBRID_KF_R_NOISE = 0.5
HYBRID_KF_Q_VAR = 0.01

# --- 8. VISUALIZATION PARAMETERS (BGR colors used by OpenCV) -------------------
KF_R_NOISE_VIZ = 0.1
KF_Q_VAR_VIZ = 0.01

COLOR_REAL = (0, 255, 0)        # Green  - Ground Truth
COLOR_LSTM = (0, 0, 255)        # Blue   - LSTM
COLOR_GRU = (255, 0, 0)         # Red    - GRU
COLOR_CNN = (0, 255, 255)       # Yellow - CNN
COLOR_KALMAN = (255, 0, 255)    # Magenta- Kalman
COLOR_UKF = (255, 128, 0)       # Orange - UKF
COLOR_LSTM_KF = (150, 150, 150) # Grey   - LSTM-KF hybrid

# --- 9. MANUAL VISUALIZATION OFFSETS ------------------------------------------
# When the camera calibration (.yml) is missing or wrong, the projected points
# can land in the wrong place. These per-video (X, Y) offsets nudge them back
# into position; they were found empirically by trial and error.
#
# FORMAT: (TASK, SKILL, VIDEO): {'Right_PSM1': (X, Y), 'Left_PSM2': (X, Y)}
MANUAL_OFFSETS = {
    # --- SUTURING ---
    ('Suturing', 'N', 'Suturing_G002'): {
        'Right_PSM1': (-2477, -2264),
        'Left_PSM2':  (-2336, -1463)
    },
    ('Suturing', 'I', 'Suturing_F002'): {
        'Right_PSM1': (-1580, -1748),
        'Left_PSM2':  (-1123, -445)
    },
    ('Suturing', 'E', 'Suturing_E001'): {
        'Right_PSM1': (0, 0),  # Raw data corrupted (-1025080); leave at 0 / ignore.
        'Left_PSM2':  (-4234, -1944)
    },

    # --- KNOT TYING ---
    ('Knot_Tying', 'N', 'Knot_Tying_G002'): {
        'Right_PSM1': (-1271, -1985),
        'Left_PSM2':  (-705, -209)
    },
    ('Knot_Tying', 'I', 'Knot_Tying_C003'): {
        'Right_PSM1': (-1291, -1189),
        'Left_PSM2':  (-1116, -216)
    },
    ('Knot_Tying', 'E', 'Knot_Tying_E004'): {
        'Right_PSM1': (-2516, -1052),
        'Left_PSM2':  (-1295, -225)
    },

    # --- NEEDLE PASSING ---
    ('Needle_Passing', 'N', 'Needle_Passing_I004'): {
        'Right_PSM1': (-457, 3831),
        'Left_PSM2':  (-4862, -1313)
    },
    ('Needle_Passing', 'I', 'Needle_Passing_F003'): {
        'Right_PSM1': (-722, 2271),
        'Left_PSM2':  (-2276, -799)
    },
    ('Needle_Passing', 'E', 'Needle_Passing_D005'): {
        'Right_PSM1': (377, -6388),
        'Left_PSM2':  (-2496, -856)
    }
}

OFFSET_TEST_FRAME_NUMBER = 1

# Whether script 04 should render the "side-by-side" (video | canvas) layout.
CREATE_SIDE_BY_SIDE_VIZ = True

# Frame used as the geometric "center" reference.
CENTERING_FRAME_NUMBER = 1
