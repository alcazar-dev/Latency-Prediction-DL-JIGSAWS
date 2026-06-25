# Latency-Prediction-DL-JIGSAWS

Predictive models (LSTM, GRU, CNN-1D) trained on the **JIGSAWS** dataset to
mitigate the imprecision and operator fatigue caused by communication latency in
**MTM–PSM** telesurgery systems, significantly reducing tracking error while
preserving human-like (bio-fidelity) motion.

This repository accompanies the paper *"Latency Compensation in Robotic
Telesurgery through Human Intention Prediction: A Bio-Fidelity Analysis"*
(L. F. Alcázar, N. Nieto, L. A. Muñoz — Tecnológico de Monterrey).

> **Paper:** https://drive.google.com/file/d/14VG_5PVauhkaWk272vqiYq70RXibZoYP/view

---

## Overview

Given a short history of the surgeon's master manipulator (MTM) kinematics, the
models predict where the patient-side robot (PSM) should be **200 ms into the
future**, so the delayed side can be driven by *anticipated* intention instead
of stale commands.

* **Input** `X_t ∈ ℝ¹⁸` per frame — MTM position, MTM velocity and current PSM
  pose, for both hands (bimanual).
* **History / horizon** — 20 frames of lookback (~660 ms) → predict 6 frames
  (~200 ms) ahead, at 30 Hz.
* **Targets** — the 6 PSM position channels (3 right `PSM1` + 3 left `PSM2`).
* **Models** — LSTM, GRU, CNN-1D (deep) plus Auto-Regression (AR), Kalman (KF),
  Unscented Kalman (UKF) and an LSTM–KF hybrid (baselines).
* **Evaluation** — accuracy (RMSE/MAE) **together with** motion smoothness
  (Mean Squared Jerk, MSJ) as a bio-fidelity proxy, plus spectral (PSD) and
  significance (Friedman / Wilcoxon) analysis.
* **Training protocol** — Leave-Subject-Out split, Bayesian hyperparameter
  search, and optional expert fine-tuning.

---

## Repository structure

```
Latency-Prediction-DL-JIGSAWS/
├── README.md
├── requirements.txt
├── Main_Pipeline/                      # End-to-end training + evaluation
│   ├── config.py                       # Single source of truth (paths + params)
│   ├── run_pipeline.py                 # Runs stages 01–05 in order
│   ├── 01_preprocessing_jigsaws.py     # Raw kinematics → windowed tensors
│   ├── 02_modeling_and_baselines.py    # Tune/train models + baselines → preds
│   ├── 03_evaluation_and_results.py    # Metrics + 2D/3D plots from pooled test
│   ├── 04_video_visualization.py       # Side-by-side video|canvas MP4 overlays
│   └── 05_specific_evaluation.py       # Per-trial metrics/plots/trajectory CSVs
└── Results_Interpretation/             # Post-hoc analysis (run after the pipeline)
    ├── 06_statistical_analysis.py      # Aggregate per-trial metrics + box plots
    ├── 07_hyperparameter_report.py     # Export the best hyperparameters table
    ├── 08_comparative_plots.py         # Publication-style comparison figures
    ├── 10_human_baseline_msj.py        # Human (expert) MSJ reference
    ├── 11_detailed_axis_analysis.py    # Per-axis position/velocity error
    ├── 12_critical_moments_analysis.py # Best/worst timeframes per model
    ├── 13_scatter_rmse_msj.py          # RMSE-vs-MSJ trade-off scatter plots
    ├── 14_scatter_data.py              # Numeric coordinates behind those plots
    ├── 15_extract_frames_automatic.py  # Grab critical-moment video frames
    ├── 16_statistics.py                # Friedman + Wilcoxon on per-sample error
    ├── 17_statistics_jerk.py           # Wilcoxon on jerk (smoothness) distributions
    ├── 18_frequency_analysis_psd.py    # Welch PSD spectra + CSV
    └── interpretations.py              # Numeric box-plot summary for the write-up
```

> There is intentionally no script `09`; the original numbering jumps from
> `08` to `10` and is preserved here.

---

## Installation

```bash
# Python 3.9–3.11 recommended
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

`tensorflow.keras`, `keras-tuner`, `scikit-optimize`, `filterpy`, `statsmodels`
and `opencv-python` are the less-common dependencies; `pillow` is only needed if
you enable the rotating 3D-trajectory GIF in stage 03.

---

## Dataset setup

1. Obtain the [JIGSAWS dataset](https://cs.jhu.edu/~los/jigsaws/info.php)
   (Suturing, Knot-Tying, Needle-Passing) with its `kinematics/AllGestures`,
   `video`, `transcriptions` and `meta_file_*.txt` contents.
2. Open `Main_Pipeline/config.py` and edit **`TASK_PATHS`** so each task points
   at your local copy. The defaults are Windows absolute paths
   (`D:\Estancia\JIGSAWS\...`) left over from the original experiments and
   **must** be changed.
3. (Optional) Adjust the experiment scope and parameters in `config.py`:
   * `TASKS_FINAL` / `SKILLS_FINAL` — which tasks and skill levels to process.
   * `DEBUG_MODE = True` — a fast dry run (tiny data slices, few epochs/trials)
     to validate the wiring before a full run.
   * `PREDICTION_HORIZON_MS`, `LOOKBACK_STEPS`, `USE_FINE_TUNING`, epoch/trial
     counts, filter search ranges, visualization colors, manual offsets, etc.

All **outputs** are written under `Main_Pipeline/output/` (created
automatically), so they are portable regardless of where the inputs live.

---

## How to run

### 1. Main pipeline

From inside `Main_Pipeline/`:

```bash
cd Main_Pipeline
python run_pipeline.py
```

This runs stages 01 → 05 in order, timing each one and stopping on the first
error. You can also run any stage on its own, e.g. `python 02_modeling_and_baselines.py`.
Stage 04 (video) only does work for the trials listed in
`config.VISUALIZATION_MAPPING` and requires the JIGSAWS `.avi` videos.

### 2. Interpretation / analysis

The scripts in `Results_Interpretation/` consume the pipeline outputs and should
be run **after** it. They `import config`, so `config.py` must be importable.
The simplest options are:

```bash
# Option A: add Main_Pipeline to PYTHONPATH
cd Results_Interpretation
PYTHONPATH=../Main_Pipeline python 06_statistical_analysis.py   # Windows: set PYTHONPATH=..\Main_Pipeline

# Option B: copy config.py next to the interpretation scripts and run normally
```

A typical post-pipeline order is:

```
06_statistical_analysis.py      # builds MASTER_METRICS_ALL_VIDEOS.csv (needed by many others)
10_human_baseline_msj.py        # human MSJ reference (needed by 13 and 14)
07_hyperparameter_report.py
08_comparative_plots.py
11_detailed_axis_analysis.py
12_critical_moments_analysis.py
13_scatter_rmse_msj.py
14_scatter_data.py
15_extract_frames_automatic.py  # needs the videos from stage 04 + script 12 output
16_statistics.py
17_statistics_jerk.py
18_frequency_analysis_psd.py
interpretations.py
```

---

## Outputs and expected results

Everything lands under `Main_Pipeline/output/`:

| Path | Produced by | Contents |
|------|-------------|----------|
| `data/scaler_<task>.gz` | 01 | Fitted MinMaxScaler per task |
| `data/processed_data_<task>.npz` | 01 | `X_train, y_train, X_test, y_test` |
| `data/processed_data_finetune_<task>.npz` | 01 | Experts-only tensors |
| `models/{lstm,gru,cnn_1d}_model_<task>.h5` | 02 | Trained deep models |
| `skopt_tuner/{kf,ukf}_best_params_<task>.gz` | 02 | Tuned filter noise params |
| `keras_tuner/…` | 02 | Keras Tuner trial database |
| `model_predictions_<task>.npz` | 02 | `y_test` + every model's predictions |
| `plots/<task>/<arm>/…` | 03 | 2D/3D trajectory comparison plots |
| `csv_results/<task>/<arm>/…` | 03 | Raw predictions + metric summaries |
| `videos/<arm>/<trial>_<arm>_Proportional.mp4` | 04 | Side-by-side overlay clips |
| `plots_specific_videos/<trial>/<arm>/…` | 05 | Per-trial plots |
| `csv_specific_videos/<trial>/<arm>/{metrics,trajectories}.csv` | 05 | Per-trial CSVs |
| `csv_results/MASTER_METRICS_ALL_VIDEOS.csv` | 06 | Aggregated metrics master table |
| `csv_results/STATISTICAL_SUMMARY.csv` | 06 | Per-(arm, model) stats |
| `plots/Boxplot_{RMSE,MSJ}_Global.png` | 06 | Global box plots |
| `csv_results/HYPERPARAMETERS_TABLE.csv` | 07 | Best hyperparameters |
| `plots/Tesis_Boxplot_*.png`, `Tesis_Ranking_Modelos.png` | 08 | Comparison figures |
| `csv_results/HUMAN_BASELINE_MSJ.csv` | 10 | Human MSJ reference |
| `csv_results/DETAILED_AXIS_ANALYSIS.csv` | 11 | Per-axis error analysis |
| `csv_results/CRITICAL_MOMENTS_TIMEFRAMES.csv` | 12 | Best/worst timeframes |
| `plots/TradeOff_Scatter_<task>.png` | 13 | RMSE-vs-MSJ trade-off plots |
| `csv_results/SCATTER_PLOT_COORDINATES.csv` | 14 | Trade-off coordinates |
| `plots/psd_analysis/PSD_<task>.png`, `csv_results/psd_spectral_data.csv` | 18 | Spectra |
| `csv_results/{statistical_results_summary,jerk_statistics}.csv` | 16, 17 | Significance tests |
| `csv_results/THESIS_NUMERIC_DATA.csv` | interpretations | Ranking for the write-up |

### Headline findings (from the paper)

* Recurrent models (LSTM, GRU) match the CNN's accuracy while remaining smooth
  and human-like; the CNN reaches the lowest RMSE but at the cost of
  non-physiological jitter.
* Recurrent predictors reduce error by up to **~93 %** versus the AR baseline.
* Wilcoxon tests place the LSTM jerk distribution as statistically *equivalent*
  to the human one (tremor filtered), and significantly different from the CNN.

---

## Notes

* Scripts `16`, `17` and `18` originally used a hard-coded absolute output
  directory; this English version reads the same locations from `config.py`
  instead, so they stay consistent with the rest of the pipeline.
* The deep models are saved in the legacy `.h5` format and reloaded with
  `compile=False`, so you do not need the original optimizer state to run
  inference/visualization.
* Results are stochastic (hyperparameter search, GPU non-determinism); exact
  numbers will vary slightly between runs.

## Citation

If you use this code, please cite the accompanying paper (link above).
