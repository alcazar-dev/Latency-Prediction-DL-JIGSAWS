"""
15_extract_frames_automatic.py
==============================

Automatically grab the "critical moment" frames identified by script 12.

It reads ``CRITICAL_MOMENTS_TIMEFRAMES.csv``, and for each row opens the
matching rendered video (``<trial>_<arm>_Proportional.mp4`` from stage 04),
seeks to the worst-moment timestamp and saves that frame as a PNG into
``plots_specific_videos/<trial>/<arm>/Screenshots/``. (Saving the best moment is
available but commented out.)

Output
------
* ``plots_specific_videos/<trial>/<arm>/Screenshots/Fail_<model>_<time>.png``
"""

import os

import cv2
import pandas as pd

import config as cfg


def parse_timestamp_to_seconds(timestamp_str):
    """Convert 'MM:SS.ms' (e.g. '01:05.43') to total seconds (float)."""
    try:
        parts = timestamp_str.split(':')
        minutes = int(parts[0])
        seconds = float(parts[1])
        return (minutes * 60) + seconds
    except Exception:
        return 0.0


def extract_frame(video_path, timestamp_str, output_path):
    """Open ``video_path``, seek to ``timestamp_str`` and save that frame."""
    if not os.path.exists(video_path):
        print(f"   [ERROR] Video not found: {os.path.basename(video_path)}")
        return False

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"   [ERROR] Could not open: {os.path.basename(video_path)}")
        return False

    # Use FPS to convert the timestamp to an exact frame number.
    fps = cap.get(cv2.CAP_PROP_FPS)
    target_seconds = parse_timestamp_to_seconds(timestamp_str)
    target_frame = int(target_seconds * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ret, frame = cap.read()

    if ret:
        cv2.imwrite(output_path, frame)
        print(f"   [OK] Saved: {os.path.basename(output_path)}")
    else:
        print(f"   [FAIL] Could not read frame at {timestamp_str}")

    cap.release()
    return True


def main():
    print("--- AUTOMATIC SCREENSHOT EXTRACTION (Critical Moments) ---")

    # 1. Load the critical-moments CSV.
    csv_path = os.path.join(cfg.CSV_OUT_DIR, 'CRITICAL_MOMENTS_TIMEFRAMES.csv')
    if not os.path.exists(csv_path):
        print("Error: CRITICAL_MOMENTS_TIMEFRAMES.csv not found. Run script 12 first.")
        return

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} critical moments.")

    # 2. Iterate over each moment.
    for index, row in df.iterrows():
        video_id = row['Video']
        arm = row['Arm']
        model = row['Model']

        best_time = row['Best_Time_Center']
        worst_time = row['Worst_Time_Center']

        # Source video produced by stage 04: <trial>_<arm>_Proportional.mp4
        video_filename = f"{video_id}_{arm}_Proportional.mp4"
        video_path = os.path.join(cfg.VIDEO_OUT_DIR, arm, video_filename)

        # Output folder.
        out_dir = os.path.join(cfg.PLOT_SPECIFIC_DIR, video_id, arm, 'Screenshots')
        os.makedirs(out_dir, exist_ok=True)

        # A. Extract the WORST moment (failure).
        safe_time_worst = worst_time.replace(':', 'm').replace('.', 's')
        fname_worst = f"Fail_{model}_{safe_time_worst}.png"
        extract_frame(video_path, worst_time, os.path.join(out_dir, fname_worst))

        # B. Extract the BEST moment (success) - optional, uncomment to enable.
        # safe_time_best = best_time.replace(':', 'm').replace('.', 's')
        # fname_best = f"Success_{model}_{safe_time_best}.png"
        # extract_frame(video_path, best_time, os.path.join(out_dir, fname_best))

    print("\n--- DONE ---")
    print("Check 'output/plots_specific_videos/.../Screenshots'")


if __name__ == "__main__":
    main()
