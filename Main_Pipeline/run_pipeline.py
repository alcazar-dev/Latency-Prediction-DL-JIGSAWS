"""
run_pipeline.py
===============

Master script that runs the whole research pipeline end to end.

Steps
-----
1. (MANUAL)    Edit ``config.py`` to choose the tasks and skill levels to
               process and to point ``TASK_PATHS`` at your JIGSAWS dataset.
2. (AUTOMATIC) Run this script::

       python run_pipeline.py

   It executes the numbered stage scripts in order, timing each one and
   stopping immediately if any stage fails.

The interpretation/analysis scripts in ``../Results_Interpretation`` are *not*
run here; execute them individually after the main pipeline has produced its
outputs.
"""

import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))


def format_time(seconds):
    """Format a duration in seconds as a compact ``HhMmSs`` string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


# 1. Execution order of the main pipeline stages.
scripts_to_run = [
    'config.py',
    '01_preprocessing_jigsaws.py',
    '02_modeling_and_baselines.py',
    '03_evaluation_and_results.py',
    '04_video_visualization.py',
    '05_specific_evaluation.py'
]

# 2. Use the same interpreter that launched this script.
python_executable = sys.executable

print(f"--- STARTING RESEARCH PIPELINE ---")
print(f"Using Python interpreter: {python_executable}\n")
print(f"Scripts working directory: {SCRIPT_DIR}\n")

pipeline_start_time = time.time()
total_scripts = len(scripts_to_run)

# 3. Run each stage in turn.
for script in scripts_to_run:

    script_path = os.path.join(SCRIPT_DIR, script)

    if not os.path.exists(script_path):
        print(f"WARNING: script '{script}' not found in {SCRIPT_DIR}. Skipping.")
        continue

    print(f"\n[STEP]: Running {script}...")
    print("-" * (len(script) + 18))

    script_start_time = time.time()

    try:
        subprocess.run(
            [python_executable, script_path],
            check=True,
            cwd=SCRIPT_DIR
        )
        print(f"[SUCCESS]: {script} completed.")

    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR]: Execution of {script} failed!")
        print(f"The pipeline has stopped.")
        print(f"Error: {e}")
        break
    except KeyboardInterrupt:
        print("\n[STOPPED]: Pipeline interrupted by the user.")
        break

pipeline_end_time = time.time()
pipeline_duration = pipeline_end_time - pipeline_start_time
print("\n" + "=" * 50)
print(f"TOTAL PIPELINE TIME: {format_time(pipeline_duration)}")
print("=" * 50)

print("\n--- RESEARCH PIPELINE FINISHED ---")
