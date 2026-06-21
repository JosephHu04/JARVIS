# UR5 Pick and Place — CNN + Kinematics Demo

> **Original Author:** [Allan Almeida](https://orcid.org/my-orcid?orcid=0009-0006-2253-4195)
>
> **Extended by:** JARVIS Team — added PPO tuning, batch evaluation, ManiSkill multi-modal BC scaffold
>
> 📖 See the [project-level README](../README.md) for the full JARVIS system overview.

## Overview

This project implements a pick and place application with a UR5 robot arm. 
It uses Python and ZMQRemote API to communicate with the robot on CoppeliaSim.

Forward and inverse kinematics are implemented in Python. The robot is controlled
by sending joint velocities to the robot using a quintic polynomial trajectory.
The robot is able to pick up a cup from a table
and place it on another table.

The computer vision part of the project is implemented via a CNN. The CNN is trained
to detect the cup position on the image. The CNN is implemented in Tensorflow and Keras, 
and it uses a VGG16 pre-trained model as a base. The CNN is modified to predict the cup
relative to the image and convert it to the real XYZ coordinates, and it is trained 
with a dataset of 5000 images.

Resulting metrics of the CNN:

| Accuracy | R2 Score | MAE | MAE x | MAE y | Max Error x | Max Error y |
|----------|----------|-----|-------|-------|-------------|-------------|
| 0.9912   | 0.996    | 1.694 px | 2.054 px | 1.335 px | 10.1 px  | 8.8 px   |


## Dependencies

- CoppeliaSim (V-REP)
- Python >= 3.6
- Jupyter Notebook (Anaconda or pip)

## One-Click Start (Windows)

If you want to avoid repeating setup every run, use the launcher scripts in this repository:

1. Double-click `run_one_click.bat`
2. The script will automatically:
    - Create `.venv` if it does not exist
    - Install dependencies only when requirements file changed
    - Open CoppeliaSim with `UR5.ttt`
    - Run `run_pick_and_place.py` directly (no manual notebook clicks)

By default, one-click mode uses `requirements_stable.txt` (recommended for this older project).
If that file does not exist, it falls back to `requirements.txt`.

Stable stack used by launcher:

- Python 3.10
- TensorFlow 2.10.0
- Keras 2.10.0
- NumPy 1.23.5
- OpenCV 4.5.5
- Notebook 6.5.7 (avoids heavy Notebook 7/JupyterLab dependency chain)

Important fix already applied in code:

- `ur5.py` model loading now uses `compile=False` to avoid old optimizer incompatibility.

Launcher behavior for reliability:

- Fails fast when dependency install or notebook execution fails (no false "Done" status).
- Uses pinned notebook runtime versions to reduce compatibility and long-path risks.
- Uses official `coppeliasim-zmqremoteapi-client` package by default (better version compatibility).
- Falls back to local `src` client only when package import is unavailable.
- Waits a few seconds after opening CoppeliaSim before auto-running notebook cells.

## CoppeliaSim Evaluation Workflow

The direct script now supports both single-run demo mode and batch evaluation mode.

Default one-click behavior still runs one episode:

```powershell
python run_pick_and_place.py
```

Batch evaluation with structured logs:

```powershell
python run_pick_and_place.py --episodes 20 --preset default --output-dir results/coppeliasim
```

Preset sweep for a small grasp-parameter search:

```powershell
python run_pick_and_place.py --episodes 10 --sweep-presets --output-dir results/coppeliasim
```

Useful options:

- `--fixed-cup-x` and `--fixed-cup-y`: test a fixed cup pose repeatedly
- `--skip-place`: measure grasp/lift only
- `--model-path`: override the Keras cup-position model path

Outputs:

- `results/coppeliasim/<preset>/episodes.jsonl`: per-episode log
- `results/coppeliasim/<preset>/summary.json`: success-rate summary

Each episode log records:

- cup ground-truth position
- predicted cup position and pixel
- prediction error
- pre-grasp validation result
- end-effector positions before close / after lift
- lift and place success
- failure type classification

Failure labels currently include:

- `pre_grasp_validation_failed`
- `localization_error`
- `approach_pose_error`
- `gripper_close_failure`
- `lift_slip`
- `placement_failure`

## PPO Grasp-Parameter Tuning

If you want to add a lightweight reinforcement learning stage without asking PPO
to learn raw UR5 joint control from scratch, the repo now includes a PPO-based
grasp-parameter tuner. It learns residual updates on top of the scripted grasp
template in CoppeliaSim.

Install the extra RL packages:

```powershell
pip install -r requirements_rl.txt
```

Train PPO on the grasp pipeline:

```powershell
python train_grasp_rl.py --preset fast_eval --total-timesteps 200 --speedup 1.0
```

Evaluate a trained PPO checkpoint:

```powershell
python evaluate_grasp_rl.py --checkpoint results/rl_grasp_tuning/ppo_run/ppo_grasp_tuner.zip --episodes 20 --preset fast_eval
```

This RL path is designed to tune grasp offsets and timing parameters, which is
much more practical for this project than end-to-end joint-control PPO.

If you still hit a Windows Long Path error, enable long paths and rerun:

```powershell
reg add "HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem" /v LongPathsEnabled /t REG_DWORD /d 1 /f
```

Optional: if you prefer interactive notebook mode (manual cell execution), run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_one_click.ps1
```

Optional: if you want automatic notebook execution instead of direct script mode, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_one_click.ps1 -AutoRunNotebook
```

If CoppeliaSim is not found automatically, set this environment variable and run again:

```powershell
setx COPPELIASIM_EXE "C:\\Program Files\\CoppeliaRobotics\\CoppeliaSimEdu\\coppeliaSim.exe"
```

## Usage

1. Open CoppeliaSim and load the scene `UR5.ttt`
2. Create a virtual environment and install the dependencies from `requirements.txt`
    ```
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```
3. Open the Jupyter Notebook `Trabalho.ipynb` and run the first cell to import the dependencies and start the simulation
4. Run the other cells, one by one, to see the robot in action
5. You can use the functions from `ur5.py` to control the robot and perform other tasks you want

Have fun! :sparkles: :robot:

## ManiSkill Research Scaffold

The `maniskill_bc/` package (now at the **project root**) is a pip-installable research module for multi-modal behavior cloning. It lives outside `CNN/` so it can be imported cleanly.

Install the package in editable mode:

```powershell
# From the project root:
pip install -e ".[bc]"
```

Or install dependencies manually:

```powershell
pip install -r requirements_maniskill.txt
```

Main entrypoints:

```powershell
python -m maniskill_bc.convert_demos --input-h5 RAW_DEMOS.h5 --output-h5 maniskill_bc/data/converted_demos.h5
python -m maniskill_bc.train_bc --data-path PATH_TO_DEMOS.h5 --observation-mode rgb
python -m maniskill_bc.train_bc --data-path PATH_TO_DEMOS.h5 --observation-mode degraded_depth
python -m maniskill_bc.train_bc --data-path PATH_TO_DEMOS.h5 --observation-mode multimodal
python -m maniskill_bc.evaluate_bc --data-path PATH_TO_DEMOS.h5 --checkpoint PATH_TO_MODEL.pt --observation-mode multimodal
python -m maniskill_bc.run_ablation --data-path PATH_TO_DEMOS.h5 --runs-dir maniskill_bc/runs/ablation
```

The intended ablation order is:

1. `rgb`
2. `degraded_depth`
3. `multimodal`

The multimodal setting stacks `RGB + degraded depth + edge mask` into a 5-channel input, matching the project proposal.
