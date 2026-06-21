# ManiSkill BC Scaffold

This folder isolates the research track from the legacy CoppeliaSim demo.

## Goal

Run three observation variants on the same converted ManiSkill demonstration set:

- `rgb`
- `degraded_depth`
- `multimodal` (`RGB + degraded depth + edge mask`)

## Install

```powershell
pip install -r requirements_maniskill.txt
```

## Expected data format

Provide a converted HDF5 demo file where each episode group contains:

- `rgb` or `obs_rgb`
- `depth` or `obs_depth`
- `actions`

Optional keys for richer evaluation:

- `grasp_success`
- `lift_success`
- `grasp_point`

## Train

```powershell
python -m maniskill_bc.train_bc --data-path PATH_TO_DEMOS.h5 --observation-mode multimodal --output-dir maniskill_bc/checkpoints/multimodal_run

## Teacher-style PickCube BC

If you want a workflow that is closer to your teacher's `policy.log_prob(...)` BC code and closer to the PickCube notebook structure, use:

```powershell
python -m maniskill_bc.train_teacher_bc --h5-path demos/PickCube-v1/motionplanning/trajectory.rgbd.pd_joint_delta_pos.physx_cpu.h5 --observation-mode multimodal --output-dir maniskill_bc/checkpoints/pickcube_teacher_multimodal
python -m maniskill_bc.rollout_pickcube_bc --checkpoint maniskill_bc/checkpoints/pickcube_teacher_multimodal/best_model.pt --observation-mode multimodal --episodes 20
```

There is also a Colab-specific walkthrough in [COLAB_WORKFLOW.md](COLAB_WORKFLOW.md).

## Convert raw ManiSkill demos

If you start from an official ManiSkill trajectory/demo `.h5`, first convert it:

```powershell
python -m maniskill_bc.convert_demos --input-h5 RAW_DEMOS.h5 --output-h5 maniskill_bc/data/converted_demos.h5
```

You can also pass the matching metadata JSON:

```powershell
python -m maniskill_bc.convert_demos --input-h5 RAW_DEMOS.h5 --metadata-json RAW_DEMOS.json --output-h5 maniskill_bc/data/converted_demos.h5
```
```

## Evaluate

```powershell
python -m maniskill_bc.evaluate_bc --data-path PATH_TO_DEMOS.h5 --checkpoint maniskill_bc/checkpoints/multimodal_run/best_model.pt --observation-mode multimodal

## Run the full ablation

```powershell
python -m maniskill_bc.run_ablation --data-path maniskill_bc/data/converted_demos.h5 --runs-dir maniskill_bc/runs/ablation
```

This creates one run folder per mode and writes a combined `ablation_report.json`.
```

## Suggested ablation order

1. `rgb`
2. `degraded_depth`
3. `multimodal`

Use the same split, random seed, and checkpoint naming pattern so the results are comparable in your report.
