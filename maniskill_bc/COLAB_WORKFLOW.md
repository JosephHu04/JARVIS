# Colab Workflow For PickCube BC

This workflow matches what your notebook was trying to do, but in a cleaner and more reproducible form.

## 1. Install dependencies in Colab

```python
!pip install mani_skill torch torchvision opencv-python tqdm
```

## 2. Download official PickCube demonstrations

```python
!python -m mani_skill.utils.download_demo "PickCube-v1" -o demos
```

Use the converted RGBD trajectory file that ManiSkill generates in the notebook workflow:

```python
h5_path = "demos/PickCube-v1/motionplanning/trajectory.rgbd.pd_joint_delta_pos.physx_cpu.h5"
```

If you only have `trajectory.h5`, first replay/convert it inside Colab into the RGBD + `pd_joint_delta_pos` version.

## 3. Upload this repo or the `maniskill_bc/` folder to Colab

Make sure Colab can see:

- `maniskill_bc/train_teacher_bc.py`
- `maniskill_bc/rollout_pickcube_bc.py`
- `maniskill_bc/teacher_policy.py`
- `maniskill_bc/pickcube_dataset.py`
- `maniskill_bc/observation.py`

## 4. Train the teacher-style BC model

```python
!python -m maniskill_bc.train_teacher_bc \
  --h5-path "demos/PickCube-v1/motionplanning/trajectory.rgbd.pd_joint_delta_pos.physx_cpu.h5" \
  --output-dir "maniskill_bc/checkpoints/pickcube_teacher_multimodal" \
  --observation-mode multimodal \
  --epochs 20 \
  --batch-size 32 \
  --learning-rate 1e-4
```

Useful variants:

- `--observation-mode rgb`
- `--observation-mode degraded_depth`
- `--observation-mode multimodal`

## 5. Roll out the trained policy

```python
!python -m maniskill_bc.rollout_pickcube_bc \
  --checkpoint "maniskill_bc/checkpoints/pickcube_teacher_multimodal/best_model.pt" \
  --observation-mode multimodal \
  --episodes 20 \
  --max-steps 100 \
  --output-json "maniskill_bc/checkpoints/pickcube_teacher_multimodal/rollout_metrics.json"
```

## 6. What to trust

Trust these metrics more than the raw training loss:

- validation NLL
- validation action MAE
- rollout success rate
- rollout return mean

Do **not** treat a small loss drop alone as proof that the policy actually learned to grasp.

## 7. Recommended report structure

Run the same training/evaluation flow three times:

1. `rgb`
2. `degraded_depth`
3. `multimodal`

Then compare:

- train/val loss
- train/val MAE
- rollout success rate
- rollout return mean
