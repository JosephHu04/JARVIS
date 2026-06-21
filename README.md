# JARVIS — Robust Robotic Grasping via Multi-Modal Behavior Cloning & Reinforcement Learning

# JARVIS —— 基于多模态行为克隆与强化学习的鲁棒机器人抓取

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10-blue.svg" alt="Python 3.10"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg" alt="PyTorch"></a>
  <a href="https://www.tensorflow.org/"><img src="https://img.shields.io/badge/TensorFlow-2.10-ff6f00.svg" alt="TensorFlow"></a>
  <a href="https://github.com/haosulab/ManiSkill"><img src="https://img.shields.io/badge/ManiSkill-3.0-00b894.svg" alt="ManiSkill"></a>
  <a href="https://stable-baselines3.readthedocs.io/"><img src="https://img.shields.io/badge/SB3-PPO-009688.svg" alt="Stable-Baselines3"></a>
  <a href="https://www.coppeliarobotics.com/"><img src="https://img.shields.io/badge/CoppeliaSim-4.x-00b0ff.svg" alt="CoppeliaSim"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT License"></a>
</p>

<p align="center">
  <em><strong>When depth cameras fail on transparent objects, we teach robots to see through edges.</strong></em>
  <br>
  <em><strong>当深度相机对透明物体"失明"时，我们教机器人用边缘来看世界。</strong></em>
</p>

<p align="center">
  <img src="FR5_Reinforcement-learning-master/artifacts/pick_place_trained_ep8.gif" width="32%" alt="FR5 Pick-Place">
  <img src="FR5_Reinforcement-learning-master/artifacts/fr5_pick_place.gif" width="32%" alt="FR5 Grasping">
  <img src="FR5_Reinforcement-learning-master/artifacts/true_pick_success_demo.gif" width="32%" alt="FR5 Pick Success">
</p>

---

[English](#english) | [中文](#中文)

---

## English

### Why This Matters

Transparent and reflective objects — glass cups, plastic bottles, acrylic sheets — are everywhere in our daily lives. Yet they remain one of the hardest challenges in robotic manipulation. Why? Because **RGB-D cameras rely on infrared light**, which passes right through transparent surfaces or scatters off reflective ones. The depth map becomes a mess of holes and noise, and the robot "goes blind."

**JARVIS** tackles this problem head-on with a simple insight: instead of trying to fix broken depth data, **give the robot an alternative geometric cue that doesn't depend on depth** — Canny edge masks from RGB images.

### Three Paths, One Goal

| Approach | Method | Platform | Key Innovation |
|----------|--------|----------|----------------|
| **Perception-Driven** | CNN + Kinematics | CoppeliaSim + UR5 | VGG16 transfer learning for cup localization + quintic polynomial trajectory planning |
| **Multi-Modal BC** | Behavior Cloning + Depth Degradation + Edge Prior | ManiSkill + PyTorch | 5-channel input (RGB + degraded depth + Canny edge) compensates for depth sensor failure |
| **RL Grasping** | PPO + Curriculum Learning | PyBullet + FR5 | RL policy trained from scratch for glass cup pick-and-place |

### Key Results at a Glance

| Metric | CNN Localization | Multi-Modal BC |
|--------|:---------------:|:--------------:|
| Accuracy | **0.9912** | — |
| R² Score | **0.996** | — |
| MAE | 1.694 px | — |
| Best Loss (vs Naive BC) | — | **0.1573** (↓ from 0.1592) |

> Edge priors consistently improve convergence stability and final performance under depth degradation.

### Project Structure

```
JARVIS/
├── README.md                         # Bilingual documentation
├── LICENSE                           # MIT License
├── pyproject.toml                    # Pip package config
├── requirements.txt                  # ★ One-click install all dependencies
├── .gitignore / .gitattributes
│
├── .github/workflows/ci.yml          # CI (pytest on Python 3.10/3.11)
├── tests/                            # Unit tests (12/12 passing)
│
├── CNN/                              # UR5 Grasping Demo
│   ├── ur5.py                        #   UR5 kinematics & trajectory planning
│   ├── run_pick_and_place.py         #   One-click evaluation entry
│   ├── coppeliasim_eval.py           #   Evaluation framework (4 presets)
│   ├── coppeliasim_rl_env.py         #   RL environment wrapper (Gymnasium)
│   ├── train_grasp_rl.py             #   PPO grasp parameter tuning
│   ├── evaluate_grasp_rl.py          #   RL model evaluation
│   ├── test_cnn_offline.py           #   CNN offline testing
│   ├── download_coco_cup_subset.py   #   Dataset download utility
│   ├── run_one_click.bat / .ps1      #   Windows one-click launcher
│   ├── machine_learning/             #   Trained Keras model (.h5, 153MB)
│   ├── img/                          #   Train/val/test image dataset
│   ├── src/                          #   CoppeliaSim ZMQ API client
│   └── requirements*.txt            #   Per-module dependency files
│
├── maniskill_bc/                     # ★ Multi-modal BC research (pip installable)
│   ├── model.py                      #   Lightweight CNN policy (5-channel)
│   ├── dataset.py                    #   HDF5 dataset loader
│   ├── observation.py                #   Depth degradation + Canny edge
│   ├── train_bc.py                   #   BC training script
│   ├── evaluate_bc.py                #   Model evaluation
│   ├── run_ablation.py               #   Automated ablation study
│   └── COLAB_WORKFLOW.md             #   Google Colab guide
│
├── FR5_Reinforcement-learning-master/ # FR5 RL Grasping
│   ├── FR_Gym/                       #   Gymnasium environments
│   ├── fr5_description/              #   URDF model & meshes
│   ├── Fr5_train.py / Fr5_test.py    #   Quick train/test entry
│   ├── models/ / logs/               #   Trained models & TensorBoard logs
│   ├── scripts/ / utils/             #   Utility scripts
│   └── artifacts/                    #   Demo GIFs & result figures
│
└── behavior_cloning/                 # BC Quickstart
    └── 1_quickstart_(5)(1).ipynb     #   ManiSkill BC tutorial notebook
```

### Quick Start

#### One-Command Install

```bash
pip install -r requirements.txt
```

#### Prerequisites

- **CoppeliaSim** ≥ 4.x (Edu/Pro) — for UR5 simulation
- **Python** 3.10 (recommended)
- **ManiSkill** ≥ 3.0 — for BC research (optional)
- **PyBullet** — for FR5 RL (optional)

#### UR5 Cup Grasping Demo

```powershell
# One-click launcher (auto venv + install + open CoppeliaSim)
cd CNN
.\run_one_click.bat

# Manual
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements_stable.txt
python run_pick_and_place.py

# Batch evaluation (20 repeated grasps)
python run_pick_and_place.py --episodes 20 --preset default
```

#### Multi-Modal BC Research

```powershell
# Install the maniskill_bc package
pip install -e ".[bc]"

# Convert demo data
python -m maniskill_bc.convert_demos --input-h5 RAW_DEMOS.h5 --output-h5 maniskill_bc/data/converted_demos.h5

# Train multi-modal model
python -m maniskill_bc.train_bc --data-path maniskill_bc/data/converted_demos.h5 --observation-mode multimodal

# Run ablation study
python -m maniskill_bc.run_ablation --data-path maniskill_bc/data/converted_demos.h5
```

#### FR5 RL Grasping

```powershell
cd FR5_Reinforcement-learning-master
pip install -r requirements.txt
python Fr5_train.py --task pick_place --num_envs 4
```

### Core Idea: Multi-Modal Behavior Cloning

```
Raw RGB ──────────────────────────────────────────┐
                                                   ├──► Early Fusion ──► CNN Policy ──► Joint Actions
Depth ──► [Structured Dropout + Gaussian Noise] ──┤         (5,C,H,W)
                                                   │
RGB ──► [Canny Edge Detector] ────────────────────┘
```

1. **Degrade depth during training** — Structured Dropout creates the same holes that transparent objects cause
2. **Extract Canny edges from RGB** — Edges are stable regardless of surface material
3. **Stack into 5-channel input** — RGB(3) + Degraded Depth(1) + Edge Mask(1)
4. **Train with Behavior Cloning** — The policy learns to rely on edges when depth fails

### Ablation Study Design

| Experiment | Input Modality | Purpose |
|------------|---------------|---------|
| **Baseline A** (Oracle) | Clean state/depth | Performance upper bound |
| **Baseline B** (Naive BC) | RGB + Degraded Depth | Lower bound: no edge prior |
| **Ours** (Multi-modal BC) | RGB + Degraded Depth + Edge Mask | Verify edge prior compensates |

### Dependencies

| File | Usage | Key Packages |
|------|-------|--------------|
| `requirements.txt` (root) | All-in-one install | All modules combined |
| `CNN/requirements_stable.txt` | UR5 Demo (recommended) | TensorFlow 2.10, Keras 2.10, OpenCV 4.5 |
| `CNN/requirements.txt` | UR5 Demo (full) | Additional scientific packages |
| `CNN/requirements_maniskill.txt` | ManiSkill BC | PyTorch, ManiSkill 3, h5py |
| `CNN/requirements_rl.txt` | PPO Grasp Tuning | Gymnasium, Stable-Baselines3 |

### Who Is This For?

- **Robotics researchers** — Multi-modal sensor fusion for manipulation
- **Students** — Complete pipeline from classical CV to deep RL
- **Engineers** — Practical grasp planning with CoppeliaSim/PyBullet integration
- **Hobbyists** — Working UR5/FR5 simulation examples

### Known Limitations

- The full UR5 demo requires CoppeliaSim (proprietary); the BC and RL modules use only open-source simulators (ManiSkill, PyBullet)
- The 153MB Keras model uses Git LFS — make sure `git lfs` is installed before cloning
- Tested primarily on Windows; Linux/macOS may need path adjustments in launch scripts

### Acknowledgments

- UR5 grasping demo based on [Allan Almeida's open-source project](https://github.com/allan-almeida/ur5-pick-and-place)
- ManiSkill BC scaffold adapted from [ManiSkill official baseline](https://github.com/haosulab/ManiSkill)
- FR5 RL based on [Prince Wang's FR5 RL project](https://github.com/PrinceWang3416/FR5_Reinforcement-learning)

### Citation

If you use this work in your research:

```bibtex
@misc{jarvis2026,
  title        = {JARVIS: Robust Robotic Grasping via Multi-Modal Behavior Cloning and Reinforcement Learning},
  year         = {2026},
  howpublished = {\url{https://github.com/your-username/JARVIS}},
}
```

### License

Each submodule follows its original license. New code is MIT Licensed.

---

## 中文

### 为什么这个项目重要

透明和反光物体——玻璃杯、塑料瓶、亚克力板——在生活中无处不在，但却是机器人抓取领域最难攻克的难题之一。原因在于：**RGB-D 相机依赖红外光测距**，而红外光会直接穿透透明表面或被反光面散射，导致深度图充满空洞和噪声，机器人瞬间"失明"。

**JARVIS** 用一条简洁思路直面这个问题：与其修复损坏的深度数据，不如**给机器人一个不依赖深度的替代几何线索**——从 RGB 图像提取的 Canny 边缘掩码。

### 三条路线，一个目标

| 路线 | 方法 | 平台 | 核心创新 |
|------|------|------|----------|
| **感知驱动操控** | CNN + 运动学 | CoppeliaSim + UR5 | VGG16 迁移学习杯体定位 + 五阶多项式轨迹规划 |
| **多模态行为克隆** | BC + 深度退化 + 边缘先验 | ManiSkill + PyTorch | 5通道输入（RGB+退化深度+Canny边缘）补偿深度失效 |
| **强化学习抓取** | PPO + 课程学习 | PyBullet + FR5 | 从零训练RL策略完成玻璃杯拾取放置 |

### 核心结果速览

| 指标 | CNN 定位 | 多模态 BC |
|------|:--------:|:---------:|
| 准确率 | **0.9912** | — |
| R² 分数 | **0.996** | — |
| 平均误差 | 1.694 px | — |
| 最优 Loss（对比 Naive BC） | — | **0.1573**（Naive: 0.1592） |

> 边缘先验在深度退化场景下持续提升收敛稳定性和最终性能。

### 核心思路：多模态行为克隆

```
原始 RGB ────────────────────────────────────────┐
                                                  ├──► 早期融合 ──► CNN 策略 ──► 关节动作
深度图 ──► [结构化 Dropout + 高斯噪声] ──────────┤        (5,C,H,W)
                                                  │
RGB ──► [Canny 边缘检测] ────────────────────────┘
```

1. **训练时主动退化深度图** — 结构化 Dropout 模拟透明物体造成的深度空洞
2. **从 RGB 提取 Canny 边缘** — 边缘不受材质影响，始终稳定
3. **堆叠为 5 通道输入** — RGB(3) + 退化深度(1) + 边缘掩码(1)
4. **行为克隆训练** — 策略学会在深度失效时依赖边缘信息

### 消融实验设计

| 实验组 | 输入模态 | 目的 |
|--------|----------|------|
| **Baseline A** (Oracle) | 干净状态/深度 | 性能上界参考 |
| **Baseline B** (Naive BC) | RGB + 退化深度 | 无边缘先验的下界 |
| **Ours** (Multi-modal BC) | RGB + 退化深度 + 边缘掩码 | 验证边缘先验的补偿效果 |

### 依赖说明

| 文件 | 用途 | 核心包 |
|------|------|--------|
| `requirements.txt`（根目录） | 一键安装所有依赖 | 全部模块 |
| `CNN/requirements_stable.txt` | UR5 Demo（推荐） | TensorFlow 2.10, Keras 2.10, OpenCV 4.5 |
| `CNN/requirements.txt` | UR5 Demo（完整版） | 额外科学计算包 |
| `CNN/requirements_maniskill.txt` | ManiSkill BC | PyTorch, ManiSkill 3, h5py |
| `CNN/requirements_rl.txt` | PPO 抓取参数调优 | Gymnasium, Stable-Baselines3 |

### 快速开始

#### 一键安装

```bash
pip install -r requirements.txt
```

#### 环境要求

- **CoppeliaSim** ≥ 4.x（Edu/Pro）— UR5 仿真
- **Python** 3.10（推荐）
- **ManiSkill** ≥ 3.0 — BC 研究（可选）
- **PyBullet** — FR5 RL（可选）

#### UR5 抓杯 Demo

```powershell
cd CNN
.\run_one_click.bat          # 一键启动

# 或手动
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements_stable.txt
python run_pick_and_place.py
```

#### 多模态 BC 研究

```powershell
# 安装 maniskill_bc 包
pip install -e ".[bc]"

python -m maniskill_bc.train_bc --data-path DATA.h5 --observation-mode multimodal
python -m maniskill_bc.run_ablation --data-path DATA.h5
```

#### FR5 强化学习

```powershell
cd FR5_Reinforcement-learning-master
pip install -r requirements.txt
python Fr5_train.py --task pick_place --num_envs 4
```

### 适用人群

- **机器人研究者** — 多模态传感器融合的实操参考
- **学生** — 从传统视觉到深度强化学习的完整流水线
- **工程师** — CoppeliaSim/PyBullet 仿真环境的实用集成
- **爱好者** — 可运行的 UR5/FR5 仿真示例

### 已知局限

- 完整 UR5 demo 需要 CoppeliaSim（商业软件）；BC 和 RL 模块仅依赖开源仿真器（ManiSkill、PyBullet）
- 153MB 的 Keras 模型使用 Git LFS，clone 前请确保 `git lfs` 已安装
- 主要在 Windows 测试；Linux/macOS 可能需要调整启动脚本中的路径

### 致谢

- UR5 抓杯 Demo 基于 [Allan Almeida 的开源项目](https://github.com/allan-almeida/ur5-pick-and-place)
- ManiSkill BC 参考 [ManiSkill 官方基线](https://github.com/haosulab/ManiSkill)
- FR5 强化学习基于 [Prince Wang 的 FR5 RL 项目](https://github.com/PrinceWang3416/FR5_Reinforcement-learning)

### 引用

如果在研究中使用本项目：

```bibtex
@misc{jarvis2026,
  title        = {JARVIS: Robust Robotic Grasping via Multi-Modal Behavior Cloning and Reinforcement Learning},
  year         = {2026},
  howpublished = {\url{https://github.com/your-username/JARVIS}},
}
```

### 许可证

各子模块遵循其原始许可证。新增代码采用 MIT License。
