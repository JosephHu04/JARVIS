# third_party

本目录**不存放第三方代码**，只保留依赖说明。

## fr5-reinforcement-learning（未随仓库分发）

- **上游**：Prince Wang 的 FR5 Reinforcement-learning 项目
- **许可**：木兰宽松许可证第 2 版（Mulan PSL v2）
- **用途**：README 中「RL Grasping / FR5 强化学习」分支所需的仿真环境（PPO + PyBullet + FR5 机械臂描述）
- **状态**：该上游项目的 GitHub 仓库现已无法访问；本仓库也**不再分发**其代码副本

### 为什么移除

这份副本原本是 111MB 的整包快照（大头是 `fr5_description/meshes/` 里的 URDF 网格模型），既不跟随上游更新，也让仓库体积失控。按 Mulan PSL v2 的要求，**保留署名与许可证说明即可**，并不要求再分发代码本身。

### 如何恢复

如果你手上有上游副本：

```bash
git clone <你的副本地址> third_party/fr5-reinforcement-learning
```

放入后请**保留其原有 LICENSE 文件**（Mulan PSL v2），并在 README 的 Acknowledgments 中维持署名。
