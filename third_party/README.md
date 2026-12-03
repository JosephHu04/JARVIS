# third_party

本目录存放**第三方代码**，不是本项目原创。改动前请先看上游许可。

## fr5-reinforcement-learning

- **来源**：https://github.com/PrinceWang3416/FR5_Reinforcement-learning
- **许可**：木兰宽松许可证第 2 版（Mulan PSL v2），见 `fr5-reinforcement-learning/LICENSE`
- **引入方式**：直接复制快照（原目录名带 `-master` 后缀，说明是下载 zip 解压而来）
- **用途**：JARVIS 中 FR5 机械臂的强化学习抓取分支（PPO + PyBullet），README 顶部的三张演示 GIF 也来自这里

### 注意

1. 这份快照**不会**跟随上游更新。如需上游最新代码，请重新拉取或改为 git submodule。
2. 修改本目录下的文件时，注意与上游的差异在升级时会被覆盖。
3. 如后续要长期维护，建议改成 submodule 或直接在 `requirements.txt` 里引用上游包。
