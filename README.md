# AIAA4220 Track 1: MiniGrid DoorKey

本项目比较 MiniGrid DoorKey 的标准 PPO 和 5×5 → 6×6 课程学习。两组各训练种子 `0, 1, 2`，每种子 1,000,000 个环境步。最终策略分别在 6×6 和 8×8 上评估，每个环境每个训练种子使用 100 个固定测试回合。

基线来源：[MiniGrid 官方 PPO 训练教程](https://minigrid.farama.org/content/training/)。环境说明：[DoorKey](https://minigrid.farama.org/main/environments/minigrid/DoorKeyEnv/)。保留教程的三层 2×2 CNN（16/32/64 通道）、128 维特征、`CnnPolicy` 和 `normalize_images=False`。观测为 `ImgObsWrapper` 的局部 7×7×3 object/color/state 编码，并非 RGB 照片；SB3 自动转为通道优先。奖励、动作空间、局部视野及环境默认时间上限均不修改。

## 稳定化复训

第一轮按原仓库方案复现。为处理最后一批缩短及策略漂移的问题，复训的两组都使用 SB3 原生 `PPO`、1,600 步 rollout、64 步 minibatch 和 `target_kl=0.02`。每批固定 25 个 minibatch，每次训练恰好收集 625 个完整 rollout。SB3 根据采样批次检测近似 KL，必要时结束当前 rollout 的优化。采用相同的课程安排、网络、奖励、训练种子和确定性评估。测试种子固定为 `3100000–3100099`，开发种子沿用 `1000000–1000099`。

```bash
python scripts/run_seeds.py --config configs/baseline_stable.json --root runs/stable/baseline --jobs 3
python scripts/run_seeds.py --config configs/curriculum_stable.json --root runs/stable/curriculum --jobs 3
python -m track1.analyze --root runs/stable/baseline --compare-root runs/stable/curriculum --output outputs/stable/comparison
python -m track1.demo --runs runs/stable --output outputs/stable/demo
```

复训在最后一次 PPO 更新前额外保存 `pre_final_update.zip`，并在同一批 6×6 开发地图上比较更新前后的表现。正式指标取更新后的百万步最终模型。两组都使用稳定化设置，组间的主比较仍是 5×5 → 6×6 课程学习。原始基线复现、正式结果和原配置仍可查阅。

复训结果及复现命令见 [results/stable_ppo/README.md](results/stable_ppo/README.md)。第一轮实验证据见 [results/README.md](results/README.md)。

## 环境与安装

正式实验使用 Linux x86-64、Python 3.11.13、Intel Xeon Platinum 8350C 和 PyTorch 2.7.0+cpu。每个进程使用一个 PyTorch CPU 线程。运行时记录精确的依赖版本、设备、Git 提交和源文件哈希。

Linux 安装命令在项目根目录执行。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-linux-cpu.txt
python -m pip install -e . --no-deps
python -m pip check
```

Windows / Python 3.13 可使用原有锁定文件。

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
./.venv/Scripts/python.exe -m pip install -e . --no-deps
```

下文使用激活虚拟环境后的 `python`。也可以在 PowerShell 中把 `python` 替换为 `./.venv/Scripts/python.exe`。

## 快速验证

```bash
python -m pytest -q
python train_minigrid.py --config configs/smoke.json
```

Smoke 配置仅训练 130 步，每次评估 2 个 episode，用于检验两段完整 rollout 加最后两步 rollout、检查点、原始日志、最终评估等流程。其超参数与正式配置不同，**不能作为基线实验结果**。短运行不要求成功率大于零。

运行目录默认禁止覆盖；重复验证时增加 `--output runs/smoke/seed_0_repeat`。

## 正式训练

一个种子：

```bash
python train_minigrid.py --config configs/baseline.json --seed 0
python train_minigrid.py --config configs/curriculum.json --seed 0
```

三个种子。默认顺序执行，服务器可用 `--jobs 3` 并行运行同组种子。

```bash
python scripts/run_seeds.py --config configs/baseline.json --jobs 3
python scripts/run_seeds.py --config configs/curriculum.json --jobs 3
```

也支持课程命令中的 `--env-id MiniGrid-DoorKey-6x6-v0 --algo ppo --total-steps 1000000`。正式配置见 `configs/baseline.json`；默认 PPO 参数与已固定版本 SB3 2.7.0 一致。不要把降低预算或改变参数的开发运行混入正式结果。

**假设。** 5×5 的搜索空间较小，智能体可能更早遇到取钥匙、开门和到达终点的正奖励。预期课程学习会提高 6×6 开发成功率的归一化 AUC。最终 6×6 成功率是课程要求的主指标，8×8 零样本成功率用于观察迁移表现。

课程组前 200,000 步在 5×5 训练，第 200,001 步起切到 6×6，PPO 模型、优化器和更新节奏延续。在边界结束未完成的 5×5 回合时，将其标为截断，PPO 用该回合的末状态估值。训练日志按回合记录地图和课程切换截断，`summary.json` 记录每种地图的训练交互步数。两组使用同一个 6×6 开发集，课程组预热期间也在 6×6 上评估。

预算指单个训练环境实际执行的 `step()` 次数。标准 `PPO.learn()` 可能超出预算，本项目 `BudgetPPO` 仅在末段缩短 rollout，保证训练恰好 1,000,000 步，且末段样本参与优化。默认完整 rollout 为 2,048 步，最后一段为 576 步；这是明确记录的预算处理，不是算法改进。当前实现限定一个训练环境。末段若只剩一个样本会报错，避免归一化异常。

每 50,000 步保存并在 6×6 上评估；中间检查点是达到对应交互步数时、当前 rollout 更新之前的策略。最终检查点在最后一次 PPO 更新之后保存和评估。另有 step=0 初始评估用于 AUC。

训练结束自动用最终策略分别测试 100 个 6×6 和 100 个 8×8 episode，不进行迁移训练，也不依据测试结果选择检查点。开发 seed 列表为 1000000–1000099，测试列表为 2000000–2000099；不同训练种子使用相同评估列表，并保存 `episode_lists.json`。评估为确定性动作，保持 Python / NumPy / PyTorch 随机状态，避免改变后续训练随机序列。

默认开发评估也使用 100 个 episode，因此评估耗时可能明显；训练和评估交互独立计数，分别记录耗时。不要根据最终测试结果调参。

## 独立评估、结果与视频

重新评估最终策略的 8×8 零样本表现：

```bash
python -m track1.evaluate --model runs/baseline/seed_0/checkpoints/final.zip --train-seed 0 --env-id MiniGrid-DoorKey-8x8-v0 --episodes 100 --output outputs/evaluation/seed_0_8x8
```

汇总两组的三个种子，生成逐种子结果、跨种子均值与样本标准差、配对差异及学习曲线。

```bash
python -m track1.analyze --root runs/baseline --compare-root runs/curriculum --output outputs/comparison
python -m track1.demo --runs runs --output outputs/demo
```

演示脚本从评估数据选择两条成功、两条失败轨迹，优先展示不同回合的 6×6 成功和 8×8 失败，并尽量覆盖两组。若最终测试中某类回合不足，可用开发集检查点作为补充。重放时核对成功标记与回合长度，再输出轨迹 JSON、轨迹图和 43 秒 MP4。GitHub 附带的运行数据位于 `results/runs/`，可在上述命令中用其替换 `runs/`。

```bash
python -m track1.analyze --root runs/smoke --output outputs/smoke
```

单独录制一个完整 episode，输出 MP4 和含动作、位置的诊断轨迹 JSON：

```bash
python -m track1.video --model runs/baseline/seed_0/checkpoints/final.zip --episode-seed 2000000 --output outputs/videos/seed_0_episode_2000000.mp4
```

全局地图仅用于视频和事后轨迹分析，策略始终只接收局部观测。根据评估 CSV 中实际成功/失败的 episode seed 选择案例；不要将短运行视频当作学习成功的证明。

TensorBoard：

```bash
python -m tensorboard.main --logdir runs --port 6006
```

## 文件与指标

```text
configs/                 正式基线、课程学习和 smoke 配置
src/track1/              环境、CNN、预算控制、训练、评估、分析、录像
scripts/                 批量种子运行和依赖锁定
tests/                   观测、精确预算、加载、评估可重复性和指标检查
runs/<experiment>/seed_*/
  config.json            实际运行配置
  runtime.json           版本、硬件、命令、Git 信息及代码哈希
  episode_lists.json     固定开发/最终测试 episode seeds
  train.monitor.csv      原始训练 episode 日志
  checkpoints/           中间模型与 final.zip
  evaluations/           每次评估的逐 episode CSV 和汇总 JSON
  learning_curve.csv     开发集成功率、原始回报和成功长度
  logs/                  SB3 CSV、TensorBoard 日志
  summary.json           完成标志、实际训练步数、耗时及最终结果
outputs/                 汇总 CSV、学习曲线 PNG/PDF、视频
results/                 正式实验的逐回合数据、最终权重和结果
```

- 成功率：标准 DoorKey 中是否到达终点，以原始正奖励识别。
- 平均回报：原始环境回报，未添加 intrinsic reward 或 shaping。
- 成功步数中位数：只在成功 episode 上统计；无成功时记为 null。
- AUC：6×6 开发成功率相对训练步数的梯形积分；另给出除以总训练步数的归一化值。
- 达到 80% 的步数：第一个观测到成功率 ≥0.8 的评估检查点；未达到时为 null，不进行插值。
- 不确定性：跨训练种子的样本标准差；单种子不提供标准差。不将多个 episode 当成独立训练种子。
- `training_seconds_excluding_dev` 排除开发评估调用耗时；`total_wall_seconds` 包含训练、评估、保存等整个运行的耗时。

汇总脚本要求各运行除训练种子外配置相同，并拒绝重复种子。输出目录禁止覆盖。模型检查点支持加载、评估；本版本不提供精确断点续训，不能把重新启动训练当成原运行的无缝续接。

## 课程提交与 AI 使用

正式结果及案例说明见 [results/README.md](results/README.md)。团队贡献声明由组员按实际分工填写。

AI 使用披露草稿（由团队按实际使用情况核对）：使用 OpenAI Codex 辅助基线搭建、课程学习实现、测试、服务器运行、统计与可视化代码、结果核验和文档整理。结果来自仓库记录的实际运行。报告应引用 MiniGrid 官方教程及相应代码，组员应核对结果并能解释提交内容。
