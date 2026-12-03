# AIAA4220 Track 1: MiniGrid DoorKey

Python 项目，已实现官方教程 CNN + Stable-Baselines3 PPO 基线，以及训练、评估、逐回合数据、统计、绘图和录像流程。课程学习尚未实现。

基线来源：[MiniGrid 官方 PPO 训练教程](https://minigrid.farama.org/content/training/)。环境说明：[DoorKey](https://minigrid.farama.org/main/environments/minigrid/DoorKeyEnv/)。保留教程的三层 2×2 CNN（16/32/64 通道）、128 维特征、`CnnPolicy` 和 `normalize_images=False`。观测为 `ImgObsWrapper` 的局部 7×7×3 object/color/state 编码，并非 RGB 照片；SB3 自动转为通道优先。奖励、动作空间、局部视野及环境默认时间上限均不修改。

## 当前环境与安装

在项目根目录 `D:\embodied AI` 使用 PowerShell。本机已经建立 `.venv`，Python 3.13.9，复用基础环境中的 PyTorch 2.7.0，其余新增依赖装在 `.venv` 中。无需激活环境，直接调用其 Python 即可。

当前 PyTorch 对 RTX 5060 Ti 的计算架构报告不兼容，因此配置默认 `device=cpu`、一个 PyTorch CPU 线程。CPU 路径已验证。CUDA 可用性标志不代表实际 GPU 算子兼容性；本项目未更改原有 PyTorch。

若需在另一台 Windows 机器建立完全独立的环境，可执行：

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
./.venv/Scripts/python.exe -m pip install -e . --no-deps
```

`requirements-lock.txt` 是本机 Windows / Python 3.13 验证环境的完整项目依赖锁定文件；`pyproject.toml` 列出直接依赖。其他平台或 Python 版本需先确认对应 wheel 可用性。本机为节省重复下载采用 `python -m venv --system-site-packages .venv`，运行时另记录实际版本、设备和源文件哈希。正式实验前将代码提交到 Git，并保存 commit；当前目录尚未初始化 Git 时，commit 字段为 null。

## 快速验证

```powershell
./.venv/Scripts/python.exe -m pytest -q
./.venv/Scripts/python.exe train_minigrid.py --config configs/smoke.json
```

Smoke 配置仅训练 130 步，每次评估 2 个 episode，用于检验两段完整 rollout 加最后两步 rollout、检查点、原始日志、最终评估等流程。其超参数与正式配置不同，**不能作为基线实验结果**。短运行不要求成功率大于零。

运行目录默认禁止覆盖；重复验证时增加 `--output runs/smoke/seed_0_repeat`。

## 正式基线训练

一个种子：

```powershell
./.venv/Scripts/python.exe train_minigrid.py --config configs/baseline.json --seed 0
```

三个种子，顺序执行：

```powershell
./.venv/Scripts/python.exe scripts/run_seeds.py --config configs/baseline.json
```

也支持课程命令中的 `--env-id MiniGrid-DoorKey-6x6-v0 --algo ppo --total-steps 1000000`。正式配置见 `configs/baseline.json`；默认 PPO 参数与已固定版本 SB3 2.7.0 一致。不要把降低预算或改变参数的开发运行混入正式结果。

预算指单个训练环境实际执行的 `step()` 次数。标准 `PPO.learn()` 可能超出预算，本项目 `BudgetPPO` 仅在末段缩短 rollout，保证训练恰好 1,000,000 步，且末段样本参与优化。默认完整 rollout 为 2,048 步，最后一段为 576 步；这是明确记录的预算处理，不是算法改进。当前实现限定一个训练环境。末段若只剩一个样本会报错，避免归一化异常。

每 50,000 步保存并在 6×6 上评估；中间检查点是达到对应交互步数时、当前 rollout 更新之前的策略。最终检查点在最后一次 PPO 更新之后保存和评估。另有 step=0 初始评估用于 AUC。

训练结束自动用最终策略分别测试 100 个 6×6 和 100 个 8×8 episode，不进行迁移训练，也不依据测试结果选择检查点。开发 seed 列表为 1000000–1000099，测试列表为 2000000–2000099；不同训练种子使用相同评估列表，并保存 `episode_lists.json`。评估为确定性动作，保持 Python / NumPy / PyTorch 随机状态，避免改变后续训练随机序列。

默认开发评估也使用 100 个 episode，因此评估耗时可能明显；训练和评估交互独立计数，分别记录耗时。不要根据最终测试结果调参。

## 独立评估、结果与视频

重新评估最终策略的 8×8 零样本表现：

```powershell
./.venv/Scripts/python.exe -m track1.evaluate --model runs/baseline/seed_0/checkpoints/final.zip --train-seed 0 --env-id MiniGrid-DoorKey-8x8-v0 --episodes 100 --output outputs/evaluation/seed_0_8x8
```

汇总三个种子的结果和学习曲线（只有一个种子时也可运行，会如实标记）：

```powershell
./.venv/Scripts/python.exe -m track1.analyze --root runs/baseline --output outputs/baseline
```

Smoke 图表：

```powershell
./.venv/Scripts/python.exe -m track1.analyze --root runs/smoke --output outputs/smoke
```

单独录制一个完整 episode，输出 MP4 和含动作、位置的诊断轨迹 JSON：

```powershell
./.venv/Scripts/python.exe -m track1.video --model runs/baseline/seed_0/checkpoints/final.zip --episode-seed 2000000 --output outputs/videos/seed_0_episode_2000000.mp4
```

全局地图仅用于视频和事后轨迹分析，策略始终只接收局部观测。根据评估 CSV 中实际成功/失败的 episode seed 选择案例；不要将短运行视频当作学习成功的证明。

TensorBoard：

```powershell
./.venv/Scripts/python.exe -m tensorboard.main --logdir runs --port 6006
```

## 文件与指标

```text
configs/                 正式基线和 smoke 配置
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
```

- 成功率：标准 DoorKey 中是否到达终点，以原始正奖励识别。
- 平均回报：原始环境回报，未添加 intrinsic reward 或 shaping。
- 成功步数中位数：只在成功 episode 上统计；无成功时记为 null。
- AUC：6×6 开发成功率相对训练步数的梯形积分；另给出除以总训练步数的归一化值。
- 达到 80% 的步数：第一个观测到成功率 ≥0.8 的评估检查点；未达到时为 null，不进行插值。
- 不确定性：跨训练种子的样本标准差；单种子不提供标准差。不将多个 episode 当成独立训练种子。
- `training_seconds_excluding_dev` 排除开发评估调用耗时；`total_wall_seconds` 包含训练、评估、保存等整个运行的耗时。

汇总脚本要求各运行除训练种子外配置相同，并拒绝重复种子。输出目录禁止覆盖。模型检查点支持加载、评估；本版本不提供精确断点续训，不能把重新启动训练当成原运行的无缝续接。

## 后续研究与课程提交

预留的主要改进为课程学习：前 200,000 步 5×5，后 800,000 步 6×6，模型和优化器延续，总预算不变；本次搭建尚未实现。正式实验需要两组各三个种子、两成功和两失败轨迹、30–60 秒视频、最多六页报告正文，以及团队贡献和 AI 使用披露。

建议的 AI 使用披露草稿（由团队根据实际使用情况核对）：使用 OpenAI Codex 辅助项目结构、基线实现、调试和文档；团队负责逐项验证代码、执行真实实验、分析结果，并能够解释提交内容。官方 CNN 来源应在报告中引用。当前 smoke 输出只是流程验证，不是正式科研结果。
