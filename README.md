# ThermTacVLA

在 Genesis 中构建热触觉抓取场景，生成 task episode，并把数据导出为 LeRobot
格式供 models 微调。代码边界为：

- `sim/`：Genesis 场景、触觉/热觉传感器、接触控制和 task 数据生成。
- `models/`：纯 PyTorch π0.5、LeRobot 微调和推理服务。
- `models/thermal_model/`：已归档的热觉模块，暂不接入 π0.5。

外部 `models/` 已删除。

## sim 结构

```text
sim/
  config.py                 简单 YAML 加载与路径解析
  scene.py                  Genesis 场景构建和 episode reset
  obs.py                    策略观测和特权观测
  episode.py                EpisodeSpec
  sampler.py                确定性 episode 采样
  dataset.py                HDF5 字段契约和 metadata
  episode_recorder.py       逐帧 episode 记录
  recording.py              HDF5 读写
  validate.py               数据和物理一致性校验
  model_env.py              π0.5 7 维动作接入 Genesis 的环境包装
  lift_test.py              lift 任务 WebSocket 闭环评测

  generate.py               所有仿真专家数据的唯一生成入口
  generation/               各 task 的专家管线和随机化预设

  control/                  接近、接触、抓取和 IK 控制
  sensors/                  指尖触觉、温度和指垫布局
  thermal/                  link 温度和热响应
  compat/                   Genesis 兼容补丁
  assets/                   cup/robot 资产和构建校验工具
  configs/                  仿真任务配置
  tools/                    episode 检查、图表和视频工具
```

配置按 scene / object / sensor / task 分层。task YAML 只允许包含任务名、
instructions 列表和成功标准；专家接触位姿与轨迹位于 `sim/control/`，不属于任务定义。

## models 结构

```text
models/
  pi05_model/                纯 PyTorch π0.5 本体
  data/                      LeRobot 数据加载和 transforms
  finetune_new.py            微调入口
  finetune_thermal.py        热觉感知 π0.5 微调入口
  server_policy.py           WebSocket 推理服务
  configs/configs.py         数据集、模型和训练配置
  thermal_model/
    config.py                热觉模型配置
    observation.py           最终在线模型输出容器
    preprocessing.py         12 通道热觉窗口
    model.py                 最终接入 π0.5 的在线热觉模型
    contact_encoder.py       因果接触编码器
    memory_bank.py           接触事件长期记忆
    spatial_memory.py        热空间记忆
    prefix_adapter.py        热觉 prefix 适配
    data/                    预训练数据读取
    encoder_pretraining/     直接使用 ThermalContactEncoder 的预训练工具
    spatial_pretraining/     空间表示、热场 decoder 和辅助头训练
    pi05_training/           热觉损失、冻结阶段和训练适配
    configs/                 热觉模型、预训练和 π0.5 配置
    ARCHITECTURE.md          热觉集成设计
```

普通 π0.5 训练继续使用 `finetune_new.py`，不导入 `thermal_model`。
热觉感知训练使用 `finetune_thermal.py`。

## 数据流

```text
sim/configs + sim/assets
  -> EpisodeSpec
  -> Genesis scene.reset
  -> 受控接近、零宽度夹爪闭合、接触保持、退回/抬升
  -> 100 Hz 热触觉 + 20 Hz 控制/RGB
  -> sim.dataset / sim.recording
  -> datasets/convert_hdf5_to_lerobot.py
  -> models data loader
  -> pi05_model
```

模型侧的单步动作约定为：:

```text
[dx, dy, dz, drot_x, drot_y, drot_z, gripper_width]
```

[model_env.py](/home/ca/TTVLA/sim/model_env.py:1) 把动作作用到当前 TCP 位姿，
通过 IK 控制机械臂，并把 7 个关节角和夹爪宽度组成 8 维 state。它同时维护
模型所需的 25 帧、12 通道热触觉窗口：

```python
env = GenesisModelEnv(
    "sim/configs/tasks/lift.yaml",
    split="train",
)

observations = env.reset(index=0)
next_observations, done, info = env.step(action_7d)
```

models 闭环评测：

```bash
# 终端 1：在 models 环境中启动模型服务
cd models
python server_policy.py \
  --config_name your_config \
  --checkpoint_dir /path/to/checkpoint \
  --num_sample_steps 10 \
  --port 8000

# 终端 2：在 Genesis 环境中执行闭环
cd ..
python -m sim.lift_test \
  --host 127.0.0.1 --port 8000 \
  --split train --start 0 --episodes 10 \
  --replan-steps 5 \
  --output datasets/lift_test_eval.json
```

`--replan-steps 5` 表示每次模型推理得到一个 action chunk 后只执行前 5 步，
然后用最新观测重新推理。`--num_sample_steps` 是服务端 flow-matching
去噪采样步数，不是评测客户端参数。评测成功标准只读取 task YAML 的
`success` 字段，不能在命令行覆盖。

热觉策略服务需要在相同命令中启用热觉模型：

```bash
python server_policy.py \
  --config_name thermal_lift_mix_lora \
  --checkpoint_dir /path/to/thermal_checkpoint \
  --enable_thermal \
  --port 8000
```

启用后，每个请求必须包含：

```text
observation.thermal_window              [25,12] float32
observation.thermal_window_time_mask    [25]    bool
```

每个 episode 的第一次请求额外发送：

```text
thermal_reset_memory: true
```

用于清空服务端接触 MemoryBank。响应会额外包含：

```text
thermal.contact_probability
thermal.contact_temp_c
thermal.contact_temp_logvar
thermal.thermal_prefix_norm
```

`sim/lift_test.py` 已自动发送热窗口，并在每个新 episode 首次推理时请求重置。

## 环境

```bash
conda activate tempvla
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
```

π0.5 训练使用：

```bash
conda activate tempvla_pi05
```

HDF5 转 LeRobot v3 的数据转换使用：

```bash
conda activate tempvla
python -m pip install "lerobot==0.4.4"
```

项目使用 Python 3.11，不使用 `.venv`。

## task 数据生成

所有 task 使用同一个生成入口：

```bash
python -m sim.generate \
  --task sim/configs/tasks/lift.yaml \
  --split train \
  --out datasets/
```

校验：

```bash
python - <<'PY'
from sim.validate import validate_directory

issues = validate_directory("datasets/lift/train")
print(issues or "0 issues")
PY
```

检查单个 episode：

```bash
python -m sim.tools.inspect_episode \
  datasets/lift/train/<episode_id>.hdf5
```

检查关节限位余量：

```bash
python -m sim.tools.check_joint_limits \
  datasets/lift/train \
  --arm-margin-rad 0.10 \
  --finger-margin-m 0.002 \
  --json datasets/lift/joint_limits.json
```

任务可以在多个 scene 和多个 object 中选择，构造数量由 YAML 的 `num` 控制：

```yaml
scene_config:
  path:
    - sim/configs/scene/scene_a.yaml
    - sim/configs/scene/scene_b.yaml
  num: [100, 50]
```

```yaml
objects:
  target:
    path:
      - sim/configs/objects/cup_on_table/cup_normal.yaml
      - sim/configs/objects/cup_on_table/cup_hot.yaml
    num: [1, 2]
  support: sim/configs/objects/cup_on_table/red_box.yaml
```

含义：

- `scene_config.num[i]` 是第 i 个 scene 的构造次数。
- `objects.<role>.num[j]` 是该 scene 下第 j 个 object choice 的构造次数。
- scene 和 object 的计数相乘。
- 多个 object role 存在时使用笛卡尔组合。
- instruction 不参与数量乘积，而是轮询分配给该组合的 episode。

更一般的总数：

```text
sum(scene_num × product(selected_object_nums))
```

生成普通 lift 数据：

```bash
python -m sim.generate \
  --task sim/configs/tasks/lift.yaml \
  --split train \
  --start 0 \
  --out datasets/
```

专家失败但已完成采样的 episode 也会保存，文件名和内部
`episode_id` 都追加 `_false`，例如 `lift_000003_false.hdf5`。

HDF5 转为 LeRobot：

```bash
python datasets/convert_hdf5_to_lerobot.py \
  --source datasets/lift/train \
  --root datasets/lerobot/lift \
  --repo-id thermtacvla/lift \
  --fps 20 \
  --overwrite
```

生成热安全探索+抓取数据：

```bash
python -m sim.generate \
  --task sim/configs/tasks/lift_thermal.yaml \
  --split train \
  --start 0 \
  --out datasets/
```

热觉 scene 通过 object choice 覆盖 cool、hot 和 hot-handle 三类 cup。
专家先按普通 lift 的方式抓 `upper`，接触稳定后保持 0.5 秒并读取指尖温度：
第一次判断在接触 0.5 秒后进行：低于 40°C 直接抬升；超过 50°C 松开并
切换到下一个候选；40–50°C 再保持 0.5 秒复测，复测超过 45°C 才切换，
否则抬升。候选顺序为
`upper → handle（资产存在时）→ middle → lower`，全部流程和阈值由
`lift_thermal.yaml` 的 `expert` 字段控制。
任务成功标准由 `success` 控制：`lift` 只检查 `min_lift_height_m`；
`lift_thermal` 在达到该高度的同时，还要求两个指尖传感器中的最高读数
不超过 `success.temperature`（当前为 45°C）。
handle 抓取点不在任务配置中手填，而是从 `handle` link 的视觉网格自动
计算局部几何中心；预插入位置由该中心沿杯子径向向外偏移
`handle_pre_dist_m`。
middle/lower 杯壁抓取也由 handle 的相对方向计算：先从杯轴指向 handle
中心的相对角出发，选择其精确对侧（`+pi`），再对预插入方向增加
`[-0.2, 0.2) rad` 的确定性扰动；TCP 从对侧径向朝向杯轴。
`upper` 使用普通 lift 的竖直接近，不做 TCP 对齐。切换到 `handle` 时，
专家先在杯口松开后竖直抬高 3cm，再沿原路径退回预插入点和上方；在安全
高度完成 TCP 从竖直到水平的闭环对齐后，移动到预插入位置上方、下降到
预插入位置并水平插入。`handle → middle` 同样先返回上方并重新完成方向
转换；`upper → handle` 和 `handle → middle` 各自使用单条连续 waypoint
和一次 IK 规划。`middle → lower` 松开夹爪后使用一条连续向下轨迹。

修改 `path/num` 后无需修改生成命令。`--start` 是整个 task 的
首个 episode 编号；episode ID 会跨 scene/object 组合连续递增，而
每个组合仍从 `--start` 开始使用各自独立的采样索引。

## 热编码器

生成 12 通道派生数据：

```bash
cd /home/ca/TTVLA

PYTHONPATH=models python -m thermal_model.encoder_pretraining.prepare_dataset \
  --source /path/to/source_hdf5 \
  --dataset /path/to/dataset_config.yaml \
  --out datasets/thermal_encoder \
  --overwrite
```

90 个 episode 会生成 360 个接触组和 360 个非接触组。每组 51 帧
（100 Hz 下 0.51 s），从组内切出 25 个长度为 25 的窗口，共 18000 个窗口。
所有窗口均为真实采样，`mask` 全为 True；非接触组只训练接触有效性。

训练：

```bash
PYTHONPATH=models python -m thermal_model.encoder_pretraining.train \
  --config thermal_model/configs/encoder_pretraining.yaml \
  --data-root datasets/thermal_encoder \
  --out datasets/thermal_encoder/thermal_encoder.pt
```

评测：

```bash
PYTHONPATH=models python -m thermal_model.encoder_pretraining.evaluate \
  datasets/thermal_encoder/thermal_encoder.pt \
  --data-root datasets/thermal_encoder \
  --splits validation test
```

空间热觉预训练：

```bash
PYTHONPATH=models python -m thermal_model.spatial_pretraining.prepare_dataset \
  --source datasets/thermal_encoder \
  --raw-source /path/to/source_hdf5 \
  --task /path/to/task.yaml \
  --out datasets/thermal_spatial \
  --overwrite

PYTHONPATH=models python -m thermal_model.spatial_pretraining.train \
  --config thermal_model/configs/spatial_pretraining.yaml \
  --data-root datasets/thermal_spatial \
  --out datasets/thermal_spatial/runs/thermal_spatial.pt \
  --memory-mode full

PYTHONPATH=models python -m thermal_model.spatial_pretraining.evaluate \
  datasets/thermal_spatial/runs/thermal_spatial.pt \
  --data-root datasets/thermal_spatial \
  --memory-mode full
```

空间预训练加载 `thermal_encoder.pt`，默认冻结接触编码器，只训练
`ContactTokenBuilder`、`ThermalSpatialMemory` 和辅助 `SpatialFieldDecoder`。
辅助头实现位于 `thermal_model/spatial_pretraining/`，最终在线模型不持有它们。
训练按 `episode_offsets` 逐条运行完整 episode，按时间顺序更新 MemoryBank；
不同长度 episode 在同一 batch 内 padding，并用 mask 排除。
训练或评测传 `--memory-mode current` 可关闭历史 MemoryBank，只使用当前
contact token，用于 full/current 消融。
`thermal-spatial-v2` 额外保存每个窗口末端的 `contact_valid` 和
`contact_region`。默认只对当前接触区域的查询点计算 MSE，并把 current token
显式加入 SpatialMemory 输入。
评测会额外输出 `current`、`seen`、`unseen` 三类区域的样本数、MAE 和
RMSE，用于比较 full-memory 与 current-only。

先用 current-only 训练基础空间映射，再加载该 checkpoint 训练 full-memory：

```bash
PYTHONPATH=models python -m thermal_model.spatial_pretraining.train \
  --config thermal_model/configs/spatial_pretraining.yaml \
  --data-root datasets/thermal_spatial \
  --out datasets/thermal_spatial/runs/with_memory_v2.pt \
  --init-checkpoint datasets/thermal_spatial/runs/current_only_v2.pt \
  --memory-mode full \
  --field-loss mse \
  --epochs 20 \
  --batch-size 2 \
  --lr 0.0001
```

温度 `logvar` 使用有界 sigmoid 参数化：`[-4, 3]`。对应温度标准差约为
`0.135～4.48°C`，loss 中不再使用会把梯度截断的固定 `clamp`。

## models 微调

```bash
cd /home/ca/TTVLA/models
python finetune_new.py --config_name your_config
```

热觉感知 π0.5：

```bash
PALIGEMMA_TOKENIZER_PATH=/path/to/paligemma_tokenizer.model \
python finetune_thermal.py \
  --config_name thermal_lift_mix_lora
```

该入口从 LeRobot 数据读取 25×12 热窗口和 Pi0.5 的 8 维 state。
热觉网络直接学习 ``contact latent + state -> contact token -> spatial token``，
不使用机器人 URDF、指尖位置、法向或正向运动学。

`thermal_lift_mix_lora` 对应的数据目录、norm stats、LoRA、训练步数和
基础 Pi0.5 权重路径在 `models/configs/configs.py` 中定义。

如需加载单独的 `ThermalContactEncoder` 预训练权重，在
`thermal_lift_mix_lora` bundle 中设置：

```python
"thermal_encoder_weight_path": "/path/to/thermal_encoder.pt",
```

该文件可以是 encoder 预训练生成的 `{"model": state_dict, ...}`，也可以是
包含 `contact_encoder.*` 的旧空间预训练 checkpoint；后者只加载接触编码器，
不会加载与 state-only 模型不兼容的旧几何 builder。
