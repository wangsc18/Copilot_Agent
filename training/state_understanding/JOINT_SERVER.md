# 状态与操作联合理解：服务器运行包

单个 Qwen3-8B + 单个 LoRA adapter，混合学习状态理解、操作理解及联合观察。
不需要在服务器安装 X-Plane，也不修改当前在线 agent。

## 1. 包内内容

- `run.py`、`common.py`、`protocol.py`、`joint_protocol.py`：数据检查、训练与评估。
- `completion_loss.py`：保留此前的仅回答位置计算 logits/loss 的显存优化。
- `configs/3090_8gpu_joint_v1.json`：8 张 RTX 3090 的联合训练配置。
- `requirements.txt`：对应现有 qwen35 环境版本，不要求重装。
- `data/`：训练 3,592 条、验证 532 条、测试 216 条，以及来源和样例。
- `results/api_joint_validation_v1/`：本地 API 验证基线，包含逐题输出、错误及分组指标。
- `JOINT_DATASET.md`：观察协议、标签含义和数据边界。

不包含模型权重、原始录音视频、API 密钥或 `.env`。
已经生成好的 JSONL 可直接训练，不依赖原始 Windows 采集目录；provenance 中的路径仅用于回查来源。

## 2. 解压到新目录

在 `/data/wsc/data/Agent` 下执行，避免覆盖前面的实验：

```bash
unzip state_understanding_server_joint_v1.zip -d joint_v1
cd joint_v1/state_understanding
conda activate qwen35
export MODEL=/data/wsc/data/Agent/models/Qwen3-8B
export HF_HUB_OFFLINE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

配置中的 `model` 已使用上面的本地权重路径。若实际目录不同，需要同时修改配置和 `MODEL`。
使用原始 Qwen3-8B 训练，不加载之前的 adapter；原有状态题已经保留在混合训练集中。
现有环境能正常运行就跳过安装。仅缺依赖时才先看安装计划：

```bash
python -m pip install --dry-run -r requirements.txt
```

不要加 `--upgrade` 或 `--force-reinstall`，不要为本实验替换现有 CUDA/PyTorch 环境。

## 3. 先检查真实 token 长度

```bash
python run.py audit --data data --model "$MODEL" \
  --max-length 8192 --output results/joint_data_audit.json
```

联合输入比原来更长，本地尚未用服务器 tokenizer 验证长度。
若 audit 报超长，先停止，把具体样本 ID 和长度反馈回来；不要截断数据或跳过错误继续训练。
推理还需要为生成预留 384 tokens，因此后续 evaluate 会另外检查 prompt + 384 是否超过 8192。

## 4. 跑新的未微调基线

```bash
CUDA_VISIBLE_DEVICES=0 python run.py evaluate \
  --data data --model "$MODEL" --quantization nf4 \
  --split validation --max-length 8192 --max-new-tokens 384 \
  --output results/qwen3_8b_base_joint_validation_v1
```

旧的 352 条状态题和此前输入相同，但完整验证集新增了 180 条题，故本次跑完整的 532 条基线。
不要把新总分与旧 352 条总分直接比较。API 已在本地跑这份验证集，不需要在服务器重复调用。

## 5. 混合数据微调

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc_per_node=8 run.py train \
  --data data --config configs/3090_8gpu_joint_v1.json \
  --output runs/qwen3_8b_joint_v1
```

当前配置：NF4、LoRA rank 16 / alpha 32、学习率 1e-4、1 epoch、有效 batch size 32。
数据量增加后训练步数相应增加，不沿用之前实验的用时估计。
若运行目录已经存在且非空，请改用新的输出目录，不覆盖旧实验。

## 6. 评估微调结果并对比

```bash
CUDA_VISIBLE_DEVICES=0 python run.py evaluate \
  --data data --model "$MODEL" --quantization nf4 \
  --adapter runs/qwen3_8b_joint_v1/adapter \
  --split validation --max-length 8192 --max-new-tokens 384 \
  --output results/qwen3_8b_joint_validation_v1

python run.py compare \
  --baseline results/qwen3_8b_base_joint_validation_v1 \
  --finetuned results/qwen3_8b_joint_validation_v1 \
  --output results/joint_comparison_v1.json
```

`compare` 比较同一基座的本地模型，不直接接受 API 目录。API 的逐任务指标见包内 report/metrics。
请回传本地 base 和微调后的两个结果目录，以及 comparison JSON。
重点比较原有 7 类状态任务有无退步，以及新增操作变化、操作先后和联合观察是否改善。
验证集没有按钮命令通道，不能用该验证集评价 control_command 能力。

## 7. 测试集继续保留

本轮只使用 validation 做开发和方案选择，216 条 test 暂不调用模型。
等方案确定后，再用 test 做最终对比。操作先后标签仅是采集时间顺序，
不等于因果、最优操纵策略或对自动驾驶执行成功的确认。
