# 3090 首步 OOM 修正与重启

## 原因与修改

报错发生在交叉熵及反向传播，首个优化器更新尚未完成。PAD/BOS 配置对齐消息不是 OOM 原因；NCCL 清理警告是异常退出后的消息。

原脚本虽然将 prompt 标签设为 -100，但标准 Qwen forward 仍为全部输入位置生成词表 logits，损失实现还将 logits 转成 FP32。这些样本包含数千个输入 token，而有监督答案通常只有几十个 token；不必要的全序列词表张量显著增加显存。NF4 量化权重不能消除这部分占用，8 卡 DDP 也不是将一份模型的显存分摊到 8 张卡。

修正后使用 Qwen3 在 Transformers 4.57.6 已提供的 logits_to_keep 张量接口，仅对答案的预测位置做词表投影。完整输入仍通过 Transformer，包含第一枚答案 token 与 EOS 的监督位置均保留。不同长度样本和 padding 继续按 -100 屏蔽；Trainer 的梯度累计及跨进程 token 归一化路径保留。

没有截断输入，没有修改数据、提示词、答案、训练轮次、LoRA 配置或评分方式，也不需要重跑基座。评估生成路径不变。

实现依据：
- https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen3/modeling_qwen3.py
- https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/trainer.py
- https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/loss/loss_utils.py

## 更新服务器

只需更新服务器 state_understanding 目录中的 run.py，并把新增的 completion_loss.py 放在同一目录。原数据、环境和 configs/3090_8gpu_round1.json 保持不变。

本地有两个小型 CPU 测试，比较标准全序列损失和修正损失的数值、梯度、答案首 token/EOS/padding，以及梯度累计的 token 归一化。不需要下载模型。实际 8 卡 NF4 峰值显存仍以服务器重跑为准。

## 重启

进入服务器原来含 run.py 与 data 的目录，使用一个新输出目录，避免被上次失败留下的 run.json 阻止启动：

```bash
conda activate qwen35
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_ALLOC_CONF=expandable_segments:True

torchrun --standalone --nproc_per_node=8 run.py train \
  --data data \
  --config configs/3090_8gpu_round1.json \
  --output runs/qwen3_8b_v2_round1_memfix
```

expandable_segments 用于减少分配碎片，是辅助项，主要修正是减少无监督位置的 logits。此次从头训练，不使用失败运行作 resume。

训练后沿用 BASELINE_V2_AND_ROUND1.md 的评估命令，将 adapter 路径改为 `runs/qwen3_8b_v2_round1_memfix/adapter`，验证结果写到新目录。仍与原来的 v2 基座对比，不跑测试集。
