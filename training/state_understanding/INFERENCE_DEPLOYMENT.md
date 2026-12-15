# 推理部署对照 v1

## 本次改动

这是现有 `state_understanding` 服务器目录的增量更新，不含数据和模型权重。
继续使用已经可用的 `qwen35` 环境，不需要安装或升级依赖，不需要重新训练。
现有 `run.py train` 和 `run.py evaluate` 的默认行为不变。

先在完全相同的少量输入上比较四种部署方式：

| 模式 | 基座 | LoRA | 对照意义 |
| --- | --- | --- | --- |
| `nf4_default` | NF4，BF16计算 | PEFT默认精度，不合并 | 复现当前加载路径 |
| `nf4_bf16_adapter` | NF4，BF16计算 | 显式转换为BF16，不合并 | 隔离适配器精度影响 |
| `bf16_adapter` | 原始BF16 | BF16，不合并 | 在相同适配器精度下比较基座计算方式 |
| `bf16_merged` | 原始BF16 | BF16，合并到基座 | 与上一行比较独立LoRA路径的影响 |

BF16模式更占显存，不承诺一定快于NF4。合并只在内存中进行，不修改原始权重、adapter或训练结果。
不向NF4基座直接合并；BF16与NF4的数值可能不同，需要同时检查输出。

## 上传与运行

将增量包解压并覆盖到已有 `/data/wsc/data/Agent/state_understanding/` 目录，
使 `benchmark_inference.py` 与 `run.py` 位于同一层，保留原来的 `data/`、`runs/`、`results/`。
例如压缩包位于 `/data/wsc/data/Agent/`：

```bash
cd /data/wsc/data/Agent/state_understanding
unzip -o ../state_understanding_inference_deployment_v1.zip
conda activate qwen35
export MODEL=/data/wsc/data/Agent/models/Qwen3-8B
export ADAPTER=runs/qwen3_8b_partner_prompt_v4/adapter
CUDA_VISIBLE_DEVICES=0 python -u benchmark_inference.py \
  --data data --model "$MODEL" --adapter "$ADAPTER" \
  --output results/inference_deployment_v1
```

`ADAPTER`必须指向实际的v4适配器目录；GPU 0有其他任务时换一张空闲卡。
不要用 `torchrun`。这里测的是单请求延迟，不是8卡训练吞吐。
默认每种模式仅生成3条回复：当前值、同期响应、5秒预测各1条，共12次生成。
样本按输入token长度选择，各模式使用完全相同的ID、token输入、greedy设置和1024生成预算。
不会硬截短回复，也不会修改提示词、标签、评分器或读取测试集。
加载/合并模型的耗时不计入回复延迟。

每种模式在独立进程中运行并释放GPU。若BF16显存不足，会记录`oom`并继续其余模式；
部分模式失败时脚本最终返回非零退出码，但已完成的结果保留。
重跑时换一个`--output`目录，或省略该参数以自动生成带时间的目录。
只补跑某一种模式时，可使用：

```bash
CUDA_VISIBLE_DEVICES=0 python -u benchmark_inference.py \
  --data data --model "$MODEL" --adapter "$ADAPTER" \
  --modes bf16_merged --output results/inference_deployment_merged_only
```

## 结果怎么看

- `selection.json`：固定样本ID、实际输入token、参考答案和配置；参考答案仅用于评分，不输入模型。
- `comparison.json`：四种方式的汇总对照，包括相对于当前方式输出完全相同的条数。
- `<mode>/run.json`：实际LoRA精度、存储精度、模型/生成cache配置、预热期间实际返回cache的记录、依赖版本、GPU与显存快照。
- `<mode>/predictions.jsonl`：逐条原文、相同评分器的结果、输入/输出token数和分阶段耗时。
- `<mode>/summary.json`：完成情况；若失败，包含失败阶段和原因。

重点比较以下字段：

1. `latency_s`：GPU输入已准备好之后，到完整生成结束的wall time，与旧脚本范围一致，不含加载、tokenization和语音环节。
2. `first_token_latency_s`：从生成开始到第一个token就绪的CUDA事件耗时，包含预填充和首次解码，不是网页收到流式文字的网络延迟。
3. `decode_tokens_per_second`：第一个token之后的生成速度，不能用总token数除总耗时替代。
4. `input_tokens`、`generated_tokens`：总耗时变化可能来自输出长度变化，需要一起比较。
5. `adapter_elements_by_dtype`、`warmup_cache_trace`：确认BF16转换、合并和KV cache实际生效。
6. `peak_reserved_GiB`：显存峰值；`nvidia-smi`前后快照用于发现设备上已有的其他负载，不是全程GPU利用率采样。

计时用CUDA事件标记首token，不逐token复制回CPU，不通过强制流式同步拖慢生成。
3条样本只是部署探针，其分数不能当作验证集准确率，当前汇总中位数也不是完整验证集P50。
把整个结果目录传回即可进一步判断瓶颈。

## 确认部署方式后如何跑原评估

先看小样本结果，再决定是否重跑完整验证集。下面是BF16合并模式的完整验证命令，
不是本次首次排查必须执行的步骤：

```bash
CUDA_VISIBLE_DEVICES=0 python -u run.py evaluate \
  --data data --model "$MODEL" --adapter "$ADAPTER" \
  --quantization none --adapter-dtype bf16 --merge-adapter \
  --split validation --max-new-tokens 1024 --max-length 8192 \
  --output results/qwen3_8b_partner_v4_bf16_merged_validation
```

若选择NF4加BF16适配器，则改用`--quantization nf4 --adapter-dtype bf16`，不传`--merge-adapter`。
这些选项不更改训练和预测任务，也不会自动接入在线agent。
回到原推理方式只需不传新增的两个选项，继续使用`--quantization nf4`。
