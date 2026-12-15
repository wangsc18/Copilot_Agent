# v2 基座结果与第一轮微调

## 结论

可以开始一轮 Qwen3-8B QLoRA 试验。当前基座能较好读取单个当前值，但时序判断、目标差值、缺失信息处理和任务输出格式仍有明显问题。先用已经冻结的 v2 数据训练 1 epoch，观察实际增益；本轮不再改提示词、标签、评分器或采样权重，也不运行测试集。

训练的是 `过去状态摘要 + 当前仪表 + 问题 -> 简短回答 + facts`，不是 summarizer、Jev、自动驾驶或飞行策略。基础权重冻结，仅训练注意力与 MLP 投影层的 LoRA。

## 本次对照

来源：

- Qwen：`training/state_understanding/results/{run.json,metrics.json,predictions.jsonl}`。
- API：`outputs/state_understanding/api_validation_v2_final/{run.json,metrics.json,predictions.jsonl}`。
- 标签与分组：`outputs/state_understanding/vr_v2/provenance.jsonl`。

两组均为 `state-qa-v2` / `state-qa-v2-explicit-keys`，352 个样本 ID、问题及 expected 标签完全一致，无重复或漏题；Qwen 逐条评分用当前评分器重算，与保存分数一致。

Qwen 为本地 `/data/wsc/data/Agent/models/Qwen3-8B`，RTX 3090 单卡 NF4、未加载 adapter、greedy decoding、非思考模式、最多 384 个输出 token。API 配置名为 `deepseek-v4-flash`，返回模型名为 `deepseek-flash`，关闭思考、temperature=0、最多 384 个输出 token。

### 必要事实匹配率

分子为 status 和本题所有必要事实槽均匹配的题目数；数值使用已有评分容差。额外字段另计格式问题，不能将这项分数解释为所有自然语言断言均正确。

| Task | N | Qwen3-8B | API |
| --- | ---: | ---: | ---: |
| Current reading | 89 | 82 / 89 (92.1%) | 89 / 89 (100.0%) |
| Net change | 45 | 19 / 45 (42.2%) | 36 / 45 (80.0%) |
| Extrema and timing | 40 | 26 / 40 (65.0%) | 27 / 40 (67.5%) |
| Temporal pattern | 43 | 14 / 43 (32.6%) | 38 / 43 (88.4%) |
| Peak order | 45 | 14 / 45 (31.1%) | 32 / 45 (71.1%) |
| Target gap | 45 | 0 / 45 (0.0%) | 45 / 45 (100.0%) |
| Navigation validity | 45 | 0 / 45 (0.0%) | 45 / 45 (100.0%) |
| Overall | 352 | 155 / 352 (44.0%) | 312 / 352 (88.6%) |

Qwen 格式完全合规 228/352 (64.8%)；API 为 278/352 (79.0%)。Qwen 有 14 个非法 JSON，其中目标差值 11 个、净变化 3 个，例如把 `2700.746-3000` 算式直接写成 JSON 数值。两组均无输出截断。

在“必要事实匹配且未检出文字矛盾”的口径下，Qwen 为 155/352，API 为 311/352。两者均通过 149 条，仅 API 通过 162 条，仅 Qwen 通过 6 条，两者均失败 35 条。该口径只检查部分明确文字表达，不是完整自由文本语义准确率。

Qwen 生成时延 P50/P95 为 4.45/8.17 秒；API 请求时延为 0.91/1.34 秒。前者为单卡 NF4 的 generate，后者含网络与服务端排队，不是同硬件速度对比。

### 不只是格式问题

- `...:257:3:target_gap`：高度 2007.889 ft、目标 6000 ft，应为低 3992.111 ft；Qwen 回答“比目标高，差5英尺”。45 条差值题中只有 34 条可解析 JSON，其中只有 3 条 difference 数值在 5 ft 容差内，relation 正确 22 条。不是单纯少写 target 字段。
- `...:308:3:navigation`：NAV2 有效性信息缺失，Qwen 却回答信号无效并标为 known。45 条导航题全为未知信号，Qwen 全部输出 known，不能据此推断它对正常 NAV/VOR/ILS 操作的全面表现。
- 峰值题中 39 条适合实际比较顺序，Qwen 的 order 正确 20 条；有 15 条虽然两个峰值时间均在 1 秒容差内，却把先后顺序判错。这说明抄到时间戳不等于理解时间顺序。
- `...:1630:0:current`：问坡度角 -1.784 deg，Qwen 却给了俯仰 pitch_deg=1.18。这是通道选择错误。
- 113 条信息缺失题中 Qwen 必要事实完全正确 33 条，API 为 92 条。缺失信息处理是本轮需要单独观察的能力。

上述缩写 ID 的共同前缀为 `20260907-154819-590-clip-001`，完整原文在 predictions.jsonl。

## 训练分布的限制

训练集为 1,889 条、11 个 session；验证集为 352 条、1 个 session。窗口有重叠，题目不是独立飞行任务。训练集中 unknown 为 119/1889 (6.3%)，验证集为 113/352 (32.1%)，存在采集版本与缺失率的分布差异。

| Label | Train | Validation |
| --- | ---: | ---: |
| NAV valid / invalid / unknown | 171 / 70 / 11 | 0 / 0 / 45 |
| Peak altitude first / roll first / together / not applicable | 9 / 47 / 4 / 199 | 19 / 17 / 3 / 6 |
| Trend rise then fall / fall then rise | 3 / 8 | 5 / 2 |
| Trend complex | 35 | 8 |

因此不预先承诺提升幅度，也不把 NAV 分数提升直接解释为掌握仪表使用。第一轮保持数据不变，先确认现有监督能带来多少增益。如果主要短板仍是这些少样本类别，再从训练 session 补充相应片段或做仅限训练集的增强；不把验证题搬入训练集，也不改标签来提高分数。

## 第一轮配置

新增 `configs/3090_8gpu_round1.json` 使用已确认存在的服务器本地模型路径。其余沿用现有 8 卡预设：NF4 QLoRA、BF16 计算、LoRA r=16 / alpha=32 / dropout=0.05、学习率 1e-4、1 epoch。每卡 batch=1，梯度累计 4 次，有效 batch=32，预计约 60 次优化器更新。只训练 assistant 答案 token，不训练输入和 padding。

这是一轮验证，不一次运行多个学习率或多轮组合。无需重新安装依赖。这里没有修改 `run.py` 或训练数据，原 v2 服务器包可以直接使用。

## 在服务器执行

把新增的 `configs/3090_8gpu_round1.json` 放到服务器本轮 v2 目录的 configs 下，进入含有 `run.py` 和 `data` 的目录。保持原基座结果不动。

```bash
conda activate qwen35
export HF_HUB_OFFLINE=1
export MODEL=/data/wsc/data/Agent/models/Qwen3-8B
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

torchrun --standalone --nproc_per_node=8 run.py train \
  --data data \
  --config configs/3090_8gpu_round1.json \
  --output runs/qwen3_8b_v2_round1
```

若当前已设置 CUDA_VISIBLE_DEVICES，确认是准备使用的 8 张卡；不要将该目录改为旧 v1 数据。v2 基座已经完成，本轮不必再次重跑基座。

训练完毕后，在同一环境单卡评估 adapter：

```bash
CUDA_VISIBLE_DEVICES=0 python run.py evaluate \
  --data data --model "$MODEL" --quantization nf4 \
  --adapter runs/qwen3_8b_v2_round1/adapter \
  --split validation \
  --output results/qwen3_8b_round1_validation_v2

BASE=results/qwen3_8b_base_validation_v2
python run.py compare \
  --baseline "$BASE" \
  --finetuned results/qwen3_8b_round1_validation_v2 \
  --output results/round1_comparison_v2.json
```

BASE 沿用上次命令的服务器路径，必须指向本次 352 条基座结果所在目录，里面有 run.json、metrics.json、predictions.jsonl。若你移动过它，修改 BASE，不要指向另一个模型或 v1 结果。

训练过程的 loss 和记录会写入 `runs/qwen3_8b_v2_round1/history.json`、`train_metrics.json`、`run.json`，权重在 adapter 下。把上述三个小文件、微调后的验证结果目录和 comparison JSON 返回即可分析，不需要传回原始基座权重。

## 如何决定下一步

1. 首先比较同一 352 条题目的逐题变化和分任务事实正确率，不以训练 loss 下降代替效果。
2. 单独看目标差值、趋势、峰值顺序、unknown 处理；格式分提高但这些能力不改善，不能算完成目标。
3. 确认原本 82/89 的当前读数能力没有明显退步，并检查新出现的文字矛盾。
4. 对照同一单卡 NF4 的基座时延与输出 token。LoRA 不减少模型规模，不承诺自动变快。
5. 第一轮结果出来后再决定增加 epoch 或补齐训练类别。最终方案选定后才用留出的测试集做一次基座/adapter 对比。

本轮不将 adapter 直接接管在线飞行规划。它没有接受工具调用、特情策略、技能组合或人机协作的监督；状态问答提升需与这些能力区分。
