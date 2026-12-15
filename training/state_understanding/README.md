# 状态理解微调：服务器运行包

> **当前版本为 state-qa-v2。先阅读 [V2_RERUN.md](V2_RERUN.md)。**
> 修正了任务定义、监督标签和评分，训练/验证/测试为 1889/352/117 条。
> 先重跑 API 和本地基座的 v2 验证集，再决定微调。旧版结果不能与 v2 直接算作微调收益。

## 1. 这次到底训练什么

```mermaid
flowchart LR
    A[Recorded flight state] --> B[Deterministic summarizer]
    B --> C[Past 10s and 30s evidence]
    C --> D[Qwen3-8B with LoRA]
    E[State question] --> D
    D --> F[Brief answer and grounded facts]
```

训练的是 **顶层 Qwen3-8B 读取摘要后的状态问答能力**。基础权重冻结，仅更新注意力与 MLP 中的 LoRA 适配器。不是训练 summarizer，不是训练 Jev，也不是训练自动驾驶或 state-control 模型。

现有 summarizer 是程序：根据采样计算读数、净变化、极值、发生时间和分段趋势。保留它可以精确计算、回溯证据。当前微调的目的，是减少下游模型把“净上升”误读成“始终上升”、弄反先后顺序、混淆空速和地速、使用无效导航读数等问题。

两种选择：全参数微调改动更多、训练资源占用更大，对这批小数据不合适；LoRA 只训练增量参数，可卸载恢复基座，适合当前验证。因此本包选择 LoRA，不默认增加模型规模。

这不是一个完整 copilot 微调集。没有教官认可的策略答案、真实对话监督或偏好标签，不能期待它直接提升故障处置、长期规划、技能组合或闭环飞行质量。数值问答本身也可用程序解决，因此必须与现有确定性计算基线区分，不把学会抄读数字作为 agent 能力创新。

## 2. 已准备的数据和格式

来源：`outputs/trajectory_library/vr_v2` 优先清单的 25 段轨迹、15 个 session，约 4.25 小时，其中空中相关片段约 157 分钟，地面约 98 分钟。不是 25 名学员，学员身份未知。

| 分组 | 问答数 | Session 数 | 说明 |
| --- | ---: | ---: | --- |
| train | 1,889 | 11 | 6 个采集日期 |
| validation | 352 | 1 | 20260907，旧版采集配置 |
| test | 117 | 3 | 20261015，含地面和下降着陆片段 |

共 1,263 个过去窗口锚点，沿用 v1 候选题并剔除 2 条原始轨迹与摘要可见折线分类不一致的问题，得到 2,358 条。剔除记录见 `data/excluded_questions.json`。窗口重叠且同场飞行高度相关，不能把问答数当作独立飞行任务数量。旧的 26 段模拟仓轨迹不在本包中。

每条 JSONL 是 `prompt` + `completion`，均为带 role/content 的消息数组：

```json
{
  "prompt": [
    {"role": "system", "content": "只依据状态证据回答，输出简短 JSON，不输出思维过程……"},
    {"role": "user", "content": "{\"question\":\"现在的指示高度是多少？\",\"temporal_evidence\":{\"...\":\"过去10秒和30秒摘要\"},\"current_instruments\":{},\"navigation\":{}}"}
  ],
  "completion": [
    {"role": "assistant", "content": "{\"status\":\"known\",\"answer\":\"当前指示高度为2003.5 ft。\",\"facts\":{\"field\":\"altitude_ft\",\"value\":2003.462,\"unit\":\"ft\"}}"}
  ]
}
```

上例省略了证据，完整数据见 `data/train.jsonl`；任务示例见 `data/examples.json`。答案不是模型生成或教官标注，而是从原始观测确定性计算。

七类任务：当前读数、30 秒净变化、极值及发生时间、变化先后顺序、跨通道峰值先后、与给定目标的差值、NAV1/NAV2 有效性和横向偏差。不是全部特情分类，也不是完整 VOR/ILS/GPS 使用教学。

输入的趋势通道是指示高度、指示空速、地速、垂直速度、俯仰、坡度、磁航向和油门；另外携带当前地面状态、AGL、发动机转速等仪表及导航有效性信息。只包含当前及过去，不提供未来状态、离线阶段标签、真实文件路径或答案来源字段。

`provenance.jsonl` 单独保存来源和计算答案，按 `split_row` 对应三个数据文件，不送入模型。`manifest.json` 是原始数据构建记录。18 条未审核策略片段与 4 个策略候选不放进本训练包，仍在原始数据目录中，不能混作 SFT 正确答案。

## 3. 公平的训练和评估

运行时按任务附加统一输出 schema，基座和微调模型完全相同。schema 只说明字段、枚举和单位规则，不根据单条正确答案决定，不提供答案。原始数据不改写。

使用 Qwen 官方聊天模板，`enable_thinking=False`。输入为模板产生的生成前缀，目标为答案 JSON 加 EOS；标签中 prompt 和 padding 均为 `-100`，只训练 assistant 答案。不做 packing，不截断超长样本。服务器首次使用真实 tokenizer 后才能知道 token 数，不以字符数冒充 token 数。

量化观察的含义：

| 指标 | 计算 | 为什么看 |
| --- | --- | --- |
| JSON 合法率 | 顶层结构和字段类型合法的比例 | 下游是否能稳定读取 |
| 事实整体正确率 | status、类别、身份、单位和所有目标事实均正确 | 避免一句话中部分事实错误 |
| 分类任务正确率 | 顺序、趋势、已知/未知等逐任务统计 | 避免大量简单读数掩盖时序问题 |
| 数值和时间 MAE | 有数值输出的样本与标签绝对差 | 判断读数误差和时间定位误差；缺失输出仍计入整体错误 |
| 已知/未知分组 | 两类各自正确率 | 区分乱猜与一律拒答 |
| Session 宏平均 | 每个 session 先算正确率再平均 | 降低长飞行片段的权重偏置 |
| 生成时延 P50/P95 | 同 GPU、同量化、同解码设置测量 generate | 仅模型生成，不含语音、网络和 agent 调度 |

预先固定评分容差：高度 5 ft、空速/地速 1 kt、VSI 50 fpm、俯仰/坡度 0.5°、航向 1°、油门 0.01、NAV 偏差 0.05 dots、时间 1 s。用户指定目标本身应准确复述；当前航向比较考虑 360° 回绕。它们是问答评分容差，不是飞行安全包线。

格式合规、必要事实匹配和明确文字矛盾分别统计。文字检查仅覆盖目标高低/差值、峰值顺序和 NAV 有效性的部分明确表述；未检出矛盾不代表整句正确，其他表述与额外断言仍需人工查看。详细定义见 `V2_RERUN.md`。输出截断、错误 JSON 均算错误，不修复模型数值或类别后再计分。

当前验证集只有一个 session，NAV 字段缺失较多；测试集仅 117 条，其中极值题 7 条。问题还是固定模板。结果只能作为小规模适配证据，不能声称跨学员、跨机型或自然对话全面泛化。上线前再用新 session 的自然问法和现有策略任务检查是否退步。

## 4. 服务器准备

本包不含模型权重；解压后的 `state_understanding` 可独立运行，不依赖 Windows 工程、X-Plane 或原始媒体文件。当前使用 Linux 服务器已有的 `qwen35` conda 环境、Python 3.12、8 张 RTX 3090，不再创建 Python 3.11 虚拟环境或重装 CUDA PyTorch。

`requirements.txt` 已对齐用户提供的现有版本：torch 2.10.0、transformers 4.57.6、peft 0.18.1、accelerate 1.13.0、bitsandbytes 0.49.2。这五项已经安装，无需再次安装。环境中原有 vLLM、TRL 等包保持不变，本训练脚本不依赖它们。环境名称不改变训练模型，预设仍是 `Qwen/Qwen3-8B`。

```bash
cd state_understanding
conda activate qwen35
python -c "import sys, torch, transformers, peft, accelerate, bitsandbytes; from transformers import Trainer, TrainingArguments; print(sys.version); print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'available', torch.cuda.is_available(), 'GPUs', torch.cuda.device_count()); print('transformers', transformers.__version__, 'peft', peft.__version__, 'accelerate', accelerate.__version__, 'bitsandbytes', bitsandbytes.__version__)"
```

若导入正常且 CUDA 可用，直接进行下方数据 audit 和基座评估。GPU 数量应与当前可见设备一致；使用 8 卡配置时须有 8 张可见卡。

只有依赖缺失时才需要安装；先查看安装计划，确认不会替换现有 GPU 环境，再安装：

```bash
python -m pip install --dry-run -r requirements.txt
python -m pip install -r requirements.txt
```

不要添加 `--upgrade` 或 `--force-reinstall`。这里不指定 CUDA 下载源，以保留现有 PyTorch CUDA 构建；驱动是否匹配以服务器实际的 CUDA 检查为准，不凭包版本猜测。更新后的 requirements 和本节说明在仓库中，先前的 `state_understanding_server_v1.zip` 未重新打包，仍包含旧版依赖清单。

用户已确认服务器导入正常、CUDA 12.8 可用且识别到 8 张 GPU，并完成 v1 基座评估；尚未进行本轮微调。无需为 Python 3.12 修改训练逻辑。

服务器能访问 Hugging Face 时，首次 audit 自动下载 tokenizer，evaluate/train 下载权重。离线服务器先在联网环境下载同一版本的 `Qwen/Qwen3-8B` 整个仓库，上传到服务器，并将配置中的 `model` 与后续 `MODEL` 都改成该目录。两边必须是同一份权重，不只上传 adapter。

配置支持 `revision` 固定为模型仓库 commit。正式实验不要在中途更换版本；运行日志也记录解析到的 commit。权重可以放到服务器共享缓存，无需重复复制给每个 GPU。

```bash
export MODEL=/data/wsc/data/Agent/models/Qwen3-8B
export REVISION=main
python run.py audit --data data --model "$MODEL" --revision "$REVISION" --max-length 8192 --output results/data_audit.json
```

audit 统计真实 token 长度、标签 token 数、分组和来源对应关系。长度超限会报错，不能删掉摘要尾部继续训练；提高 max_length 时也要同步修改训练配置与 evaluate 参数。没有 GPU 也能执行 tokenizer audit。

## 5. 基座对照，然后训练

推荐先在验证集跑基座，再决定是否值得微调。若基座在关键任务已接近满分，先增加新的自然问法与困难场景，不能只为了获得“微调提高”而继续堆训练轮次。

3090 设 `QUANT=nf4`；A100 设 `QUANT=none`。同一对比的 base 和 adapter 必须使用相同量化。

```bash
export QUANT=nf4
CUDA_VISIBLE_DEVICES=0 python run.py evaluate --data data --model "$MODEL" --revision "$REVISION" --quantization "$QUANT" --split validation --output results/base_validation
```

二选一训练，不要同时执行：

```bash
# 8 x RTX 3090, NF4 QLoRA, effective batch = 8 * 1 * 4 = 32
torchrun --standalone --nproc_per_node=8 run.py train --data data --config configs/3090_8gpu.json --output runs/qwen3_8b_v2

# OR 4 x A100, BF16 LoRA, effective batch = 4 * 1 * 8 = 32
torchrun --standalone --nproc_per_node=4 run.py train --data data --config configs/a100_4gpu.json --output runs/qwen3_8b_v2
```

这是 DDP，每卡一份模型，显存不是简单相加。A100 预设按 40GB 卡保守配置；实际峰值仍取决于 token 长度。3090 使用 NF4 降低权重占用。都启用 gradient checkpointing 和 SDPA，不要求另编译 FlashAttention 或部署 DeepSpeed。

数据少，8 张卡不是必要条件，可能受通信开销限制。若只用 1 张 3090，可复制配置，将 world_size 改为 1、gradient_accumulation_steps 改为 32，再以单进程运行 train；有效批量仍为 32。不要直接以单进程启动 8 卡配置。

预设只跑 1 epoch，约 60 次优化器更新，学习率 1e-4、LoRA r=16/alpha=32/dropout=0.05。若验证集表明欠拟合，再调整到 2 epoch 或学习率；不得根据测试集反复挑配置。不凭硬件型号承诺训练耗时，以首次日志为准。

输出：`adapter/`、`run.json`、`history.json`、`train_metrics.json` 和 epoch checkpoint。保存的是 LoRA，不是独立完整模型；使用时需要原基座。

## 6. 微调评估与最终留出测试

```bash
CUDA_VISIBLE_DEVICES=0 python run.py evaluate --data data --model "$MODEL" --revision "$REVISION" --quantization "$QUANT" --adapter runs/qwen3_8b_v2/adapter --split validation --output results/adapter_validation
python run.py compare --baseline results/base_validation --finetuned results/adapter_validation --output results/validation_comparison.json
```

每次 evaluate 保存逐条 `predictions.jsonl`（问题、原始回复、标签、评分、时延）、`metrics.json` 和运行配置。compare 列出提升和退步的样本 ID，并按任务、session 和 known/unknown 分组。它不会把 validation loss 降低当成事实能力提升。

选定配置后，测试集只做最终对比：

```bash
CUDA_VISIBLE_DEVICES=0 python run.py evaluate --data data --model "$MODEL" --revision "$REVISION" --quantization "$QUANT" --split test --output results/base_test
CUDA_VISIBLE_DEVICES=0 python run.py evaluate --data data --model "$MODEL" --revision "$REVISION" --quantization "$QUANT" --adapter runs/qwen3_8b_v2/adapter --split test --output results/adapter_test
python run.py compare --baseline results/base_test --finetuned results/adapter_test --output results/test_comparison.json
```

可先加 `--limit 8` 写到独立 smoke 目录确认服务器推理能运行；这不是正式结果。所有命令拒绝覆盖已有运行目录。为公平比较采用固定 greedy decoding；它不是官方推荐的开放式对话采样设置。

## 7. 效果预估和接入边界

**v1 基座结果已获得，v2 需要在修正后的协议下重新比较；尚未微调，没有可报告的微调收益。** 预期最可能改善的是格式稳定性、项目字段/单位映射、时序描述和明确承认缺失信息；普通数字抄读可能基座已经很好，提升接近零也正常。1,889 条自动标签样本不能支持“明显更懂飞行”这一结论。

可以把“复杂时序题错误数减少且未知信息题不退步”作为实验成功条件，而不是预先承诺 10% 或 20% 的提升。测试集 117 条，每多答对一条约变动 0.85 个百分点；且窗口相关，不能把小幅涨分看成稳定泛化。没有基座结果，不给出准确率或速度的伪预测。

非思考模式、简短回复可能减少生成 token，但基座也使用相同设置。因此真正来自微调的时延变化必须实测，模型参数量并不会因 LoRA 变小。

初期只作为状态问答模型候选：`summarizer -> Qwen+adapter -> answer/facts`。不能用本数据直接替换当前承担完整规划和工具调用的 LLM；它没有训练策略 schema、用户协作或故障处置，专门 QA 微调甚至可能损伤这些能力。训练完整顶层 LLM 时，需要将经过确认的策略/对话样本与状态理解样本混合，再单独做 X-Plane 在线验证。Jev、原子技能和自动驾驶都保持不变。

恢复基座只需不加载 adapter，原始采集数据与在线配置不改动。

## 8. 本地重新打包与最小检查

### 本机 API 验证集评估

仓库另提供 `evaluate_api.py`，复用同一 `prompt_messages` 与评分器，使用已有 `venv` 和 `.env` 中的 OPENAI 配置，无需 GPU。不启动 X-Plane、不发送操控命令，只向当前 API 发送处理后的状态问题。输出不保存密钥。

```powershell
venv\Scripts\python.exe training/state_understanding/evaluate_api.py --data outputs/state_understanding/vr_v2 --output outputs/state_understanding/api_validation_v2_final --max-new-examples 2
venv\Scripts\python.exe training/state_understanding/evaluate_api.py --data outputs/state_understanding/vr_v2 --output outputs/state_understanding/api_validation_v2_final --resume
```

首次两条用于确认协议，中断后 resume 只调用未完成的样本，不重复付费。上述目录保存本次运行，完成后无需重跑。默认 4 并发、单次 45 秒超时、无自动重试、384 输出 token；DeepSeek 使用与 agent 相同的关闭思考参数。不强制 JSON mode、不自动修复答案，保留与本地模型的输出约束对照。

`predictions.jsonl` 保存原文、API 实际返回的模型名称、finish_reason、usage、请求耗时和评分；`metrics.json` 为汇总；`errors.csv` 可用 Excel 查看错误；`report.md` 为概览。网络/服务错误单列，同时在端到端答对率中计为失败。API 请求时延含网络和排队，不能等同于本地 GPU 生成耗时。

v2 已在正式评分器中分开事实、格式和有限文字检查，不需要另跑旧版 `inspect_results.py` 诊断。API 工具使用本机已有 `openai` 依赖；服务器包仅包含本地模型训练/评估代码，不包含 API 密钥或 API 工具。

在仓库根目录：

```powershell
venv\Scripts\python.exe -m unittest discover -s training/state_understanding -p test_workflow.py
venv\Scripts\python.exe training/state_understanding/package.py --data outputs/state_understanding/vr_v2 --output outputs/state_understanding/state_understanding_server_v2.zip
```

构建数据的原脚本是 `data_collection/prepare_state_understanding.py`。本包仅携带处理后的 QA、追溯信息和训练代码，不含音视频、密钥、模型权重和未审核策略。无模型 audit 只检查格式和分组，并不代替原始传感器质量审查。

参考实现依据：
- [Qwen3-8B 模型说明与非思考模式](https://huggingface.co/Qwen/Qwen3-8B)
- [PEFT 0.17.0 量化 LoRA](https://huggingface.co/docs/peft/v0.17.0/developer_guides/quantization)
- [Transformers 4.57.1 TrainingArguments](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/training_args.py)
- [PyTorch CUDA 安装版本](https://pytorch.org/get-started/previous-versions/)
