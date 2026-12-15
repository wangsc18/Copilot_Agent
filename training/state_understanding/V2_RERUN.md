# v2 基座重跑说明

## 修正范围

这是评估协议、监督标签和训练包的修正，不是模型训练，也没有修改在线 agent、Jev、summarizer 或自动驾驶。

- 协议版本固定为 `state-qa-v2`。基座、API 和未来的 LoRA 使用相同问题说明、格式说明与评分器，不从单条答案生成提示词。
- 提示词版本为 `state-qa-v2-explicit-keys`，写入运行记录。明确区分固定键名 `field/value` 与通道标识值，防止将通道名当作输出键名；字段单位有固定对应表。
- 事实正确和格式合规分开：同名通道容器可做确定性展开，必要事实相同可获得事实分；嵌套或额外字段仍会丢失格式分。不修复模型数值或类别，不用 LLM 重写答案。
- 明确读取 30 秒窗口，不与 10 秒窗口混用；明确阈值、负时间戳、差值符号，以及 null 与 false 的区别。
- 完整轨迹的多次转折标为 `known/complex`，不再等同信息缺失。去掉旧标签的 3 倍幅度门槛、3 秒边缘限制和 10/20 秒时间分箱条件。
- 完整轨迹的分类规则只使用输入已给出的通道 tolerance；原始序列与摘要中可见折线分类不一致的样本剔除并登记。
- 峰值比较的低变化幅度条件明确为高度范围<=10ft或坡度范围<=2deg，结果为 `known/not_applicable`；信号缺失才为 `unknown/unknown`。
- 当前读数、净变化、极值和极值时间不再被“未保留完整轨迹”这个条件一并否定。
- 所有任务的 facts 键统一，缺失值保留为 null；例如缺失地速也保留 delta 和 net_direction，不再因为输出合理的 unknown/null 字段而误判额外字段。

## 数据变化

不增加新 session、不移动数据分组，沿用 v1 的候选样本 ID。仅剔除 2 个原始轨迹与摘要折线分类不一致的趋势题，训练/验证各 1 条：

| Split | v1 | v2 |
| --- | ---: | ---: |
| Train | 1890 | 1889 |
| Validation | 353 | 352 |
| Test | 117 | 117 |

具体 ID 和原因见 `data/excluded_questions.json`。标签语义和提示词发生了变化，因此 v1 到 v2 的涨分不能归因于模型变强，也不是微调收益。正式比较只在相同 v2 数据上进行。

## 指标

- `facts_correct_rate`：status 与本题要求的事实槽均匹配。额外断言不在这个指标的验证范围内。
- `format_valid_rate`：顶层结构、扁平字段、字段类型、必要键和额外字段均符合协议。
- `prose_conflict_rate`：检测到明确的文字与 facts 矛盾。
- `prose_checked_rate`：至少命中一条可检查的文字规则。
- `correct_rate`：事实槽正确且没有检测到文字矛盾。**不是完整语义正确率**，不能把规则未覆盖的文字算作已经审核。
- 原有的分任务、分 known/unknown、数值误差、输出截断和时延统计仍保留。

文字检查只覆盖目标高低/差值、峰值顺序、NAV 有效性等明确表述，排除否定、条件和不确定语句。其余自由文本、附加事实仍需人工检查。保留 `predictions.jsonl`，尤其查看检测出的矛盾和两模型不同答案。

## 服务器如何重跑

将新的 zip 解压到独立目录，例如 `/data/wsc/data/Agent/state_understanding_v2`。压缩包内部仍有一层 `state_understanding`，进入包含 `run.py` 和 `data` 的那层目录。不要覆盖旧版结果。

```bash
conda activate qwen35
export MODEL=/data/wsc/data/Agent/models/Qwen3-8B
export HF_HUB_OFFLINE=1

python run.py audit --data data --model "$MODEL" --max-length 8192 --output results/data_audit_v2.json

CUDA_VISIBLE_DEVICES=0 python run.py evaluate --data data --model "$MODEL" --quantization nf4 --split validation --output results/qwen3_8b_base_validation_v2
```

原来的 `qwen35`、Python 3.12 和 CUDA 环境继续使用，不需要重新安装。提示词有所增加，audit 会重新统计真实 token 长度，不静默截断。只跑 352 条验证集，不运行测试集，不开始训练。

完成后返回整个 `results/qwen3_8b_base_validation_v2`，包含 `run.json`、`metrics.json` 和 `predictions.jsonl`。本地 API 的 v2 结果与此配对比较。

训练配置仍是 Qwen3-8B，正式训练前把 `configs/3090_8gpu.json` 中的 `model` 改为同一个本地模型路径；单独设置 MODEL 环境变量不会修改 train 的配置。此轮先完成基座比较，再决定训练，不直接执行 torchrun。

## 本地数据与 API

仓库内数据：`outputs/state_understanding/vr_v2`。重建命令：

```powershell
venv\Scripts\python.exe data_collection/prepare_state_understanding.py outputs/trajectory_library/vr_v2 --cohort outputs/state_understanding/vr_v1 --output outputs/state_understanding/vr_v2
```

目录已经生成，构建器拒绝覆盖。后续改协议必须使用新版本目录，不能覆盖已评估数据。

```powershell
venv\Scripts\python.exe training/state_understanding/evaluate_api.py --data outputs/state_understanding/vr_v2 --output outputs/state_understanding/api_validation_v2_final
```

本次正式 API 结果使用 `api_validation_v2_final`。先前的 `api_validation_v2` 保留为提示词歧义排查记录，缺少固定键名的明确说明，不与服务器最终提示词结果配对。

API 仍关闭思考、temperature=0、384 输出 token、4 并发，无自动重试和 JSON 强制生成。旧 API/Qwen 原始结果、v1 数据及旧 zip 保留；新 runner 拒绝用旧数据协议训练。回退时使用旧 zip 内配套的旧代码和旧数据，不能混用 v1/v2。
