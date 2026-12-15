# 伙伴操作理解与短期态势预测

## 数据与目标

本轮仍微调同一个 Qwen3-8B，保留原有 state/control QA，再加入三类题。
不使用音频、通话或虚构的伙伴意图、教员评价与配合决策。

| Split | 原 joint QA | 新伙伴任务 | 合计 |
| --- | ---: | ---: | ---: |
| train | 3592 | 2400 | 5992 |
| validation | 532 | 1179 | 1711 |
| test | 216 | 375 | 591 |

新增训练题为操作观察 600、同期操作与状态响应 600、未来预测 1200（1/3/5 秒各 400）。
29 个训练 session、1 个验证 session、3 个测试 session，沿用原 session/date 分组。
同一片段不会跨 split；训练顺序混洗，原有验证与测试题保留在各自前缀。
验证集仍只有一个 session，结果不代表跨学员稳定性。

- `partner_action`：过去 10 秒 state/control -> 变化通道、净变化、首次超阈值时间、命令活动。
- `partner_response`：相同历史 -> 同期 control 变化及高度、空速、俯仰、坡度的起止值与净变化。
- `partner_forecast`：相同历史 + 预测时长与指定通道 -> 未来约 1/3/5 秒的状态值、相对当前的净变化和方向。

输入全部截至当前，时间使用相对当前的非正秒数。未来 state 只用于答案；未来 control 不进入输入。
因此预测反映数据分布下对后续轨迹的估计，不是“固定某种操纵会导致什么结果”的反事实因果模型。
当前数据不能可靠标注学员为什么这样操作、操作是否正确以及 agent 应该如何配合。

原题使用原协议。新题使用 `partner_protocol.py` 的固定嵌套列表结构，按通道名匹配列表，不要求排序相同。
原始 JSONL 为 prompt/completion，训练时仍只对 completion 计算 loss。
预测目标中的 `known` 表示参考结果可测，不表示预测置信度为 100%。

## 本地构建

在仓库根目录运行；输出必须使用新目录，不覆盖冻结版本：

```powershell
venv\Scripts\python.exe data_collection\finalize_partner_training.py --output outputs\state_understanding\vr_partner_train_v1
```

结果目录中的 `examples.md` / `examples.json` 提供训练来源的可读样例，`DATASET.md` 说明构成。
`provenance.jsonl` 可定位到源 session、clip、采样序号、输入截止及预测标签区间，不参与模型输入。
模型输入仍含可用仪表/导航/发动机状态，不是只输入四个预测目标通道。

## 服务器步骤

当前冻结提示词版本为 `partner-understanding-v1-isolated-tasks-v4`。
操作观察、同期响应、未来预测各自使用独立指令；明确通道来源、阈值事件与净变化的区别，
预测先确定末值，再计算 delta 和方向。训练侧小批校准与重复确认见 `PROMPT_CALIBRATION.md`。
数据、标签、划分与评分容差不变；训练、base 评估和 API 评估统一使用这一新版提示词。

上传 `state_understanding_partner_server_prompt_v4.zip`，解压到新目录，避免覆盖之前的实验。
包内含训练、验证、测试 JSONL，协议/训练/评分代码、配置、数据来源记录与 API 验证结果；
不包含模型权重、原始音视频、`.env` 或 API 密钥。

```bash
conda activate qwen35
unzip state_understanding_partner_server_prompt_v4.zip -d partner_prompt_v4
cd partner_prompt_v4/state_understanding
export MODEL=/data/wsc/data/Agent/models/Qwen3-8B
```

以下后续命令均在这个包含 `run.py` 的目录执行；`data` 为包内数据目录。
沿用已有 `qwen35` 环境，不重新安装或替换已能工作的 GPU 依赖。
配置中的模型路径必须与评估、训练使用的同一份权重一致。
若模型位置不同，修改 `configs/3090_8gpu_partner_v1.json` 的 `model`，并同步修改 `MODEL`。
包内 `requirements.txt` 对应此前确认的版本；环境没有变化时无需再执行安装。

1. 首先检查真实 tokenizer 长度。本机尚未做这一项，不静默截断样本。

```bash
python run.py audit --data data --model "$MODEL" --max-length 8192 --output results/partner_prompt_v4_audit.json
```

检查 `token_lengths_verified=true`，且各 split 最大总长度不超过 8192。
若实际长度超过上限，保留报错并调整配置，不要删除尾部或截掉预测答案来通过检查。

2. 在完整的 1711 道验证题上先跑 base。嵌套列表比旧答案长，生成预算使用 1024。

```bash
python run.py evaluate --data data --model "$MODEL" --max-new-tokens 1024 --output results/qwen3_8b_base_partner_prompt_v4
```

旧 API/base 结果仍可用于原题对照，但不能覆盖新增的 1179 道验证题。
冻结后完整验证的 API 结果位于 `results/api_partner_validation_prompt_v4/`，查看 `report.md`、`metrics.json`、`quality.json` 与 `predictions.jsonl`。
旧版 v1/v2 API 或本地模型结果不能作为新版提示词新增任务的同条件基线。
API 为 `deepseek-v4-flash`，采用相同协议、验证题与 1024 生成预算，关闭 thinking；
本地 Qwen base 与 adapter 均使用 `enable_thinking=False`，相互比较时还保持相同 NF4 配置。
API 与本地推理的运行硬件不同，延迟仅供各自参考，不能直接当作部署速度对照。

在本地仓库重跑 API 的入口如下；服务器无需运行，也无需配置 API 密钥：

```powershell
venv\Scripts\python.exe training\state_understanding\evaluate_api.py --data outputs\state_understanding\vr_partner_train_v1 --max-new-tokens 1024 --workers 8 --output training\state_understanding\results\api_partner_validation_prompt_v4_rerun
```

3. 从原始 base 权重训练新 adapter，用混合数据保持已有能力，不叠加旧 adapter。

```bash
torchrun --standalone --nproc_per_node=8 run.py train --data data --config configs/3090_8gpu_partner_v1.json --output runs/qwen3_8b_partner_prompt_v4
```

4. 用同一份验证题、同一生成预算评估新 adapter，再比较。

```bash
python run.py evaluate --data data --model "$MODEL" --adapter runs/qwen3_8b_partner_prompt_v4/adapter --max-new-tokens 1024 --output results/qwen3_8b_partner_prompt_v4
python run.py compare --baseline results/qwen3_8b_base_partner_prompt_v4 --finetuned results/qwen3_8b_partner_prompt_v4 --output results/partner_prompt_v4_comparison.json
```

所有输出使用新目录。测试集保留，不能用来选择训练轮数、提示词或超参数。
若中途训练失败，再开一次必须换新输出目录，例如 `runs/qwen3_8b_partner_prompt_v4_retry1`；
后续 `--adapter` 同步指向实际成功的目录。

训练完成后，从服务器下载以下目录/文件以便与本地 API 结果比较：

- `results/partner_prompt_v4_audit.json`：token 长度及划分检查。
- `results/qwen3_8b_base_partner_prompt_v4/`：未微调基线。
- `results/qwen3_8b_partner_prompt_v4/` 与 `results/partner_prompt_v4_comparison.json`：微调结果与配对比较。
- `runs/qwen3_8b_partner_prompt_v4/run.json`、`train_metrics.json`、`history.json`：训练设置和过程。
- `runs/qwen3_8b_partner_prompt_v4/adapter/`：用于后续加载的 adapter 和 tokenizer，无需重复传回 base 权重。

验证集用于开发比较；配置、提示词及 checkpoint 固定后，最后再对 `--split test` 做一次最终评估。
本轮没有自动启动测试集评估。

## 校准与正式验证

训练侧固定48题调试后，在来自另外14个训练 session 的48题上独立确认两次。
两次均为操作观察12/12、同期响应12/12；数值计算和方向自洽率100%，通道来源错误为零。
未来预测整题均为8/24，连续预测仍有波动，不能把格式和自洽合格等同于未来预测完全准确。
版本在完整验证调用之前冻结。详见 `PROMPT_CALIBRATION.md` 及正式验证目录的 `report.md`。
正式验证沿用原1711道题，不改答案或评分容差，不对响应做过滤或答案修复。
不要将旧版2.9%或23.4%当作当前 API 基线；也不要把小批训练侧成绩当作验证集成绩。

冻结后的完整验证结果：

| Task | N | 整题事实正确 |
| --- | ---: | ---: |
| 操作观察 | 239 | 229 / 239（95.8%） |
| 同期响应 | 239 | 239 / 239（100.0%） |
| 未来预测 | 701 | 209 / 701（29.8%） |

新增任务的数值计算自洽率为100%，方向自洽率99.7%，通道来源错误为零。
未来预测恢复了v2的退步，但整题正确率仍未超过最初v1的31.4%。
例如1/3/5秒高度 MAE 为0.92/5.55/7.75 ft；其中3秒和5秒仍未超过简单线性外推。
因此微调对照应保留分通道连续误差和朴素基线，不能仅报告整题分数或宣称所有任务都已完全解决。

## 怎么判断预测是否有用

`metrics.json` 中 `forecasts_by_horizon_field` 分别统计各时长/通道：

- `mae_parseable_only` / `rmse_parseable_only`：预计状态与实测状态的误差，保留物理单位。
- `delta_mae_parseable_only`：预计净变化误差。
- `prediction_coverage`：有效数值输出比例；不能靠不回答难题获得低 MAE。
- `direction_accuracy_all`、`within_tolerance_rate_all`：以所有对应通道题为分母，漏答记失败。
- `.dynamic`：只看参考净变化超过该通道容差的子集，避免静止样本掩盖问题。

容差：高度 5 ft、空速 1 kt、俯仰 0.5 deg、坡度 1 deg。
严格整题正确率可辅助查看格式与通道完整性，不能代替连续预测误差。
新任务只自动评分结构化事实，中文答案语义、意图或因果是否正确不在自动评分覆盖内。

`naive_forecast_baselines.json` 已有 train/validation 的保持当前值与历史线性外推对照。
预测多数属于小变化，必须同时查看动态子集。新增训练预测中空速有效参考仅 517/1200 条。

如需验证 control 输入是否带来额外信息，使用相同验证预测题，只删除 control_evidence：

```bash
python run.py evaluate --data data --model "$MODEL" --adapter runs/qwen3_8b_partner_prompt_v4/adapter --tasks partner_forecast --input-condition state_control --max-new-tokens 1024 --output results/partner_prompt_v4_forecast_with_controls
python run.py evaluate --data data --model "$MODEL" --adapter runs/qwen3_8b_partner_prompt_v4/adapter --tasks partner_forecast --input-condition state_only --max-new-tokens 1024 --output results/partner_prompt_v4_forecast_state_only
```

这两个输出的题目 ID、时长和答案相同；比较对应的预测误差与覆盖率即可。
`compare` 命令用于 base/adapter 对照，不用于两种输入条件的消融。
本地完成 API 验证后，服务器仍需分别跑 base 与微调模型。尚未据此训练模型，也未接入在线 agent。
