# vLLM批量验证与冻结后的核心测试 v2

沿用现有Qwen3-8B BF16合并权重、vLLM 0.17.1与原评分器，更新为compact v3输入合同/解码器。
不重新训练、不重新导出权重、不修改数据或容差，不包含brief/意图解释实验。

## 本次只修复已发现的两类问题

1. 从输入的coverage、quality和first_change_at_s编译显式事件布尔标记。null表示没有已记录的超阈值变化，真实0秒表示当前事件，两者不再混用。输出候选只能来自输入中确有事件的通道，但仍可能漏掉事件；幅度与有效事件的时刻仍由模型生成，不由程序补齐。
2. 四个状态改成具名对象，每个状态先有available标记。输入不可用者只能输出`{"available":false}`，没有数值槽位；可用者必须输出`available:true`及start/current。不能再同时宣称不可用又填写数值，也不能静默省略一个状态。

这些约束只读取因果输入记录，不读取参考答案，也不按飞行场景写规则。原始回复、模型数值、评分均保存，非法输出被报告为失败，不删除错误项后判对。
事件候选与数据有效性现在有确定性系统约束，因此分数提高不能全归为模型能力提升。新增`model_numeric_fields`单独衡量模型实际输出的幅度、时刻、状态起止值；不包含受输入约束的成员/可用性与程序计算的字段。

## 1. 上传更新

把 `state_understanding_batch_vllm_v2.zip` 上传到 `/data/wsc/data/Agent/`：

```bash
cd /data/wsc/data/Agent/state_understanding
unzip -o ../state_understanding_batch_vllm_v2.zip
conda activate qwen35
```

增量包不含数据和权重，使用已有 `data/` 和 `runs/qwen3_8b_partner_prompt_v4/merged_bf16/`。
不需要安装或升级依赖。

## 2. 先运行验证集对照

```bash
CUDA_VISIBLE_DEVICES=0 python -u evaluate_vllm.py validation \
  --data data \
  --model runs/qwen3_8b_partner_prompt_v4/merged_bf16 \
  --reuse-full results/partner_protocol_validation_v1 \
  --output results/partner_protocol_validation_v2
```

当前数据中：239道partner_action＋239道partner_response，共478个唯一问题。
保留服务器上的旧`results/partner_protocol_validation_v1/`。脚本核对其full结果的ID、标签、模型来源、引擎和预算后，复用478条full回复，只生成478条新compact回复。
最终对照仍有956条预测、239个配对窗口，但`n_requests=478`、`n_predictions=956`、`reused_predictions=478`。复制到新报告中的旧full记录带`reused_from`，原目录不修改。
本次compact运行无并发、无跨请求前缀缓存。启动、编译、各事件候选/有效性结构的8-token预热不计入正式耗时，终端逐条输出进度。
准确率仍是同题配对对照；full耗时来自上一次运行，延迟变化是跨次运行描述，不能视为同时控制负载下的纯协议因果效应。
不会生成未来预测结果，也不会根据结果自动调整提示词或选择获胜方案。

上下文容量固定为9216，生成预算沿用导出配置的1024。容量增加不是让答案更长：
既有token审计中测试集最长prompt为7552，加1024预算超过8192；提前统一容量避免截断，并保持验证/测试配置一致。
脚本遇到超长输入会明确报出ID，不截断数据。

## 3. 回传与解读

先传回 `results/partner_protocol_validation_v2/`，分析后再确定最终协议。

- `comparison.json`：两种协议的事实/格式正确率、primitive正确率、逐任务结果、P50/P95延迟、覆盖与遗漏情况，以及逐题改善/回退ID。
- `full/metrics.json`、`compact/metrics.json`：各协议的完整分组指标，含session/status/task、首Token延迟与解码速度。
- `predictions.jsonl`：全部原文、实际token、参考答案、解码结果、评分与遗漏明细。参考答案只用于评分，不送入生成请求。
- `errors.jsonl`：事实不匹配或格式不合格的记录，方便直接查看失败案例。
- `model_numeric_fields`（位于comparison和metrics中）：参考要求的模型数值槽位总数、实际覆盖数、容差内正确数及比例；缺失数值也算失败，不以可解析项作为正确率分母。
- `run.json`：模型/数据/协议版本、样本ID、采样配置、上下文容量、启动命令与预热信息。
- `server.log`：服务日志；失败时另有`failure.json`并保留已完成的逐条记录。

指标定义：

1. `facts_correct_rate`：原评分器全部要求事实均匹配，数值使用原容差；不是自由文本语义准确率。
2. `primitive_facts_correct_rate`：操作/同期响应题剔除程序补齐的元数据、差值、方向。v3额外将事件候选、可用性编码进合同，它不再代表无辅助的模型识别能力，需与model_numeric_fields一起看。
3. `observation_windows.serial_latency_s`：同一采集窗口的action和response两次串行请求耗时之和，再统计P50/P95；不是ASR到执行器的总延迟。
4. `state_value_coverage_rate`：可解析同期响应中，参考可用状态具有唯一一组有限start/current数值的比例；只反映是否输出，不保证数值正确。无法解析的结果不进入这个比例，必须同时看格式失败数。
5. `unexplained_state_omission_requests`：指定状态既没有输出数值，也没有列为不可用的回复数。错误宣称不可用仍会导致原事实评分失败。
6. `paired.improved_ids/regressed_ids`：相同题目在full与compact之间事实匹配改善/回退的ID，不是不同问题集合的分数差。

窗口和session有关联，这些比例不构成独立试验的统计显著性结论。
结构限制不保证数值正确。v3强制四个状态有且只有合法槽位，数值本身不设为输入值或参考值，仍必须由模型生成并接受原容差评分；事件候选仍可能漏报。

## 4. 确定协议后才运行核心测试集

以下命令仅是选择compact后的示例，先完成验证并确认选择，不要现在同时启动：

```bash
CUDA_VISIBLE_DEVICES=0 python -u evaluate_vllm.py test \
  --data data \
  --model runs/qwen3_8b_partner_prompt_v4/merged_bf16 \
  --validation-results results/partner_protocol_validation_v2 \
  --protocol compact \
  --output results/partner_protocol_test_v2
```

如果选择full，将`--protocol compact`换成`--protocol full`。
测试只运行指定的一种方案，不比较两个方案，也不自动选择最优结果。
要求已有完整验证结果，并沿用该阶段的数据、模型来源、协议版本、引擎版本、容量和生成预算。
当前核心测试共368题：旧状态题117、旧操作联合题99、新操作/同期响应152。
compact只用于partner_action/partner_response，其余既有任务保持原协议。
原测试集的223道未来预测题不运行，训练数据和原测试文件不删除、不修改。

结果只用于最终确认。看过测试结果后若继续调参，需要后续新的独立数据再次确认，不能据反复修改后的同一测试成绩宣称泛化。

默认自动启停本次服务，使用本机空闲端口，退出后释放GPU。GPU 0有任务时换一张空闲卡。
重跑请换新的输出目录，不覆盖之前的测量；若异常中断，先提供`failure.json`、`server.log`和已有逐条结果。
