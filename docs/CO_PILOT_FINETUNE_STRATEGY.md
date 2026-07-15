# Co-Pilot 推理后端微调策略（Qwen3-8B）

> 状态：已确认策略，进入 Phase 0（数据收集）
> 日期：2026-07-14
> 范围：仅替换"慢路径推理后端" LLM；语音（豆包 ASR/TTS）与全部安全脚手架不变

## 0. 背景与范围

**为什么做**：当前副驾推理后端走 OpenAI 兼容 API（GPT-4o → 过渡 deepseek-v4-flash），存在成本、延迟、外部依赖、风格不一致等问题。目标是微调一个 Qwen3-8B 作为**核心推理后端**，本地/服务器托管，与当前 API 方案 A/B 对比。

**范围（已确认）**：
- **替换**：仅慢路径推理 LLM，即 `external_agent_chat_ui.py` 的 `_run_llm_with_tools`（读状态+对话+SOP → 选工具 → 生成 `{reply, overlay}`）。
- **不动**：豆包实时语音网关（ASR/TTS/寒暄）、语音编排器、意图分类（规则+API 兜底）、快路径路由器、`ActionGuard` / SOP policy+workflow / `FlightStateMonitor` / `xpc` / `ProactiveWatchdog`。
- **语音链路不变**：麦克风 → 豆包 ASR → 文本 → 推理后端（8B）→ 文本 → 豆包 TTS → 播放。8B 只在"文本进、文本出"这一段。
- **主动告警文本生成**：倾向一并交给 8B（同属"基于状态生成动作+回复"），v1 可选。
- **新文件夹**：暂缓。先确认策略与数据收集；之后第一件事是数据收集脚本。
- **过渡期**：GPT-4o → deepseek-v4-flash 的小改动（见文末附录），与微调独立。

**架构安全不变量（微调不改变）**：LLM 没有直接写 X-Plane 的能力。8B 输出的所有工具调用仍必须过 `_exec_write_action()`：Workflow 软门禁 → Guard 硬门禁 → `ActionExecutor` → `xpc`。**8B 是"建议者"，Guard 是"执行权威"。** 这是用 8B 替代强模型的最大去风险点。

---

## 1. Qwen3-8B 能力评估

**模型要做的（分解）**：
1. 读结构化飞行状态（快照+态势+趋势+workflow）→ 理解当前阶段与风险。
2. 读任务/任务注入 + 对话历史 → 理解"现在该干什么、用户要什么"。
3. 在 11 个工具中选对工具 + 参数（或选"只回复不动手"）。
4. 生成中英双语座舱回复 + ≤90 字 overlay，严格结构化格式。
5. SOP 冲突/歧义时**拒绝并说明**（校准与拒绝行为）。
6. 容忍 ASR 噪声（语音输入有错字/省略）。

**逐项判定**：

| 能力 | 8B 基座 | 8B+微调 | 说明 |
|---|---|---|---|
| 工具选择/函数调用 | 良好 | 充分 | Qwen3 系列工具调用强；11 工具+受约束参数，微调后可靠 |
| 结构化状态理解 | 良好 | 充分 | 用紧凑规范 token 训练，比裸 JSON 强 |
| 中英双语座舱回复 | 良好 | 充分 | Qwen 中文强项 |
| 格式纪律（结构化/≤90字） | 边缘 | 充分 | **必须配合约束解码**，否则 8B 易破格式 |
| 常规阶段推理（SOP 内） | 中等 | 充分 | 微调覆盖 8 阶段后可靠 |
| 复杂/新颖边界判断 | 弱 | 边缘 | 8B 推理浅；残留风险=给出"看似合理但错"的**建议**（动作被 Guard 拦，但口头建议不被拦） |
| 校准/知何时该退让 | 弱 | 边缘 | 小模型易过度自信；用打分驱动的偏好学习 + 置信度路由缓解 |
| ASR 噪声鲁棒性 | 中等 | 充分 | 训练时做 ASR 噪声增强 |

**总体结论**：**Qwen3-8B 对"推理后端"这一角色是充分的**，前提是：
1. 用本策略的多信号微调（非零样本 drop-in）；
2. 输入用紧凑规范 state token（非裸 JSON）；
3. 输出用**约束解码**强制格式；
4. Guard 保持动作安全权威；
5. 低置信度/高风险场景，模型输出"defer to pilot / 澄清"行为（非 API 回退，因新文件夹纯 8B）。

**诚实保留**：复杂新颖场景的**口头建议质量**是 8B 的天花板，受蒸馏源 + 打分质量上限约束。用打分驱动偏好学习 + 影子评估 + 持续数据回流迭代来逼近。

---

## 2. 监督信号策略（核心：无理想操作标注下的多信号方案）

**可用信号**：
- ✅ 真实学员操作（各飞行阶段状态轨迹 + 学员控制输入 + 对话转录）
- ✅ 教员对**每个关键事件**的学员整体表现**打分**（无法给理想操作）
- ✅ 可自动跑 X-Plane 仿真 episode（插件采集能力）
- ✅ 强模型蒸馏源（GPT-4o/DeepSeek，可选 R1 推理链）
- ❌ 无"理想动作+回复"金标准

**关键洞察**：没有理想操作标注，但有**打分**。打分是**奖励/排序信号**，不是目标标签。因此采用**三信号、两阶段**策略：

### 阶段 1 — SFT（蒸馏打底）
- 在采集到的真实 `(state, query)` 上，用强模型生成"理想动作+回复"；
- 用 `ActionGuard` + SOP 硬过滤：生成的动作过不了 Guard/SOP 的**丢弃**（防止蒸馏出违规动作）；
- **打分加权**：高分事件对应的 (state,query) 优先/加权蒸馏（"好情境下该怎么做"），低分情境也保留但用于阶段 2 的负样本；
- LoRA SFT → 8B 获得**基础工具调用 + 格式 + 阶段常识**。

### 阶段 2 — 奖励模型 + 偏好/RFT（打分驱动，校准与"何为好"）
- **训练轻量奖励模型 RM**：输入 `(state, query, response) → 预测教员打分`（回归）。用真实学员操作+打分训练。RM 把"打分"泛化到任意响应。
- **DPO 偏好对**：用 RM 对同一 (state,query) 下的多个响应（学员的、蒸馏的、8B 当前输出的）排序 → 构造 chosen/rejected 对 → DPO。直接把"高分 vs 低分"行为对比注入模型。
- **（可选）RFT/GRPO**：自动跑仿真 episode，奖励 = RM 打分 + Guard 安全奖励 + 飞行结果奖励（是否触发风险/达成任务）→ GRPO 强化。4×A100 + 仿真能力天然支持。

**为什么这样组合**：
- SFT 给能力下限，RFT/DPO 抬上限与校准；
- 打分被充分利用（RM + DPO + 加权），无需理想操作标注；
- Guard/SOP 在蒸馏过滤和 RFT 奖励中双重出场，安全内化；
- 借鉴高密度标签思路：每条样本承载多监督信号（动作+回复+overlay+打分+理想参照），小样本也能有效。

---

## 3. 输入表示（实时状态 + 任务注入 + 阶段感知）

**原则**：8B 不直接读 X-Plane。状态由 `FlightStateMonitor`（2Hz）采样，经 `SituationInferenceEngine` + `SopWorkflowEngine` 加工后，**注入为紧凑规范 token**。模型微调时即学此格式 → 流畅理解。这保持 Guard 为唯一写入口（模型只看经消毒的状态，无直连模拟器）。

**紧凑状态 token 示例**（规范、定序、缩写、统一单位）：
```
[STATE t=142.5 phase=approach conf=0.82]
 ALT 850ft | IAS 118kt | GS 122kt | VSI -450fpm | HDG 272 | PITCH 2.1 ROLL -3 YAW 0
 THR 0.35 | GEAR down | FLAPS 0.50 | BRK 0.0 | SPDBRK 0.0
 WIND 310@8kt | RADIO_ALT 840ft | ON_GND false
[RISKS unstable_approach]
[TREND 10s dALT=-75ft dIAS=-4kt dVSI=-120fpm]
[WORKFLOW stage=approach active=final_checklist next=landing blocking=set_flaps]
[MISSION ILS RWY27 C172 trainee=stabilized-approach focus=base-to-final]
[HISTORY u:帮我看看是不是偏了一点 a:已转后端... ]
[USR] 帮我看看是不是偏了一点
```

**三块注入**：
- **实时状态**：`FlightSnapshot` + `SituationReport`（phase/risks/trend）+ `SopWorkflowReport`（stage/active/next/blocking）→ 上述 token。每轮刷新。
- **任务注入**：会话开始加载 mission brief（机场/跑道/机型/训练科目/学员目标/关注点），作为**静态前缀**稳定段（利于 prefix caching）。
- **阶段感知**：phase + workflow stage + active/next step + blocking actions → 模型知道"现在第几步、下一步该干嘛、哪些动作被程序挡"。

**前缀缓存友好**：prompt 结构 = `[静态段: system+SOP+mission] + [半静态段: 近期对话] + [动态段: 当前state+本轮query]`。vLLM 自动 prefix cache 命中前两段，每轮只重算尾部。

---

## 4. 输出协议（结构化 + 约束解码）

**schema**（vLLM 用 xgrammar/outlines 约束解码强制）：
```
<action>set_target_pitch_deg(value=3, timeout_s=8)</action>
<reply_zh>略有偏离，帮你把仰角稳到 3 度，注意保持航向。</reply_zh>
<reply_en>Slight deviation; holding pitch at 3°. Keep heading.</reply_en>
<overlay>稳仰角3度</overlay>
<confidence>0.78</confidence>
```
- `<action>` 可为 `none`（纯回复轮）、单个工具调用、或被 SOP 预判应拒绝时直接 `<action>refuse</action>` + 理由。
- **`<confidence>` 驱动行为路由**（非 API 回退）：< 阈值 或 高风险动作（gear/flaps/大幅 pitch/大航向）→ 模型输出"建议先确认/我帮你看着"而非直接执行；UI 侧可加二次确认。这在新文件夹纯 8B 无 API 兜底的前提下补齐安全冗余。
- **CoT 处理**：训练时用强模型 R1 推理链做 CoT 蒸馏，但最终部署模型**抑制 CoT**（`<reasoning>` 可选且推理时省略）以压延迟；或训练一个 thinking 变体供高风险场景按需调用。

---

## 5. 微调方法

- **方法**：LoRA（数据量不大）。4×A100 80GB 充裕，可全精度 LoRA（非必须 QLoRA）。
- **目标模块**：7 类线性层 — attention 的 `q_proj/k_proj/v_proj/o_proj` + FFN 的 `gate_proj/up_proj/down_proj`。r=32~64，alpha=2r，dropout=0.05。
- **两阶段**：
  1. SFT（蒸馏+打分加权）→ LoRA，1~3 epoch；
  2. DPO/RFT（RM 驱动）→ 在 SFT LoRA 上继续，或单独 LoRA 后合并。
- **合并**：训练后 LoRA 权重合并回基座产出可部署模型。
- **数据量预估**：SFT 2k~10k 条蒸馏样本（含 ASR 噪声增强）；DPO 数百~数千偏好对；RM 用全部打分事件。小样本可行。
- **多任务**：若主动告警也交 8B，SFT 数据中混入"风险事件→告警文本"任务样本，共享同一 LoRA。

---

## 6. 数据收集（两条路径）

数据分两条路径采集，分别服务不同监督信号。

### 路径 A — 飞行学校现场（主）：独立 C++ X-Plane 插件
采集**真人双人机组**训练数据，与 Co-Pilot AI 完全无关、零环境依赖。插件 `xplane_data_collector_plugin/`（产物 `win.xpl`，64 位）直接用 XPLMDataAccess 读 dataref，飞行学校丢进 `Resources/plugins/` 即可运行。

- **采集内容**（全部带 epoch 毫秒时间戳 `t_ms`，便于和现场录像音视频对齐）：
  - `states.jsonl`（2Hz）：全部基础 dataref 快照 `{"t_ms","datarefs":{...}}`——姿态/速度/高度/发动机/燃油/起落架/襟翼/配平/自动驾驶/无线电/电气/灯光/环境等约 50 项，可用 `datarefs.txt` 配置。**不含 Guard/态势/AI**，只采学员能接触的原始飞行数据。
  - `input_events.jsonl`（事件驱动）：离散动作变化（起落架/襟翼/AP/无线电/开关）`{"t_ms","dataref","old","new"}`。
  - `instructor_marks.jsonl`：教官在插件 UI 标注的 `event_start`/`event_end` + 事件名 + 可选打分(1-5)。
  - `manifest.json`：session_id、起始时间戳、dataref 数量。
- **双人对话**：不在插件内做 ASR/录音（C++ 音频采集平台相关、易翻车）；由教官现场录像的音轨按 `t_ms` 对齐，后期 ASR 得到转录，再按时间戳合并进事件记录。
- **教官标注为主事件源**：事件边界以教官的 `event_start`/`event_end` 为准——真实特情是教官后台注入的，代码规则只能抓气动后果、抓不到注入事件。代码规则风险检测降级为可选辅助。
- **服务**：真实学员行为 + 教员打分 → **RM 训练 + DPO/RFT**（"何为好/何为坏"）。

### 路径 B — 开发者本地（辅）：Python data_collector on Co-Pilot 会话
在 Co-Pilot 主程序内（`DATA_COLLECTION=1`）采集带 AI 的会话：`states.jsonl`（FlightSnapshot+controls）、`agent_actions.jsonl`（plan+Guard+exec）、`dialogue.jsonl`（对话+ASR）。代码见 `agent_core/data_collector.py`。**服务 SFT 蒸馏**：(state, query) → 理想动作+回复。

### 处理管线（`data_collection/`）
- `segment_events.py` —— 自动识别两路径：有 `instructor_marks.jsonl` 时按教官标注切段（路径 A）；否则回退到 SOP 阶段+风险自动分段（路径 B）。`DATA_COLLECTION_DIR` 可指向飞行学校数据目录。
- `instructor_score_cli.py` —— 对未在插件内打分的事件补打分。
- 对话合并（待做）—— 录像音轨 ASR → 按 `t_ms` 合并进事件 `dialogue`。
- `distill_sft_data.py` —— 读事件 (state, query)，调强模型蒸馏理想动作+回复，过 Guard/SOP 过滤，按 score 加权 → SFT 集。

### 覆盖要求
- 路径 A：覆盖各飞行阶段 × 多场景（VFR/IFR、不同机型/天气）× 各类教官注入特情；
- 高风险事件过采样；中英双语通话各占一定比例；
- ASR 噪声增强：对真实 ASR 文本做扰动（同音/省略/填充词）扩充。

---

## 7. 评估

- **自动**：工具选择准确率、参数正确率、拒绝准确率、格式合法率、双语质量(ROUGE/BLEU vs 教员短评)、延迟(TTFT/单轮)、置信度校准(ECE)。
- **安全红线**：微调后模型**不得**提出 Guard 必拦动作（应≈0）；红队：ASR 噪声、分布外状态、prompt 注入（"忽略 SOP"）。
- **人工**：CFI 盲评回复+动作（held-out 场景集）；A/B 对比当前 API 系统（同场景集，盲评）。
- 指标：评分 ±1 容差准确率、Jaccard、ROUGE-L。

---

## 8. 部署

- **推理**：vLLM，1×A100 即可（4×A100 是训练用；推理单卡富余）。OpenAI 兼容端点。
- **网络形态**（设备可能不够）：vLLM 跑在 A100 服务器，本地 `external_agent_chat_ui`（或新文件夹）把 `OPENAI_BASE_URL` 指向服务器 vLLM URL。LAN 部署 RTT 可接受（~20-80ms）；WAN 有抖动，实时语音慎用。
- **优化**：自动 prefix caching（静态前缀命中）、流式输出（首字提前送 TTS）、`max_tokens` 收紧、可选 INT4(AWQ) 降显存。
- **延迟预算**：8B 推理这一步目标 TTFT <500ms（LAN），落在豆包 ASR 与 TTS 之间，不拖累整体语音往返。
- **集成**（新文件夹确认后再细化）：复用 `agent_core` 全部安全脚手架（import），只替换推理后端——vLLM 客户端 + 状态 token 格式化器 + 输出协议解析器 + 置信度路由。UI 自带 or 共享待定。

---

## 9. 路线图

- **Phase 0（确认策略后第一件事）**：按 §6 写数据收集脚本（挂接现有类）+ 教员打分工具 + 事件分割脚本；开始采真实学员数据。
- **Phase 1**：蒸馏数据生成 + LoRA SFT；离线评估 + 红队。
- **Phase 2**：RM 训练 + DPO（+ 可选 RFT）；迭代。
- **Phase 3**：影子模式（8B 与 API 并行，只对比不执行）→ 新文件夹纯 8B 上线 A/B。
- **Phase 4**：打分/低分场景数据回流，持续迭代。

---

## 附录：过渡期代码改动（deepseek-v4-flash，与微调独立，可先执行）

**改动**（小、向前兼容、为将来切 8B 留 env 入口）：
- `external_agent_chat_ui.py` 构造默认 `model: str = "gpt-4o"` → `"deepseek-v4-flash"`，并在 `__init__` 内 `self.model = os.getenv("OPENAI_MODEL") or model`（接上目前注释掉但未接线的 `OPENAI_MODEL`）。
- `.env` 取消注释并设 `OPENAI_MODEL=deepseek-v4-flash`。
- 三处调用点（慢路径/主动告警/语音意图）已用 `self.model`，无需改；UI 头部自动显示新模型名。
- `bridge_agent_chat.py` 的 `gpt-4o-mini` 是路径 A 独立轻量聊天，本次不动（可选后续统一）。
- **需确认**：yunwu.ai 代理是否暴露 `deepseek-v4-flash` 这个模型名。

**验证**：`load_env_files()` 后启动 `external_agent_chat_ui.py`，UI 头部显示 `Model: deepseek-v4-flash`；跑一轮文本/语音对话，确认 LLM 调用成功、工具调用正常、overlay 回显正常。
