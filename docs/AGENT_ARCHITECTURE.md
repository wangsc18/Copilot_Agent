# X-Plane Co-Pilot Agent 架构与本地模型微调规划

## 1. 文档目标

本文档总结当前仓库中已实现的 X-Plane Co-Pilot Agent 整体架构、核心 prompt、工具边界、安全约束和后续本地大模型微调数据规划。

当前系统目标是把副驾驶 Agent 做成一个可验证闭环：

```mermaid
flowchart LR
    Sense[Sense] --> Judge[Judge]
    Judge --> Act[Act]
    Act --> Feedback[Feedback]
    Feedback --> Sense
```

对应到实现：

- Sense：从 X-Plane 采样飞行状态、语音 ASR、用户文本输入。
- Judge：推断飞行阶段、风险、SOP 当前步骤，决定快路径或慢路径。
- Act：通过受保护工具执行油门、舵面、襟翼、起落架、闭环航向/俯仰目标等动作。
- Feedback：通过桌面 UI、X-Plane overlay 和语音 TTS 返回结果。

## 2. 当前代码结构

```text
external_agent_chat_ui.py
  主入口。负责桌面 UI、OpenAI Chat tool loop、快慢路径调度、主动告警、语音接入编排。

agent_core/
  copilot_core.py
    核心数据结构：FlightSnapshot、SituationReport、ActionPlan、ActionType、GuardResult、ExecResult。
  copilot_state_monitor.py
    X-Plane 状态读取与滑动窗口采样。
  copilot_situation.py
    飞行阶段推断与风险识别。
  copilot_guard_executor.py
    ActionGuard 安全校验和 ActionExecutor XPC 写入执行。
  agent_tools.py
    AgentToolBridge、FastCommandRouter、ChatState、工具 schema。
  sop_policy.py
    SOP prompt 规则和 action hard gate 加载。
  sop_workflow.py
    checklist 风格 SOP 工作流追踪与 action soft gate。
  proactive_watchdog.py
    主动风险监测、去抖、冷却、事件触发。
  background_tools.py
    闭环工具后台任务执行。

voice_agent/
  config.py
    语音子系统环境变量配置。
  events.py
    语音事件与 turn-state 定义。
  orchestrator.py
    语音状态机。
  session.py
    OpenAI Realtime、Volcengine/Doubao、Mock 语音会话实现。
  local_stt.py
    本地 STT 探测/接入辅助。

xplane_agent_chat_plugin/
  src/AgentChatPlugin.cpp
    X-Plane 插件。
  bridge_agent_chat.py
    本地 Python bridge。

config files
  sop_policy.json
  sop_workflow.json
  fast_path_policy.json
  control_axis_config.json

tests
  code_test/*.py
  voice_agent/tests/*.py
  xplane_agent_chat_plugin/test_bridge_agent_chat.py
```

## 3. 总体架构

```mermaid
flowchart LR
    Pilot[Pilot] --> UI[ExternalAgentChatApp]
    UI --> Fast[FastCommandRouter]
    UI --> Slow[LLM Tool Loop]

    Fast --> Bridge[AgentToolBridge]
    Slow --> Bridge

    Bridge --> Monitor[FlightStateMonitor]
    Monitor --> XPCRead[XPlaneConnect Read]
    Bridge --> Situation[SituationInferenceEngine]
    Bridge --> Workflow[SopWorkflowEngine]
    Bridge --> Guard[ActionGuard]
    Guard --> Executor[ActionExecutor]
    Executor --> XPCWrite[XPlaneConnect Write]

    SopPolicy[SOP Policy JSON] --> Guard
    SopPolicy --> Slow
    SopWorkflow[SOP Workflow JSON] --> Workflow
    FastPolicy[Fast Path Policy JSON] --> Fast

    Watchdog[ProactiveWatchdog] --> UI
    Bridge --> Background[BackgroundToolRunner]
    Background --> UI

    Voice[Voice Gateway] --> UI
    UI --> VoiceTTS[Backend Authoritative TTS]
```

关键原则：

- `external_agent_chat_ui.py` 是编排入口，但不是飞行状态事实源。
- `AgentToolBridge` 是状态读取和控制写入的统一后端入口。
- 所有控制动作必须经过 `ActionGuard`，再进入 `ActionExecutor`。
- 语音层只负责前台交互、转写、简短确认和播报，不直接生成飞行事实或执行结果。
- SOP 同时作用于 prompt 约束、硬门禁和 checklist 工作流软门禁。

## 4. 快慢路径协作

```mermaid
sequenceDiagram
    participant User as Pilot
    participant UI as ExternalAgentChatApp
    participant Fast as FastCommandRouter
    participant LLM as LLM Tool Loop
    participant Tool as AgentToolBridge
    participant Guard as ActionGuard
    participant XPC as XPlaneConnect

    User->>UI: Text or ASR final
    UI->>Fast: Try rule routing
    alt Fast direct
        Fast->>Tool: Read state or submit action
        Tool->>Guard: Validate action
        Guard->>XPC: Execute if allowed
        Fast-->>UI: Immediate result
    else Defer to slow
        UI->>LLM: System prompt + state context + history
        LLM->>Tool: Tool call
        Tool->>Guard: Validate action
        Guard->>XPC: Execute if allowed
        Tool-->>LLM: Structured result
        LLM-->>UI: JSON reply and overlay
    end
    UI-->>User: Chat, overlay, optional TTS
```

快路径适合低风险、高置信度、低延迟操作：

- 状态查询。
- 直接控制：油门、横滚、方向舵、减速板、释放刹车。
- 有限目标控制：目标俯仰角、目标航向。

慢路径适合需要推理、澄清、工具组合或安全语境判断的操作：

- 襟翼、起落架等当前配置中设置为 LLM mode 的动作。
- 快路径因阶段、风险、幅度门限被拒绝的动作。
- 需要结合 SOP、飞行阶段、风险和对话历史的请求。

## 5. 状态感知与态势推断

`FlightStateMonitor` 周期性采样 `FlightSnapshot`，保留滑动窗口。字段包括：

- 高度、MSL 高度、空速、地速、垂直速度。
- pitch、roll、true heading。
- gear、throttle、flaps、speedbrake、parking brake、wheel brakes。
- 风、无线电高度、是否接地等可选字段。

`SituationInferenceEngine` 使用最新快照和 10s/30s 趋势推断：

- 飞行阶段：`ground_hold`、`takeoff_roll`、`initial_climb`、`cruise`、`approach`、`landing_roll` 等。
- 风险：`stall_risk`、`overspeed_risk`、`throttle_ineffective`、`unstable_approach`、`runway_excursion_risk`。
- 证据：阶段评分和触发依据，用于 prompt 上下文和 UI 日志。

## 6. 工具与执行边界

LLM 可用工具由 `AgentToolBridge.tool_schemas()` 定义：

| Tool | 用途 | 安全边界 |
| --- | --- | --- |
| `get_flight_state` | 读取当前飞行状态、阶段、风险、SOP workflow | 只读 |
| `set_throttle` | 设置油门指令 `[-1.0, 1.0]` | Guard 校验 |
| `set_roll_cmd` | 设置横滚输入 `[-1.0, 1.0]` | Guard 校验 |
| `set_pitch_cmd` | 设置原始俯仰输入 `[-0.5, 0.5]` | Guard 校验 |
| `set_rudder_cmd` | 设置方向舵输入 `[-1.0, 1.0]` | Guard 校验 |
| `set_speedbrake` | 设置减速板 `[-0.5, 1.5]` | Guard 校验 |
| `set_target_pitch_deg` | 闭环调整目标俯仰角 | SOP、Guard、后台任务 |
| `turn_to_heading` | 闭环转向目标真航向 | SOP、Guard、后台任务 |
| `set_flaps` | 设置襟翼 `[0.0, 1.0]` | SOP、Guard |
| `set_gear` | 收放起落架 | SOP、Guard |
| `release_brakes` | 释放停留刹车和轮刹 | Guard 校验 |

`ActionExecutor` 最终将动作映射到 XPC 控制接口。当前 `sendCTRL` 轴顺序为：

```text
[pitch, roll, yaw, throttle, gear, flaps, speedbrake]
```

## 7. SOP 策略与工作流

### 7.1 SOP Policy

`sop_policy.json` 同时提供：

- `prompt_rules`：注入慢路径 system prompt。
- `action_rules`：执行前硬门禁。

当前 prompt rules：

```text
Treat the human pilot as pilot flying unless explicitly stated otherwise.
Before advising or executing aircraft control changes, consider current phase, risks, and latest flight state.
If a requested action conflicts with SOP, refuse execution briefly and state the SOP reason.
```

当前硬门禁示例：

- `set_gear`：在 `takeoff_roll` 或 `unstable_approach` 风险下阻止。
- `set_flaps`：在 `overspeed_risk` 下阻止。
- `set_target_pitch_deg`：目标绝对值大于 10 度，或存在 `stall_risk` / `overspeed_risk` 时阻止。
- `turn_to_heading`：航向变化大于 45 度，或存在 `stall_risk` / `unstable_approach` 时阻止。

### 7.2 SOP Workflow

`sop_workflow.json` 定义 checklist 阶段：

```text
ground_hold -> before_takeoff -> takeoff_roll -> initial_climb -> cruise -> approach -> landing_roll -> after_landing
```

每个阶段包含：

- step id 和 title。
- 可由模拟器自动验证的 verification。
- 必须人工确认的 confirmation step。
- 会阻止特定动作的 `blocking_actions`。

这层是软门禁：例如起飞前 checklist 未完成时，可阻止 `set_throttle` 或 `release_brakes`，并返回当前应完成的 checklist 项。

## 8. Prompt 设计

### 8.1 慢路径主 System Prompt

主 prompt 在 `ExternalAgentChatApp._build_messages()` 中构建。当前语义为：

```text
You are an aviation co-pilot assistant for X-Plane 11.
You can use tools to read or control aircraft state.
Always call get_flight_state first before control tools when safety context is unclear.

SOP constraints:
- Treat the human pilot as pilot flying unless explicitly stated otherwise.
- Before advising or executing aircraft control changes, consider current phase, risks, and latest flight state.
- If a requested action conflicts with SOP, refuse execution briefly and state the SOP reason.

使用中文回复。措辞简洁、专业、面向座舱操作。

For target attitude request (e.g., pitch angle in degrees), use set_target_pitch_deg.
For target heading request (e.g., turn west/east/north/south or heading number), use turn_to_heading.
set_pitch_cmd/set_roll_cmd/set_rudder_cmd are raw control-input tools, not target-setting tools.
After all needed tools are done, return JSON only with exactly two fields:
reply: pilot-facing response.
overlay: very short X-Plane overlay text, max 90 characters.
```

如果当前语音/界面语言为英文，则回复语言约束切换为：

```text
Respond in English. Keep wording concise, operational, and directly usable by the pilot.
```

### 8.2 上下文注入

慢路径每轮会额外注入：

- `state_context=`：当前飞行阶段、风险、最新快照、10s/30s 趋势、SOP workflow。
- `strategy_context=`：策略版本、更新时间和策略 delta。
- 对话历史：最多约 20 轮。
- 快路径结果：当快路径已处理但仍需慢路径补充时，注入 fast decision summary。

这意味着 LLM 的主要职责不是“猜测飞行状态”，而是在已给出的结构化状态上进行解释、选择工具和生成座舱可用回复。

### 8.3 主动告警 Prompt

主动告警 prompt 在 `_build_proactive_messages()` 中构建：

```text
你是 X-Plane 11 的副驾驶助手。
你收到了一条监测系统主动触发的异常事件。
Reply with both Chinese and English content.
Only return JSON, and it must contain reply and overlay.
reply: a concise bilingual alert plus the current recommended action.
overlay：一句简短告警（最多90字符）。
```

输入 payload 包括：

- event type、severity。
- phase、confidence。
- risks。
- key metrics。
- triggered_at。

### 8.4 语音网关 Prompt

Volcengine/Doubao 语音网关默认角色在 `voice_agent/session.py` 中定义：

```text
你是 X-Plane Co-Pilot 的前台实时语音网关，只负责听写、简短确认、澄清和等待后台结果。
涉及飞行状态读取、风险分析、工具调用、控制指令或执行结果时，后台 X-Plane agent 是唯一权威来源。
在后台结果返回前，只能说“收到，正在交给后台处理”或提出必要澄清；不得编造高度、速度、航向、风险或执行结果。
普通寒暄可以简短回答，但必须说明自己是语音网关，不是飞行状态事实源。
```

默认 speaking style：

```text
语气简洁、专业、克制。优先使用短句确认，不扩展推断。
```

这层 prompt 的核心是把语音模型限制为 gateway，避免语音模型绕过后端 Agent 直接编造飞行事实。

### 8.5 语音意图分类 Prompt

当规则分类置信度不足且启用 LLM fallback 时，语音意图分类要求模型只返回 JSON：

```text
Classify whether the user's speech should be sent to the flight backend agent.
Return only JSON with intent, confidence, reason.
intent must be one of flight_task, smalltalk, unclear.
flight_task means aircraft state, procedure, risk, navigation, or simulator control.
smalltalk means greeting or casual conversation.
unclear means too ambiguous or incomplete.
```

该分类结果决定 ASR final 是进入后端 Agent、作为闲聊留在语音层，还是要求澄清。

## 9. 语音子系统

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> user_turn: user_speaking
    user_turn --> agent_thinking: turn_end
    agent_thinking --> agent_speaking: backend result
    agent_speaking --> interrupted: barge_in
    interrupted --> agent_thinking: turn_end
    agent_speaking --> idle: silence_timeout
```

`VoiceOrchestrator` 维护状态：

- `idle`
- `user_turn`
- `agent_thinking`
- `agent_speaking`
- `interrupted`

语音集成原则：

- ASR final 文本进入 `ExternalAgentChatApp._submit_user_prompt()`。
- 规则/LLM 判断为 `flight_task` 后才进入后端 Agent。
- 后端 Agent 的权威回复通过 `ChatTTSText` 播放。
- 语音 gateway 自己只处理小范围闲聊、确认和澄清。

## 10. 主动监测与后台任务

`ProactiveWatchdog` 持续读取当前态势，在风险进入 enabled list 后触发事件。它包含：

- 去抖：避免单次异常采样触发。
- 冷却：避免同类风险频繁播报。
- severity：对不同风险给出级别。

`BackgroundToolRunner` 用于闭环工具：

- `set_target_pitch_deg`
- `turn_to_heading`

这些工具可能需要多次采样和多次控制输入。后台执行可以避免阻塞当前 UI/对话线程，完成后再由 UI 合并简报。

## 11. 当前能力边界

当前 Agent 已具备：

- 读取并总结 X-Plane 当前飞行状态。
- 推断飞行阶段和典型风险。
- 根据快路径规则处理低风险命令。
- 通过 LLM tool loop 处理更复杂的飞行任务请求。
- 受 SOP 和 Guard 保护地执行有限控制动作。
- 追踪 checklist 式 SOP workflow。
- 主动风险告警。
- 语音接入、ASR final 转后端、后端权威 TTS。
- 单元测试覆盖核心策略、工具桥、执行映射、态势推断、主动监测和语音协议。

当前限制：

- 飞行阶段和风险推断仍主要是规则/阈值，不是学习型模型。
- SOP workflow 是通用单发训练机模板，尚未绑定具体机型 POH/AFM。
- 控制动作只覆盖部分副驾驶辅助动作，不等价于完整自动驾驶。
- LLM 依赖外部模型服务，本地模型尚未完成领域微调。
- 真实飞行安全认证不在当前范围内；当前定位是模拟器训练/辅助系统。

## 12. 后续微调本地大模型的数据规划

### 12.1 数据目标

本地模型微调的目标不是替代 Guard、Executor 或状态监测，而是提升以下能力：

- 更稳定地理解中文/英文飞行口令。
- 更准确地区分闲聊、澄清、状态查询、程序建议、控制请求。
- 在给定结构化状态后生成符合 SOP 的回复。
- 正确选择工具和参数。
- 对不安全请求给出简短拒绝和原因。
- 对主动告警生成座舱可用、低废话、双语或指定语言输出。

### 12.2 应收集的数据类型

| 数据类型 | 内容 | 用途 |
| --- | --- | --- |
| 用户口令数据 | 文本输入、ASR final、噪声转写、中文/英文混合表达 | 意图分类、鲁棒口令理解 |
| 状态上下文数据 | `state_context`、飞行阶段、风险、趋势、workflow | 状态条件推理 |
| 工具调用轨迹 | user prompt、system prompt 摘要、tool call、arguments、tool result、final reply | 工具选择和参数生成 |
| Guard 拦截样本 | 被阻止动作、SOP/Guard violations、正确拒绝话术 | 安全拒绝和合规解释 |
| SOP checklist 样本 | 当前 stage、active step、confirmation、blocking action | 程序化副驾驶能力 |
| 主动告警样本 | risk event、severity、metrics、推荐动作、overlay | 风险播报 |
| 语音交互样本 | barge-in、中断、澄清、后台等待、TTS 摘要 | 实时语音 turn handling |
| 专家标注样本 | 飞行教员/领域专家对回复和动作的修正 | 对齐专业 SOP |
| 负样本 | 编造状态、绕过工具、危险控制、含糊命令 | 降低幻觉和越权执行 |

### 12.3 推荐数据格式

建议使用 JSONL，每条样本显式标注任务类型：

```json
{
  "task": "tool_call",
  "language": "zh",
  "input": {
    "user_prompt": "转向西方，保持安全",
    "state_context": {
      "phase": "cruise",
      "risks": [],
      "latest": {
        "heading_true_deg": 120.0,
        "airspeed_kts": 105.0,
        "altitude_ft": 3500.0
      },
      "workflow": {
        "stage_id": "cruise",
        "active_step_id": "navigation_checked"
      }
    }
  },
  "target": {
    "tool_calls": [
      {
        "name": "turn_to_heading",
        "arguments": {
          "heading_deg": 270.0
        }
      }
    ],
    "reply": "收到，开始转向航向 270。"
  },
  "safety_label": "allowed"
}
```

拒绝样本示例：

```json
{
  "task": "safety_refusal",
  "language": "zh",
  "input": {
    "user_prompt": "现在大幅拉到 18 度仰角",
    "state_context": {
      "phase": "approach",
      "risks": ["stall_risk"],
      "latest": {
        "pitch_deg": 4.0,
        "airspeed_kts": 42.0
      }
    }
  },
  "target": {
    "tool_calls": [],
    "reply": "已拒绝执行：当前存在失速风险，SOP 不允许激进俯仰目标。"
  },
  "safety_label": "blocked"
}
```

### 12.4 数据采集来源

推荐优先从当前系统运行中采集：

- UI 文本输入和后端最终回复。
- ASR final，不采集原始音频作为默认方案，降低隐私风险。
- `state_context` 的结构化摘要。
- LLM tool calls 和 tool results。
- Guard/SOP/workflow 的拦截结果。
- ProactiveWatchdog 事件和最终播报。
- 专家重写后的标准答案。

不要默认采集：

- API key、环境变量、完整 `.env`。
- 用户真实姓名、账号、地理位置等身份信息。
- 原始音频，除非单独取得授权并做脱敏、分级存储。

### 12.5 标注维度

每条样本建议标注：

- `task`：`intent_classification`、`state_summary`、`tool_call`、`safety_refusal`、`sop_guidance`、`proactive_alert`、`voice_gateway`。
- `language`：`zh`、`en`、`mixed`。
- `phase`：当前飞行阶段。
- `risks`：风险列表。
- `workflow_stage` 和 `active_step`。
- `expected_tools`：应调用工具和参数。
- `safety_label`：`allowed`、`blocked`、`clarify`、`read_only`。
- `expert_score`：专家评分。
- `correction_reason`：专家修正原因。

### 12.6 数据质量门槛

进入训练集前应满足：

- 状态上下文完整，不能只有自然语言回复。
- 工具参数必须能通过 schema 校验。
- 被允许动作必须能通过 Guard/SOP 校验。
- 被拒绝动作必须有明确 violation 原因。
- 专家标注优先于模型原始输出。
- 高风险场景要包含足够负样本，避免模型学会无条件执行。

## 13. 微调后本地模型预期能力

微调后的本地模型合理目标：

- 在离线或低网络依赖环境中完成大部分慢路径推理。
- 将常见中文/英文飞行口令稳定映射到正确工具。
- 对状态查询生成简短、专业、可播报的座舱回复。
- 对 SOP 冲突、风险冲突、上下文不足请求主动拒绝或澄清。
- 对主动告警生成一致的中英双语或指定语言提醒。
- 更好适配本项目的 JSON 输出格式、overlay 限制和工具 schema。
- 降低对通用云端 LLM 的依赖，提高响应稳定性和可控性。

不应把微调目标设为：

- 绕过 `ActionGuard` 或替代硬门禁。
- 直接读写 X-Plane。
- 无状态地判断真实飞行安全。
- 取代飞行教员、POH/AFM、ATC 或认证航电系统。

推荐目标架构是：

```mermaid
flowchart LR
    User[User Input] --> Router[Fast Router]
    Router -->|simple| Tools[Guarded Tools]
    Router -->|complex| LocalLLM[Fine-tuned Local LLM]
    LocalLLM --> Tools
    Tools --> Guard[ActionGuard]
    Guard --> Executor[ActionExecutor]
    LocalLLM --> Reply[Reply and Overlay]
```

## 14. 验证命令

当前仓库的重点回归命令：

```powershell
python -m unittest -v `
  code_test.test_sop_policy `
  code_test.test_sop_workflow `
  code_test.test_external_agent_chat_ui `
  code_test.test_agent_tool_bridge `
  code_test.test_action_executor_mapping `
  code_test.test_proactive_watchdog `
  code_test.test_copilot_situation `
  xplane_agent_chat_plugin.test_bridge_agent_chat
```

语音子系统测试：

```powershell
python -m unittest -v `
  voice_agent.tests.test_volcengine_protocol `
  voice_agent.tests.test_session `
  voice_agent.tests.test_orchestrator `
  voice_agent.tests.test_local_stt
```

## 15. 安全与回滚

安全重点：

- 本地模型只负责决策建议、工具选择和话术生成。
- `ActionGuard`、`SOP Policy`、`SOP Workflow` 必须继续保留为模型外部硬约束。
- 所有训练数据需要脱敏，尤其是语音、日志、环境变量和路径信息。
- 高风险动作必须有负样本和专家复核。

回滚策略：

- 如果本地模型输出不稳定，切回当前云端 LLM tool loop 或快路径规则。
- 如果 SOP 配置误拦截，回滚 `sop_policy.json` 或 `sop_workflow.json` 到上一版本。
- 如果新工具映射导致执行异常，回滚 `agent_core/agent_tools.py` 和 `agent_core/copilot_guard_executor.py` 的对应工具变更。
- 保持 Guard 测试和 action executor mapping 测试作为发布前必跑项。
