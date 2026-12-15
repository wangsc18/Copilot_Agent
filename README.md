# X-Plane 11 Co-Pilot

## 2026-08 Control Sequence Runtime

The default control path is now `LLM -> ControlSequencePlan (10 Hz) -> 10 Hz runtime -> XPC`.
The same lossless protocol is used for human-control training labels and online model output.

```mermaid
flowchart LR
    Pilot[Pilot Task] --> Auth[Task Authorization]
    Monitor[20 Hz State Monitor] --> Summary[2 Hz Semantic Summary]
    Monitor --> Log[10 Hz Persisted Observations]
    Summary --> Planner[LLM Planner]
    Auth --> Planner
    Planner --> Validate[Sequence Validator]
    Validate --> Controller[10 Hz Sequence Runtime]
    Controller --> XPC[XPlaneConnect]
```

The protocol covers all eight recorded control channels, but current live evaluation remains scoped
to the X-Plane 11 built-in C172SP. Unit tests verify round-trip and runtime behavior; active control
still requires live X-Plane calibration and instructor-supervised expansion by flight phase.

Runtime validation checks task generation, predecessor plan identity, plan bounds, and write results.
It does not use physical pilot input, envelope protection, SOP gates, or `ActionGuard` on this architecture-test path.

```dotenv
# Edit these entries in the repository-root .env file, then restart the Agent.
# Control mode: active writes to X-Plane; shadow computes without writing;
# manual rejects control execution.
COPILOT_CONTROL_MODE=active

# Control backend: sequence | timed_code | reactive_policy
COPILOT_CONTROL_BACKEND=sequence

# Aircraft-specific envelopes and verified reactive-controller limits.
COPILOT_AIRCRAFT_PROFILE=xp11-default-c172sp-v1

# Live feedback observation and persisted agent-dataset rates.
COPILOT_STATE_SAMPLE_HZ=20
COPILOT_STATE_COLLECTION_HZ=10

# Feedback-policy output budget and one bounded retry for clearly truncated JSON.
CONTROL_PLANNER_MAX_TOKENS=1600
CONTROL_PLANNER_RETRY_ON_TRUNCATION=true
CONTROL_PLANNER_TIMEOUT_S=8.0
```

```powershell

# Real-time LLM budgets. Defaults are shown.
$env:CONTROL_PLANNER_TIMEOUT_S="8.0"
$env:CONTROL_REPLAN_TIMEOUT_S="2.5"
$env:CONTROL_REPLAN_LEAD_S="3.0"
$env:CONTROL_REPLAN_GRACE_S="0.5"
$env:CONTROL_PLANNER_MAX_TOKENS="1600"
$env:CONTROL_PLANNER_RETRY_ON_TRUNCATION="true"
$env:CHAT_TIMEOUT_S="6.0"
$env:CHAT_MAX_TOKENS="400"
$env:OPENAI_MAX_RETRIES="0"

# DeepSeek V4 enables thinking by default. Real-time agent calls disable it.
$env:DEEPSEEK_THINKING_MODE="disabled"
```

Voice uses `VOICE_SAMPLE_RATE_HZ=16000` for ASR input and
`VOICE_TTS_SAMPLE_RATE_HZ=24000` for PCM TTS output.

```powershell
# Complete automated verification.
python -m unittest discover -p "test_*.py"
python -m compileall -q agent_core voice_agent data_collection external_agent_chat_ui.py

# Build causal control-sequence examples after event segmentation.
python data_collection/segment_events.py --all
python data_collection/build_control_sequence_sft.py

# Audit a collector session before using it for training.
python data_collection/verify_control_codec.py <session_dir>
```

X-Plane 11 Co-Pilot 是一个面向飞行辅助场景的本地副驾驶系统，核心目标是把“感知 - 判断 - 执行 - 反馈”做成一个可验证的闭环。

当前仓库的实现分成三层：
- `external_agent_chat_ui.py` 负责主入口、桌面 UI、快慢路径调度和语音编排
- `agent_core/` 负责飞行态势感知、风险判断、动作守卫和执行
- `voice_agent/` 负责实时语音会话、ASR/TTS 编排和意图分流
- `xplane_agent_chat_plugin/` 提供 X-Plane 内聊天插件与本地 Python Bridge

## 总体架构

```mermaid
flowchart LR
    Pilot[Pilot] --> UI[external_agent_chat_ui.py]
    UI --> Fast[Fast Router]
    UI --> Slow[LLM Tool Loop]
    Fast --> Tools[AgentToolBridge]
    Slow --> Tools
    Tools --> Monitor[FlightStateMonitor]
    Tools --> Runtime[ControlSequenceRuntime]
    Runtime --> Executor[ActionExecutor]
    Tools --> Legacy[Legacy Controls]
    Legacy --> Guard[ActionGuard]
    SOP[SOP Policy JSON] --> Loader[SOP Policy Loader]
    Loader --> Guard
    Loader --> Slow
    Guard --> Executor
    Executor --> XPC[XPlaneConnect]
    Monitor --> XPC
    UI --> Overlay[X-Plane UDP Overlay]

    Pilot --> Voice[Doubao Voice Gateway]
    Voice --> ASR[ASR Final]
    ASR --> Classifier[Voice Intent Classifier]
    Classifier -->|flight_task| UI
    Classifier -->|smalltalk| Voice
    Classifier -->|unclear| Voice
    UI -->|authoritative result| TTS[ChatTTSText Playback]
    TTS --> Voice
```

## 代码框架

```text
external_agent_chat_ui.py
  主入口：UI、快慢路径调度、语音编排、后台任务汇总

agent_core/
  copilot_core.py
    动作、计划、控制模式等核心数据结构
  control_sequence.py
    10 Hz 八通道控制协议、量化与无损编解码
  control_sequence_runtime.py
    10 Hz 逐 tick 重放、滚动计划替换、显式取消与超时处理
  copilot_state_monitor.py
    X-Plane 状态采样与窗口维护
  copilot_situation.py
    飞行阶段与风险推断
  copilot_guard_executor.py
    动作守卫、SOP 硬门禁与 XPC 执行器
  sop_policy.py
    可编辑 SOP 策略加载、prompt 摘要和内存校验
  agent_tools.py
    AgentToolBridge、FastCommandRouter、ChatState
  background_tools.py
    后台闭环工具任务
  proactive_watchdog.py
    主动风险监测

voice_agent/
  config.py
    语音配置
  events.py
    语音事件与状态
  orchestrator.py
    语音 turn-state 编排
  session.py
    Realtime provider 会话实现
  local_stt.py
    本地 STT 工具

xplane_agent_chat_plugin/
  src/AgentChatPlugin.cpp
    X-Plane 插件本体
  bridge_agent_chat.py
    本地 Python Bridge

code_test/
  主工程回归测试

voice_agent/tests/
  语音子系统测试
```

## 设计原则

1. 后台 X-Plane agent 是事实源、工具执行源和风险判断源。
2. 语音层只负责识别、转写、播报和对话承接，不直接写飞行事实。
3. `ControlSequencePlan` 仅经协议校验后直接进入 `ActionExecutor`；`ActionGuard` 只保留给旧工具路径。
4. 快路径优先处理低风险、低延迟请求；复杂推理进入 LLM tool loop。
5. 后台闭环任务支持异步执行，完成后由 UI 汇总结果，不打断当前对话。
6. SOP 约束仍用于普通对话和旧工具，不参与当前 `ControlSequencePlan` 架构测试路径。

## 关键路径

- 文本路径：用户输入 -> Fast Router -> `AgentToolBridge` / LLM tool loop -> UI 反馈
- 状态路径：`FlightStateMonitor` 采样 -> `SituationInferenceEngine` 推断 -> Guard/Watchdog 处理
- 语音路径：ASR final -> 意图分类 -> flight task 进入后端，闲聊/不清晰可回到语音层处理
- 旧工具 SOP 路径：启动时加载 `sop_policy.json` -> `ActionGuard` 校验旧式单动作工具

## 运行

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python external_agent_chat_ui.py
```

启用语音：

```powershell
$env:VOICE_ENABLED="true"
python external_agent_chat_ui.py
```

## 测试

```powershell
python -m unittest voice_agent.tests.test_volcengine_protocol voice_agent.tests.test_session code_test.test_external_agent_chat_ui
```

SOP harness 相关回归：

```powershell
python -m unittest -v `
  code_test.test_sop_policy `
  code_test.test_sop_workflow `
  code_test.test_agent_tool_bridge `
  code_test.test_action_executor_mapping `
  code_test.test_external_agent_chat_ui
```

更完整的回归：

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

## 配置文件

- `sop_policy.json`：可编辑 SOP 约束；专家可修改 `prompt_rules` 和 `action_rules`
- `fast_path_policy.json`：快路径策略
- `control_axis_config.json`：XPC 控制轴映射
- `voice_agent/config.example.env`：语音环境变量样例
- `voice_agent/.env.example`：语音运行环境样例

### SOP harness

`sop_policy.json` 是当前双人飞行任务 SOP harness 的入口。它的目标不是替代飞行专家规则，而是提供一个可审查、可修改、可测试的约束层。

- `prompt_rules`：注入慢路径 LLM system prompt，约束副驾驶 agent 的建议、拒绝和说明方式。
- `action_rules`：只校验旧式单动作和旧闭环工具，不处理 `ControlSequencePlan`。
- 低延迟策略：SOP 文件只在启动时加载一次，运行时使用内存中的 `dict` / `set` 判断，不增加额外 LLM 调用或网络请求。
- 失效策略：文件缺失或 JSON 解析失败时，系统使用保守默认 SOP，并在终端输出 warning。

## 相关文档

- `docs/AGENT_ARCHITECTURE.md`
- `docs/CONTROL_SEQUENCE_RUNTIME.md`
- `docs/POLICY_DATA_PIPELINE.md`
- `voice_agent/ARCHITECTURE.md`
- `voice_agent/RUNBOOK.md`
- `voice_agent/PLAN.md`
- `xplane_agent_chat_plugin/README.md`

## SOP Workflow Engine

The SOP system now has two layers:

1. `sop_policy.json` is retained for ordinary dialogue and legacy controls; it is not in the `ControlSequencePlan` execution path.
2. `sop_workflow.json` is the checklist workflow layer. It tracks the current standard operating stage, the active checklist step, completed steps, the next step, and the next stage.

Runtime flow:

```mermaid
flowchart LR
    Monitor[FlightStateMonitor] --> Situation[SituationInferenceEngine]
    Situation --> Workflow[SopWorkflowEngine]
    Workflow --> State[State Context]
    Workflow --> Gate[Legacy Workflow Gate]
    State --> Slow[LLM Tool Loop]
    Gate --> Guard[ActionGuard]
    Guard --> Executor[ActionExecutor]
```

The workflow engine uses a hybrid progression model:

- Flight phase and aircraft state can automatically advance stages or complete observable steps.
- Checklist items that cannot be verified from simulator data require explicit confirmation.
- Workflow soft blocks can stop clearly premature actions and return the checklist item that should be completed first.
- `sop_policy.json` only gates the legacy control tools.

The default `sop_workflow.json` is a generic single-engine training aircraft workflow. It is editable and should be replaced or refined when a specific aircraft manual or checklist is selected.


cessna 172
diamond 42ng
cessna citation
飞行中的具体仪表系统，NDB，VOR，ILS，GPS插件读取
