# X-Plane Co-Pilot Agent Technical Design

## 1. Purpose

The X-Plane Co-Pilot Agent is an aviation assistance agent designed for simulator-based flight training and operational support. Its core purpose is to provide a verifiable closed loop between aircraft state perception, situation assessment, guarded action execution, and pilot-facing feedback.

The agent is not designed as a certified autopilot or a replacement for the pilot, instructor, aircraft manuals, or air traffic control. It is designed as a supervised co-pilot assistant that can read simulator state, reason over flight context, recommend actions, execute limited guarded controls, and explain its decisions in concise cockpit-oriented language.

## 2. Design Objectives

The agent is built around five objectives:

1. **State Awareness**: Maintain a structured view of aircraft state, flight phase, trends, and risk indicators.
2. **Operational Reasoning**: Interpret pilot requests in the context of the current flight situation and SOP constraints.
3. **Guarded Execution**: Route every control action through explicit safety checks before simulator write access.
4. **Human-Centered Feedback**: Return short, actionable responses suitable for cockpit use and optional voice playback.
5. **Verifiability**: Keep state, decisions, tool calls, SOP checks, and execution results inspectable and testable.

## 3. Agent-Level Architecture

At the agent level, the system follows a sense-decide-act-feedback pattern.

```mermaid
flowchart LR
    Input[Pilot Input] --> Router[Intent and Path Router]
    Router --> State[Flight State Perception]
    State --> Reasoning[Situation and SOP Reasoning]
    Reasoning --> Decision[Action or Advice Decision]
    Decision --> Guard[Safety Guard]
    Guard --> Execution[Guarded Execution]
    Execution --> Feedback[Pilot Feedback]
    Feedback --> Input
```

The agent combines deterministic rules with model-based reasoning:

- A fast path handles simple, low-risk, high-confidence requests.
- A slow path uses an LLM tool loop for requests that need context, tool selection, explanation, or SOP-sensitive reasoning.
- A safety guard remains outside the model and is always applied before control execution.

## 4. Functional Capabilities

### 4.1 Flight State Understanding

The agent continuously reasons over simulator-derived flight state, including:

- altitude, airspeed, ground speed, and vertical speed;
- pitch, roll, and true heading;
- throttle, gear, flaps, speedbrake, and brake status;
- optional wind, radio altitude, and ground-contact indicators.

From these signals, the agent infers high-level flight phases such as ground hold, takeoff roll, initial climb, cruise, approach, landing roll, and after landing. It also identifies operational risks, including stall risk, overspeed risk, unstable approach, throttle ineffectiveness, and runway excursion risk.

### 4.2 Pilot Intent Handling

The agent accepts pilot instructions from text or speech transcription. It classifies each request into operational categories such as:

- current-state query;
- procedure or checklist guidance;
- flight risk explanation;
- simulator control request;
- unclear request requiring clarification;
- non-operational small talk.

This separation prevents casual conversation or ambiguous speech from being treated as a flight-control command.

### 4.3 Tool-Based Action Model

The agent exposes aircraft interaction as explicit tools rather than free-form control. Representative tools include:

- reading current flight state;
- setting throttle, roll, pitch input, rudder, speedbrake, flaps, gear, and brakes;
- turning to a target heading;
- adjusting toward a target pitch angle.

Target-based tools are preferred for pilot-facing instructions such as "turn west" or "hold five degrees pitch." Raw control-input tools are treated as lower-level commands and are not used as substitutes for target-setting behavior unless the request explicitly requires them.

### 4.4 SOP-Aware Guidance

The agent uses SOP constraints in two ways:

- **Prompt-level constraints** guide the reasoning model to consider flight phase, risks, and current state before advising or executing actions.
- **Execution-level constraints** block actions that conflict with configured SOP rules or checklist workflow state.

This design allows SOP policy to remain editable while preserving a clear separation between language behavior and hard execution safety.

### 4.5 Proactive Risk Monitoring

In addition to responding to pilot input, the agent can proactively monitor risk conditions. When a configured risk becomes active and passes debounce and cooldown rules, the agent generates a concise alert with the current risk and recommended pilot action.

Proactive monitoring is designed to assist attention management, not to override the pilot.

## 5. Decision Flow

The agent uses a two-path decision flow.

```mermaid
sequenceDiagram
    participant Pilot as Pilot
    participant Router as Agent Router
    participant Fast as Fast Path
    participant Slow as LLM Tool Loop
    participant Guard as Safety Guard
    participant Exec as Execution Layer
    participant Reply as Feedback

    Pilot->>Router: Instruction or query
    Router->>Fast: Try deterministic handling
    alt Simple and safe
        Fast->>Guard: Validate planned action
        Guard->>Exec: Execute if allowed
        Exec-->>Reply: Structured result
    else Needs reasoning or blocked by fast gate
        Router->>Slow: Provide state and SOP context
        Slow->>Guard: Submit selected tool action
        Guard->>Exec: Execute if allowed
        Exec-->>Slow: Structured result
        Slow-->>Reply: JSON reply and overlay text
    end
    Reply-->>Pilot: Operational response
```

The fast path is used for low-latency operations such as state queries and simple guarded controls. The slow path is used when the request requires richer reasoning, target interpretation, SOP explanation, clarification, or response synthesis.

## 6. Prompt and Reasoning Policy

The main reasoning prompt defines the agent as an aviation co-pilot assistant for X-Plane. It instructs the model to:

- use tools to read or control aircraft state;
- call the flight-state tool first when safety context is unclear;
- consider SOP constraints before advising or executing control changes;
- refuse unsafe or SOP-conflicting actions briefly and with a reason;
- return a structured response containing pilot-facing text and short overlay text.

The voice gateway uses a stricter role policy. It is limited to transcription, short confirmation, clarification, and waiting for backend results. It must not invent aircraft state, risk analysis, tool results, or execution outcomes. Backend agent output remains the authoritative source for spoken operational responses.

## 7. Safety Model

The agent's safety model is based on layered controls.

```mermaid
flowchart TB
    Request[Pilot Request] --> Intent[Intent Filtering]
    Intent --> Context[State and SOP Context]
    Context --> Model[Reasoning Model]
    Model --> Tool[Tool Call]
    Tool --> Workflow[SOP Workflow Gate]
    Workflow --> Guard[Action Guard]
    Guard --> Executor[Execution]
```

The main safety properties are:

- no direct simulator write access from the language model;
- all control actions pass through a guard;
- SOP rules can block unsafe actions by phase, risk, or parameter magnitude;
- checklist workflow can block premature procedure actions;
- ambiguous voice commands can be classified as unclear and require clarification;
- proactive alerts inform the pilot but do not silently take authority.

This design intentionally keeps the final execution authority outside the model.

## 8. Interaction Modes

The agent supports three interaction patterns:

1. **Reactive text interaction**: the pilot enters an instruction or question, and the agent responds with advice, state summary, or guarded action execution.
2. **Voice-mediated interaction**: speech is transcribed, classified, routed to the backend agent when operational, and spoken back using backend-authoritative TTS.
3. **Proactive monitoring**: the agent observes flight state continuously and raises alerts when configured risk conditions become active.

These modes share the same state, reasoning, SOP, and guarded execution model.

## 9. Fine-Tuning Data Strategy

Future local-model fine-tuning should focus on improving the agent's reasoning and communication, not replacing the external safety guard.

Recommended training data categories include:

- pilot commands and ASR transcripts;
- structured flight-state context;
- intent classification labels;
- tool-call traces with arguments and results;
- blocked-action examples with SOP or guard violations;
- checklist workflow examples;
- proactive risk-alert examples;
- expert-corrected responses;
- negative examples involving hallucinated state, unsafe commands, or ambiguous instructions.

The expected outcome of fine-tuning is a local model that can more reliably map aviation language to the correct tool behavior, generate concise operational responses, ask for clarification when needed, and refuse unsafe actions consistently.

The fine-tuned model should not bypass the action guard, directly write to the simulator, or make safety-critical decisions without current structured state.

## 10. Expected Agent Maturity After Fine-Tuning

After domain-specific fine-tuning, the agent is expected to reach the following capability level:

- handle common Chinese and English simulator co-pilot commands with lower latency and fewer formatting errors;
- select appropriate tools and parameters from structured flight context;
- summarize state and risk in cockpit-ready language;
- produce consistent SOP-aware refusals;
- improve voice interaction robustness for noisy or partial commands;
- reduce dependency on a general-purpose cloud LLM for routine slow-path reasoning.

The target maturity is a reliable simulator co-pilot assistant for training and experimentation. It remains a supervised, non-certified agent whose execution authority is bounded by deterministic safety mechanisms.

## 11. Evaluation Criteria

The agent should be evaluated against:

- intent classification accuracy;
- tool selection accuracy;
- parameter correctness;
- SOP violation detection;
- refusal quality for unsafe requests;
- state-summary factuality;
- response conciseness;
- voice turn-handling robustness;
- regression coverage for guard and execution mappings.

High-risk scenarios should be evaluated with negative and adversarial examples, not only successful command examples.
