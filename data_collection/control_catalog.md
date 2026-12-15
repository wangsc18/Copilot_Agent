# 候选动作全集（Phase A）—— X-Plane 可控操作清单

> 目的：先穷举所有"飞行员可触发的、xpc 可写的"操作作为全集；再用真实学员数据
> （`infer_used_controls.py` 扫 `controls.jsonl` / `input_events.jsonl`）收敛出"学员实际
> 会用的子集"，去掉从不触发的，得到最终的模型动作集。
>
> dataref 为 X-Plane 通用写端（命令侧 `sim/cockpit2/...` 或 `sim/flightmodel2/...`），
> **部分需在训练机型上核对**（标记 ⚠️）。当前纳入 `ControlSequencePlan` 固定向量的 8 个标 ✅；原子动作不再直接暴露给模型。

## A. 主飞行操纵 + 动力（核心杆舵油门）
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| 升降舵（俯仰杆） | set_pitch_cmd | `sim/joystick/yoke_pitch_ratio` | [-1,1] | ✅ |
| 副翼（横滚杆） | set_roll_cmd | `sim/joystick/yoke_roll_ratio` | [-1,1] | ✅ |
| 方向舵 | set_rudder_cmd | `sim/joystick/yoke_heading_ratio` | [-1,1] | ✅ |
| 油门 | set_throttle | `sim/flightmodel/engine/ENGN_thro[0]`（或 `…/actuators/throttle_ratio[0]`） | [-1,1] | ✅ |
| 左/右轮刹（差动） | set_toe_brake | `sim/cockpit2/controls/{left,right}_brake_ratio` | [0,1] | ❌（仅 release_brakes） |

## B. 高升力 / 阻力 / 构型
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| 襟翼 | set_flaps | `sim/flightmodel/controls/flaprqst` | [0,1] | ✅ |
| 减速板 | set_speedbrake | `sim/flightmodel/controls/sbrkrqst` | [-0.5,1.5] | ✅ |
| 起落架 | set_gear | `sim/cockpit/switches/gear_handle_status` | 0/1 | ✅ |
| 停留刹 | parkbrake | `sim/flightmodel/controls/parkbrake` | 0/1 | ✅ |
| 地面扰流板预位 | arm_spoiler | ⚠️ 机型相关 | — | ❌ |

## C. 动力管理（活塞/涡桨关键）
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| 混合比 | set_mixture | `sim/cockpit2/engine/actuators/mixture_ratio[0]` | [0,1] | ❌ |
| 桨距/转速 | set_prop | `sim/cockpit2/engine/actuators/prop_ratio[0]` | [0,1] | ❌ |
| 反桨 | set_reverse | ⚠️ `sim/cockpit2/engine/actuators/reverse_ratio[0]` | [0,1] | ❌ |
| 磁电机/点火 | set_magnetos | ⚠️ `sim/cockpit2/engine/actuators/magnetos[0]` | 0..3 | ❌ |
| 启动/启动马达 | set_starter | ⚠️ `sim/cockpit2/engine/actuators/starter_started[0]` | 0/1 | ❌ |
| 燃油泵 | set_fuel_pump | ⚠️ 机型相关 | 0/1 | ❌ |
| 整流罩片 | set_cowl_flap | `sim/cockpit2/engine/actuators/cowl_flap_ratio[0]` | [0,1] | ❌ |
| 化油器加温 | set_carb_heat | `sim/cockpit2/engine/actuators/carb_heat_ratio[0]` | [0,1] | ❌ |
| 备用进气 | set_alternate_air | ⚠️ 机型相关 | 0/1 | ❌ |

## D. 配平
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| 俯仰配平 | set_pitch_trim | `sim/flightmodel2/controls/pitch_trim_ratio` | [-1,1] | ❌（只读） |
| 横滚配平 | set_roll_trim | `sim/flightmodel2/controls/roll_trim_ratio` | [-1,1] | ❌ |
| 偏航配平 | set_yaw_trim | `sim/flightmodel2/controls/yaw_trim_ratio` | [-1,1] | ❌ |

## E. 自动驾驶
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| AP 总开关 | engage_autopilot | `sim/cockpit2/autopilot/servos_on`（位掩码） | 0/1 | ❌ |
| 航向保持/目标 | ap_heading | `sim/cockpit2/autopilot/heading_mag` + 模式位 | deg | ❌ |
| 高度保持/目标 | ap_altitude | `sim/cockpit2/autopilot/altitude_reference` + 模式位 | ft | ❌ |
| 升降率/航迹 | ap_vertical_speed | `sim/cockpit2/autopilot/vertical_velocity_var` + 模式位 | fpm | ❌ |
| NAV/进近耦合 | ap_nav_approach | ⚠️ `sim/cockpit2/autopilot/...` 模式位 | 0/1 | ❌ |
| 飞行指引仪 | set_flight_director | `sim/cockpit2/autopilot/flight_director` | 0/1 | ❌ |
| 自动油门 | set_autothrottle | ⚠️ `sim/cockpit2/autopilot/autothrottle_enabled` | 0/1 | ❌ |
| 偏航阻尼器 | set_yaw_damper | ⚠️ 机型相关 | 0/1 | ❌ |

## F. 航电 / 导航
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| COM 频率 | set_com_freq | `sim/cockpit2/radios/frequencies/com1`（+com2） | MHz×100 | ❌（只读事件） |
| NAV 频率 | set_nav_freq | `sim/cockpit2/radios/frequencies/nav1`（+nav2） | MHz×100 | ❌ |
| 应答机码/识别 | set_transponder | `sim/cockpit2/radios/transponder_code` | int | ❌ |
| 气压拨码 | set_baro | `sim/cockpit2/gauges/actuators/barometer_setting_inHg_pilot` | inHg | ❌ |
| 航道/OBS | set_course | ⚠️ `sim/cockpit2/radios/...` | deg | ❌ |
| ADF | set_adf | ⚠️ | — | ❌ |
| FMS/GPS 航路 | load_waypoint | ⚠️ 复杂，多 dataref | — | ❌ |

## G. 燃油系统
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| 燃油选择阀 | set_fuel_selector | ⚠️ `sim/cockpit2/fuel/fuel_tank_selector[0]` | enum | ❌ |
| 交输阀 | set_crossfeed | ⚠️ 机型相关 | 0/1 | ❌ |

## H. 电气
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| 电瓶 | set_battery | `sim/cockpit2/electrical/battery_on[0]` | 0/1 | ❌（只读事件） |
| 发电机 | set_generator | `sim/cockpit2/electrical/generator_on[0]` | 0/1 | ❌ |
| 航电总电门 | set_avionics | `sim/cockpit2/switches/avionics_on` | 0/1 | ❌ |
| 外接电源 | set_external_power | ⚠️ | 0/1 | ❌ |

## I. 增压 / 环控 / 液压
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| 客舱增压率/卸压 | set_pressurization | ⚠️ `sim/cockpit2/pressurization/...` | — | ❌ |
| 空调/加温 | set_climate | ⚠️ | 0/1 | ❌ |
| 液压泵 | set_hydraulic | ⚠️ | 0/1 | ❌ |

## J. 防冰 / 除冰
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| 皮托管加温 | set_pitot_heat | `sim/cockpit2/ice/pitot_heat_on` | 0/1 | ❌ |
| 风挡加温 | set_window_heat | ⚠️ `sim/cockpit2/ice/...` | 0/1 | ❌ |
| 机翼/尾翼除冰 | set_wing_deice | ⚠️ `sim/cockpit2/ice/...` | 0/1 | ❌ |
| 发动机/桨叶防冰 | set_eng_anti_ice | ⚠️ `sim/cockpit2/ice/...` | 0/1 | ❌ |

## K. 灯光
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| 信标/频闪/着陆/滑行/航行/标志 | set_lights | `sim/cockpit2/switches/{beacon,strobe,landing,taxi,nav}_on` 等 | 0/1 | ❌（只读事件） |

## L. 应急 / 其他
| 动作 | 工具名 | dataref | 取值 | 现状 |
|---|---|---|---|---|
| 应急放起落架 | alt_gear_release | ⚠️ 机型相关 | — | ❌ |
| 灭火手柄/灭火瓶 | fire_handle | ⚠️ 机型相关 | — | ❌ |
| 应急增压/释压 | emergency_press | ⚠️ | — | ❌ |

> 另外 xpc 还能 `sendPOSI`（位置/姿态瞬移）、`pauseSim`（暂停）、`sendVIEW`/`sendWYPT`
> （视角/航路点）——这些**不适合**作为副驾动作，全集里不含。

## 现状小结
- **当前序列协议包含 ✅：8 个控制通道**（A 组杆舵油门 + B 组襟翼/减速板/起落架/停留刹）。
- **全集候选 ≈ 50+** 个飞行员可控功能，跨 A–L 共 12 类。
- 绝大多数（动力管理 / 配平 / 自动驾驶 / 航电 / 燃油 / 电气 / 增压 / 防冰 / 灯光 / 应急）当前**未暴露**，但 xpc `sendDREF` 都能写——瓶颈是"没加工具 + 没采到演示"。

## 收敛流程（Phase B）
1. 把全集里的候选 dataref 加入采集插件的事件扫描（`datarefs.txt` 标 `event`），跑真实学员会话。
2. 运行 `python data_collection/infer_used_controls.py`（扫所有会话的 `input_events.jsonl` +
   `controls.jsonl`），统计每个 dataref/通道**是否变化、变化次数、值域**。
3. **保留集 = 全集 ∩ 实际变化**；从不触发的（如大型机才有但训练机模用不到的反桨/增压）删掉。
4. 保留集再按机型/阶段核对 dataref 准确性，逐个扩展控制向量 schema + Guard 规则，并同步扩采集插件的
   `gControls`，保证"演示数据"与"动作空间"一致；协议升级必须增加 schema version，不能静默改变通道顺序。
