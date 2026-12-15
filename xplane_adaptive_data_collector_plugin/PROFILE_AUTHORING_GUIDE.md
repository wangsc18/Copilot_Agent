# Aircraft Control Profile 编写指南

## 1. Profile 边界

一个 approved Profile 对应确定的：

```text
X-Plane major version + aircraft package/variant + avionics configuration + ordered control schema
```

不同硬件可以复用同一控制语义 Profile，但每台训练电脑必须配置独立的 `station_id` 和
`hardware_profile_id`，并完成校准。改变通道顺序、语义、source、范围或归一化规则时，必须创建
新的 `profile_id`，不能静默覆盖旧 Schema。

`xp11-generic-survey-v1` 是固定的广覆盖诊断契约：`status=draft`、20 个 controls、93 个 states，
controls 以 20 Hz、states 以 10 Hz 采样。它只用于发现学校设备、机型和航电实际更新了哪些通道，
不得直接改为 `approved`，也不得将 93 维原始状态向量直接作为 Summarizer 或模型输入。正式采集前
必须从 survey 证据派生一个新的、紧凑且带版本号的机型 Profile。

Survey 中的 state 始终保持 Profile 的完整顺序与长度；无法解析或临时读取失败的通道写入 `0`，并在
同一帧的 `valid` 掩码中标记为 `false`。control 仍按 manifest 中记录的已解析有序子集写入，因此任何
下游分析都必须按 manifest 映射名称，不能假定自定义机型的 survey 一定包含全部 20 个 controls。

## 2. 文件结构

Profile 是严格 JSON。未知字段、重复名称、非法范围或不支持的采样率会导致整个文件拒绝加载。

```json
{
  "profile_schema_version": 1,
  "profile_id": "aircraft-variant-v1",
  "display_name": "Aircraft Variant",
  "status": "draft",
  "aircraft_match": {
    "xplane_major": 11,
    "acf_filenames": ["Aircraft.acf"],
    "acf_path_suffixes": ["Aircraft/Vendor/Aircraft/Aircraft.acf"],
    "icao": ["TYPE"]
  },
  "sampling": {"control_hz": 20, "state_hz": 20, "max_gap_periods": 3},
  "controls": [],
  "states": []
}
```

`controls` 数组顺序就是 `controls.jsonl` 中 `u` 的顺序。不要添加显式 vector index。

## 3. 控制通道

连续或保持型 dataref：

```json
{
  "name": "left_toe_brake",
  "label": "Left toe brake",
  "kind": "continuous",
  "sources": [{"path": "sim/cockpit2/controls/left_brake_ratio"}],
  "raw": {"min": 0, "max": 1, "neutral": 0, "deadband": 0.02},
  "normalization": {"output_min": 0, "output_max": 1, "invert": false},
  "calibration": {
    "min_span": 0.7,
    "direction": "increasing",
    "crosstalk_tolerance": 0.2,
    "enforce_crosstalk": false
  }
}
```

数组 dataref 必须显式给出元素索引：

```json
{"path": "sim/cockpit2/engine/actuators/throttle_ratio", "array_index": 1}
```

瞬时/保持 command：

```json
{
  "name": "ap_disconnect_cmd",
  "label": "Autopilot disconnect",
  "kind": "command_phase",
  "sources": [{"path": "sim/autopilot/servos_off_any"}],
  "calibration": {"require_short_press": true, "require_hold": false}
}
```

候选 source 按顺序解析，第一个类型兼容且存在的 source 会被选中，并写入 session manifest。
Profile schema 目前不支持 scale 或 offset；同一通道的所有候选 source 必须已经使用相同单位。
XP11 的 `sim/cockpit/radios/nav1_dme_dist_m`、`nav2_dme_dist_m` 和 `gps_dme_dist_m`
是命名特例：尽管名称以 `_m` 结尾，XP11 自带 `DataRefs.txt` 将它们的单位定义为
`nautical_miles`，所以它们可以分别作为 cockpit2 `*_dme_distance_nm` 的兼容回退。
不要根据 DataRef 名称猜测单位；其他候选源仍必须在 X-Plane 文档中确认单位一致。

同理，XP11 标准机体地速 `sim/flightmodel2/position/groundspeed` 的单位是 `meters/sec`。
内置 Profile 因此将该字段命名为 `ground_speed_mps`；在 schema 支持显式换算前，不得将其
标记为 `ground_speed_kts`。需要节制地速的下游程序应显式乘以 `1.943844`。
方向量也必须在字段名中区分 reference frame；例如内置 C172 Profile 使用
`wind_direction_deg_mag` 对应 `wind_heading_deg_mag`，不能将其误标为真北风向。

## 4. 状态通道

状态不属于模型动作标签，进入独立状态向量供后续 Summarizer 使用：

```json
{
  "name": "airspeed_kts",
  "label": "Indicated airspeed",
  "required": true,
  "sources": [{"path": "sim/cockpit2/gauges/indicators/airspeed_kts_pilot"}]
}
```

required 状态解析失败会阻止正式采集；未解析的 optional 状态会记录在 manifest，并从本次已解析
状态 schema 中省略。对启动时已解析的 optional 状态，`states.jsonl` 保持固定长度的 `x`，并用同长
`valid` 掩码标识每个采样值是否有效；无效占位值不能被 Summarizer 或训练程序当成真实的零值。

闭环控制训练使用的机体角速度、迎角、侧滑和舵面响应通常应与 controls 使用同一采样网格。随包
C172SP Profile 的状态使用 20 Hz；广覆盖 survey 为减小诊断负担使用 10 Hz 状态采样。Profile 支持
2-50 Hz 的状态采样，但 state_hz 不能超过 control_hz。

### 导航仪表

随包 Profile 提供 NAV1/NAV2、ADF/NDB、ILS 和 GPS/FMS 的标准 X-Plane 11 数值 DataRef。
这些字段统一设为 optional，因为机型可能没有安装对应接收机，第三方航电也可能只更新私有
DataRef。新机型预采集时必须实际调谐频率、改变 OBS/导航源，并飞过 CDI、下滑道和 marker，
检查记录值是否与仪表一致。若机型使用私有 DataRef，应将验证过的私有 source 放在标准
fallback 之前。

频率显示必须按接收机类型解释，不能仅凭 DataRef 的 `_hz` 后缀套用同一换算。当前 canonical
ADF 字段为 `adf1_active_frequency_khz` 和 `adf1_standby_frequency_khz`，数值 `210` 表示
`210 kHz`；NAV 字段仍使用原始编码，例如 `11170` 显示为 `111.70 MHz`。旧 Session 中的
`adf1_*_frequency_10hz` 是 legacy 名称，其实际数值也必须按 kHz 解释，不能沿用 NAV 的 `/100`
显示规则。每个新机型都应把记录值与驾驶舱频率窗口进行一次人工对照。

states.jsonl.x 目前是纯数值向量。nav1_nav_id、adf1_nav_id、gps_nav_id 和 FMS CDU
页面属于 byte-array 文本 DataRef，不能放入现有向量。后续应使用独立的低频或值变化触发
文本流保存站台、航路点和页面文本，不能把字符串临时编码成没有稳定语义的数值。

在装有 X-Plane 11 的开发机上，可用官方随安装提供的 DataRefs.txt 核对随包 Profile：

```powershell
node .\xplane_adaptive_data_collector_plugin\tests\validate_profile_datarefs.cjs `
  "E:\path\to\X-Plane 11\Resources\plugins\DataRefs.txt"
```

校验器会检查所有状态以及非 command 控制通道的每一个候选 DataRef；command 应用
Commands.txt 验证，因此不会与 DataRef 混查。

## 5. 新机型工作流

1. 收集 `.acf` 文件名/路径、ICAO、机模版本、航电配置和 X-Plane 控制绑定截图。
2. 复制 `xp11-generic-survey-v1.json`，保持 `status=draft`，补充候选 dataref/command。
3. 使用 Survey 模式逐项操作所有学员输入。
4. 候选库外的第三方机模私有映射，使用厂商文档或 DataRefTool 在诊断阶段识别。
5. 用 `tools/inspect_session.py` 检查 survey session 的通道解析、有效率、范围、变化次数和 command activity：

```powershell
python .\xplane_adaptive_data_collector_plugin\tools\inspect_session.py `
  "E:\path\to\CoPilotAdaptiveDataCollector\sessions\SESSION_ID"
```

6. 删除非学员输入，固定名称、顺序、范围和归一化规则。
7. 将具体机型匹配条件补齐，完成逐通道校准和人工复核。
8. 创建新版本 `profile_id`，把 `status` 改为 `approved` 后再交付学校。

Profile 的正确性不能通过“dataref 存在”证明，必须验证物理输入、驾驶舱动作和记录字段之间的对应关系。
正式数据处理还必须依据 manifest 映射字段名，并应用 `valid` 掩码；不能假定不同 Profile 的向量位置相同，
也不能把 survey 中“能读取”误认为该通道对训练任务“有用”。
