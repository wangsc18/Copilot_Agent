# Co-Pilot Data Collector（X-Plane 插件）

独立 C++ X-Plane 插件，用于在飞行学校现场采集**真人双人机组训练数据**：飞行状态 + 机组操作 + 教官事件标注，全部带毫秒时间戳，便于和现场录像的音视频对齐。

**与 Co-Pilot AI 项目完全无关**：不依赖 Python、不需要网络/UDP、不开对话 AI。飞行学校只需把一个 `.xpl` 文件放进 X-Plane 的 `Resources/plugins/` 即可运行。

## 采集内容

每个会话写到 `<X-Plane>/CoPilotDataCollector/sessions/<session_id>/`：

| 文件 | 频率 | 内容 |
|---|---|---|
| `controls.jsonl` | 10 Hz | **真人全部操纵输入**（xpc 可控 8 通道，键用工具名）：`{"t_ms":...,"controls":{"set_pitch_cmd":..,"set_roll_cmd":..,"set_rudder_cmd":..,"set_throttle":..,"set_speedbrake":..,"set_flaps":..,"set_gear":0\|1,"parkbrake":0\|1}}` |
| `states.jsonl` | 2 Hz | 飞行状态快照（姿态/速度/发动机/环境等 dataref）：`{"t_ms":...,"datarefs":{...}}` |
| `input_events.jsonl` | 事件驱动 | 动作变化事件，**工具词汇**：控制通道变化 `{"t_ms":...,"tool":"set_throttle","value":..}` + 离散系统事件（自动驾驶/无线电/灯光） |
| `instructor_marks.jsonl` | 教官操作 | 事件开始/结束 + 可选打分：`{"t_ms":...,"kind":"event_start\|event_end","event_name":...,"score":...}` |
| `manifest.json` | 会话开始 | session_id、起始时间戳、协议版本、10 Hz 采样率，以及每个控制通道实际解析到的 dataref |

`controls.jsonl` 的 8 个通道 = xpc `sendCTRL` 能写的全部操作（摇杆 pitch/roll/yaw、油门、减速板、襟翼、起落架手柄）+ 停留刹，直接对应 `ControlSequencePlan` 的固定向量顺序。油门记录驾驶舱 actuator/command，而不是受发动机状态影响的 `throttle_used_ratio`。`manifest.json` 中 `control_schema_version:2` 和 `control_semantics:"commanded_controls"` 是训练管线接受数据的必要依据；旧插件数据默认进入人工复核，不能直接作为 SFT 正样本。`t_ms` 为 epoch 毫秒，用于与录像对齐。

任务信息可在回传数据后写入同一会话目录的 `session_context.json`：

```json
{
  "task_text": "Maintain heading 270 and recover from the injected failure",
  "mission_brief": "C172 recurrent training",
  "training_subject": "engine failure",
  "event_type_observable": true
}
```

`event_type_observable` 只能在部署时确实能获得特情类型时设为 `true`；否则离线事件名仅用于评分和分桶，不进入训练输入。

## 教官使用流程（独立弹出窗口，纯点击操作）

插件加载后，标注窗口会**自动弹出为一个独立 OS 窗口**——不在学生眼前的 X-Plane 主视图里。教官把它拖到自己的显示器即可，学生那边看不到。（需要 X-Plane 11.20+，11.50+/12 的 Vulkan/Metal 多显示器下最稳。）

> 全程**只用鼠标点击**，不碰 X-Plane 键盘，因此不会干扰模拟器的键盘输入。

1. 若窗口被关掉，用菜单 `Plugins → Co-Pilot Data Collector → Show/Hide Window` 唤出；若它又回到了 X-Plane 里，点窗口标题栏的"弹出"箭头按钮重新拉成独立窗口。
2. **同步录像**：按下摄像机录像的同时点 `Start Session`（状态栏带 epoch 毫秒时间戳，便于和录像对齐；也可在录像开始时拍一次手作同步点）。
3. **选事件类型**：点顶部下拉栏（显示当前类型 / "— 选择 —"）→ 弹出列表 → 点一个类型（如 `发动机故障`）。
4. **标注事件**：教官在后台注入特情时 → 点 `▶ Event Start` → 学员处置 → （可选）点 `1-5` 打分 → 点 `■ Event End`。状态栏实时显示当前事件与待定分数。
5. 训练结束点 `Stop Session`。

打分留空则该事件 `score:null`，支持事后用 `python data_collection/score_ui.py`（可视化）补打分。

## 事件类型清单（可编辑）

下拉列表来自 `<X-Plane>/CoPilotDataCollector/event_types.txt`（不存在则用内置默认）。每行一个事件，格式 `键|显示名`——键记入数据（建议英文 snake_case），显示名在界面上给人看；只有键也行。`#` 注释，空行忽略。模板见插件目录 `event_types.txt`，改完重启 X-Plane 生效。

## ⚠️ 如果之前装过会"卡键盘"的旧版

早期版本用按键嗅探器做文本输入，会破坏 X-Plane 的键盘状态（连 ESC 都失效）。**恢复方法：完全退出并重启 X-Plane**。当前版本已改为纯点击操作，不再触碰键盘，装上新 `win.xpl` 后不会再出现此问题。

## 安装（飞行学校侧）

1. 拿到构建好的 `win.xpl`（见下方"构建"）。
2. 复制到 X-Plane 安装目录的 `Resources/plugins/CoPilotDataCollector/64/win.xpl`（即新建 `CoPilotDataCollector/64/` 文件夹放入 `win.xpl`）。
3. 启动 X-Plane，菜单出现 `Co-Pilot Data Collector` 即成功。
4. 数据采集到 `<X-Plane 安装目录>/CoPilotDataCollector/sessions/`，训练后把该文件夹整体回传。

## 自定义 dataref 列表（可选）

插件开箱即用一份覆盖通用机型的默认 dataref 表（见 `datarefs.txt`）。要针对特定机模增删：

1. 把本目录的 `datarefs.txt` 复制到 `<X-Plane>/CoPilotDataCollector/datarefs.txt`。
2. 编辑：一行一个 dataref；在行尾加 ` event` 表示同时按变化记到 `input_events.jsonl`（离散动作）。`#` 开头为注释。
3. 重启 X-Plane（或重载插件）。

当前机模上不存在的 dataref 会被静默跳过（窗口状态栏显示 `skipped N`）。

## 构建（开发者侧）

依赖：**X-Plane SDK 3.0+（XPLM300，提供现代窗口/弹出）** + CMake + Visual Studio（带 C++）。

SDK 需放在本插件目录的 `SDK/` 下（`SDK/CHeaders` + `SDK/Libraries`，已 gitignore）。获取：
- 官方下载（zip）：https://developer.x-plane.com/sdk/plugin-sdk-downloads/ —— 解压后把 `CHeaders` 和 `Libraries` 拷到 `xplane_data_collector_plugin/SDK/`。

```bash
cd xplane_data_collector_plugin
cmake -B build -G "Visual Studio 15 2017 Win64"      # Win64 必须；或你机器上的 VS 版本（Win64 / -A x64）
cmake --build build --config Release
```

> CMake 已设 `-DXPLM200=1 -DXPLM210=1 -DXPLM300=1`（X-Plane SDK 约定：定义到目标版本的所有层级，否则基础 API 被宏屏蔽）。弹出靠 `XPLMCreateWindowEx` + `XPLMSetWindowPositioningMode(xplm_WindowPopOut)`。

产物：`xplane_data_collector_plugin/build_output/CoPilotDataCollector/64/Release/win.xpl`。

> 仅链接 `XPLM_64` + `XPWidgets_64`，无网络、无 OpenGL 依赖。Mac/Linux 改对应生成器即可（SDK 含 Mac 库）。

## 数据如何接入训练

回传的 `sessions/<id>/` 文件夹与本仓库 `data_collection/` 的处理脚本对齐：

- `segment_events.py` —— 读 `states.jsonl` + `instructor_marks.jsonl`，按教官标注切段生成 `events/<event_id>.json`（教官标注为主事件源；代码规则风险检测降级为可选辅助）。
- `instructor_score_cli.py` —— 对未在插件内打分的事件补打分。
- 机组对话 —— 由现场录像的音轨按 `t_ms` 对齐后做 ASR，注入事件记录。
- `distill_sft_data.py` —— 用强模型在事件 (state, query) 上蒸馏理想动作+回复，过 Guard/SOP 过滤，产出 SFT 集。
