# 自适应数据采集插件安装与验收指南

## 1. 图形化安装

v0.5.0 支持 64 位 Windows 和 X-Plane 11。

1. 完全关闭 X-Plane。
2. 完整解压发布 ZIP，不要只把 EXE 单独拖出压缩包。
3. 双击 `CoPilotCollectorManager.exe`。
4. 在“安装 / 更新”页选择包含 `X-Plane.exe` 的目录。
5. 填写 `site_id`、`station_id` 和 `hardware_profile_id`。
6. 保持“同步录制麦克风音频”启用，从下拉框选择教官和学员实际使用的麦克风。首次安装会默认选择
   Windows 通信设备；更新时会优先保留仍在线的原设备。
7. 点击“试录 5 秒”，对着麦克风清晰说话，必须看到“试录通过”。如果没有声音，改选其他设备后重试。
8. 点击“安装 / 更新插件”，等待界面显示成功。

三个 ID 使用稳定的英文/数字标识，必须以英文字母或下划线开头，只能包含英文、数字、
`_`、`-`、`.`，不能包含 `unconfigured`。例如：

```text
site_id: school-a
station_id: trainer-01
hardware_profile_id: yoke-pedals-quadrant-v1
```

管理器会校验发布包完整性，自动写入工作站配置，并把新插件安装到：

```text
<X-Plane>\Resources\plugins\CoPilotAdaptiveDataCollector\64\win.xpl
```

同时会安装本地 FFmpeg 转码器、生成麦克风配置，并部署默认 `xplane_avi` 视频配置。整个过程不联网，
也不要求学校安装 Python、FFmpeg 或其他运行环境。仅当最终安装配置使用 `backend=xplane_avi` 时，
管理器才会备份 `X-Plane.prf` 并设置 `_movie_dx=960`、`_movie_framerate=10`、
`_time_compression=1`。关闭 X-Plane 后可在管理器中一键还原安装前的录像参数。

原有 `CoPilotDataCollector` 不会被修改或删除。更新时，管理器会备份被替换的插件和
工作站配置；现场已修改且不再等于上次发布版本的 Profile 不会被覆盖。

## 2. 工作站配置

管理器自动生成：

```text
<X-Plane>\CoPilotAdaptiveDataCollector\site.json
<X-Plane>\CoPilotAdaptiveDataCollector\audio.json
<X-Plane>\CoPilotAdaptiveDataCollector\video.json
```

后续在同一电脑更新时会自动读取已保存的 X-Plane 路径和工作站 ID。只有工作站、硬件或
采集编号发生变化时才需要修改。

训练任务通过插件窗口中的 Training Subject 选择。需要自由任务文本时，在启动 X-Plane
前由技术人员填写 `session_setup.json` 的 `task_text_override`。

默认视频先使用 X-Plane 原生录像，再在后台转为 H.264/MP4：最大宽度 960、10 FPS、800 kbps、
`yuv420p`，最终视频标称约 `360 MB/小时`（实际文件会因封装和画面变化）。原生 AVI 是临时源文件，
转码完成前仍可能占用较多空间。音频独立写入 16 kHz 单声道 WAV，并与遥测共用 Session 时钟。

停止 Session 不会等待后台转码，因此遥测可以已经完成而视频仍显示 `processing`。系统会完整解码源 AVI
和输出 MP4、检查非黑帧，并要求两者时长误差不超过 `max(2 秒, 1%)`。只有全部验证通过后才删除源 AVI；
失败时保留源文件。处理状态持久化到 `video_processing.json`，锁文件防止重复处理；如果 X-Plane 提前
关闭，管理器验证 Session 时会恢复可继续的任务。转码完成或失败都不会改动遥测。

`video.json` 缺失或内容无效时采用 fail-closed：插件禁用视频并显示配置错误，但仍可保留遥测、事件和音频。

## 3. 加载和 Profile 检查

1. 启动 X-Plane 并加载实际训练机型。
2. 在 `Plugins > Plugin Admin` 确认 `Co-Pilot Adaptive Data Collector` 已启用。
3. 确认窗口显示正确的 `.acf`、ICAO 和唯一 approved Profile。
4. 点击 `Confirm Profile`。
5. `Bindings` 中 control 和 required state 不得缺失。

没有唯一 approved Profile 时只能使用 Survey 模式，不能开始正式采集。

## 4. 引导校准

1. 在安全的模拟场景中点击 `Start Calibration`。
2. 连续/保持通道先保持静止 2 秒，再按提示设置 LOW 和 HIGH，每一步点击 `Capture / Next`。
3. command 通道按提示完成短按，以及 Profile 要求时的长按/释放。
4. 完成全部通道后必须显示 `Calibration PASSED`。
5. Profile、机型指纹、station 或 hardware ID 变化后，原校准报告自动失效。

## 5. Survey 验收

`xp11-generic-survey-v1` 固定为广覆盖诊断 Profile：20 个 controls 以 20 Hz 采样，100 个 states
以 10 Hz 采样，且保持 `status=draft`。它用于识别通道，不是正式训练 Profile 或模型输入。
states 在所有机型上保持固定的 100 槽顺序，缺失值由同帧 `valid=false` 标识；controls 以 manifest
记录的已解析有序子集为准。不要把 survey 的数组位置脱离 manifest 单独解释。

先进行一次 2 分钟安装初测：

1. 选择 `xp11-generic-survey-v1`，模式保持 `survey`，并勾选下一 Session 录像。
2. 点击 `Start Session`，逐项操作学校日常训练使用的输入，并同时操作两到三个连续通道。
3. 选择事件类型，执行 `Event Start`、评分和 `Event End`；改变视角和仪表。
4. 在测试开始、中间和结束附近分别对着麦克风说容易辨认的话。
5. 2 分钟后点击 `Stop Session`。视频仍可处于处理中；等待完成，或关闭 X-Plane 后由管理器恢复。
6. 用管理器验证 Session；打开 MP4 人工确认是真实、运动且非黑屏的座舱画面，并试听完整 WAV。

初测通过后，在正式采集使用的真实机型、显示模式、其他插件和麦克风下，完成一次连续 10 分钟验收。
测试中持续穿插操纵、仪表变化、事件标注和语音，并人工抽查 MP4 与 WAV 的开头、中间和结尾。
只有自动验证、人工观看和人工试听全部通过，才批准该电脑用于正式多模态采集。

将完整 Session 发回技术人员，并按 manifest 运行通道检视工具：

```powershell
python .\xplane_adaptive_data_collector_plugin\tools\inspect_session.py `
  "E:\path\to\CoPilotAdaptiveDataCollector\sessions\SESSION_ID"
```

录像是可选辅助模态。捕获、转码或校验失败不会停止 controls、states、事件和音频采集；应根据
`video_manifest.json`、`video_processing.json` 和处理日志单独判断视频。音频活动检测只证明存在
非静音信号，不证明语音清晰，必须人工试听。

`audio_manifest.json` schema v2 记录 WAV 封装、覆盖率、重连和错误；`video_manifest.json`
schema v3 区分源捕获与最终内容有效性。`session_summary.json` schema v2 分别报告
`telemetry_usable`、`audio_usable`、`video_usable` 和
`multimodal_usable`。单一媒体模态失败时，可以保留有效遥测，但不得把该 Session 当作可用的多模态样本。

对于默认 C172SP，预采集至少应逐项确认俯仰、横滚、方向、左右刹车、油门、混合比、配平和襟翼，
并在仪表可用时调谐 NAV/ADF/GPS、改变 OBS/导航源，核对工具报告的有效率、变化和范围是否与操作一致。
某 DataRef 能解析只说明它可读，不能证明语义正确或值得进入正式数据集。

## 6. Formal 验收

根据 survey 结果创建新的紧凑机型 Profile，删除未使用或未验证的通道，固定通道顺序、来源、单位和
采样率，经人工审核后才可设为 `approved`。不得直接批准广覆盖 survey Profile。

使用已经审核的机型 Profile，完成确认和校准，切换到 `formal` 后重复测试。管理器会自动
检查 `formal_training_candidate`，结果必须显示“验证通过”。

运行中若 Windows 使音频 endpoint 失效，插件只重连原选择设备，退避为 0.5、1、2、4、8 秒；
断开对应的 QPC 时间段写入静音以保持对齐。即使重连失败，WAV 也会正确封尾，遥测继续采集。

还需人工抽查 `controls.jsonl`，依据 manifest 的通道顺序确认每个物理输入、方向、范围和
command phase 与实际操作一致。
处理 `states.jsonl` 时同样必须依据 manifest 映射，并应用逐通道 `valid` 掩码；无效占位值不得
作为真实零值进入 Summarizer 或训练样本。

验证器可能同时显示 `isolated_sampling_gap` 警告。这表示 X-Plane 曾有一次短暂帧停顿，
对应时刻会写入 `instructor_marks.jsonl`，但整段数据不会因此直接判废。单次超过 1 秒或
反复出现的采样间隔异常仍会产生 `excessive_sampling_gaps` 并使会话无效。

## 7. 故障回传与回滚

加载失败时回传 `<X-Plane>/Log.txt`、Plugin Admin 截图和机模版本。视频问题还应保留
`video_manifest.json`、`video_processing.json`、处理日志、MP4 和未删除的源 AVI。数据问题应回传完整
Session 目录以及管理器验证结果，不要只发送单个 JSONL。`.partial` 目录代表未正常结束，
不能进入正式数据集。

回滚时关闭 X-Plane，只移除：

```text
<X-Plane>\Resources\plugins\CoPilotAdaptiveDataCollector
```

已采集会话、配置目录和旧插件不会被删除。Session 包含位置和学员操纵行为，应按学校的
数据授权、脱敏、传输和留存规则处理。
