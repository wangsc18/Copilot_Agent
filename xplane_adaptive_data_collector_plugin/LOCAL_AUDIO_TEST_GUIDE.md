# 本机同步音频采集测试

## 当前范围

v0.5.0 完成单个 Windows 麦克风与控制、状态、教员标记的同步采集。学校发布管理器已经支持设备
枚举、选择和 5 秒试音；采集仍不包含语音识别或多人分轨，录音同意必须由研究流程在 Session
开始前完成。

音频格式固定为 16 kHz、单声道、PCM16 WAV。所有数据使用同一个 QPC 会话时钟：

- **controls.jsonl**、**states.jsonl**、**instructor_marks.jsonl** 使用 **elapsed_us**
- **audio_timing.jsonl** 用 **sample_index** 对应同一 **elapsed_us**
- **t_ms** 只用于与外部录像或日志做墙上时钟对齐

## 1. 枚举和试录麦克风

在项目根目录运行：

    .\xplane_adaptive_data_collector_plugin\build_output\AudioCaptureProbe\Release\AudioCaptureProbe.exe --list

不指定设备时会使用 Windows 的默认通信输入。该设备可能是 VR 或虚拟麦克风，
因此本机测试应优先使用列表序号明确选择设备：

    .\xplane_adaptive_data_collector_plugin\build_output\AudioCaptureProbe\Release\AudioCaptureProbe.exe --record-seconds 10 --endpoint-index 1 --output .\xplane_adaptive_data_collector_plugin\build\audio-probe-local

序号只对本次 **--list** 结果有效。探针会把选中设备的完整稳定 ID 写入输出目录的 **audio.json**。
兼容写法 **--endpoint-id 1** 和 **--endpoint-id [1]** 也会按序号解释，但推荐使用 **--endpoint-index**。
录音期间请对着目标麦克风清楚说话；探针使用峰值 0.001（约 -60 dBFS）排除数字静音和虚拟设备最低位底噪。
这个结果只是“存在信号活动”的技术证据，不是语音识别，也不能证明录音清晰可懂，必须人工播放 WAV。

通过标准：

- **Transport valid: yes**
- **Signal detected: yes**
- 最后显示 **Valid: yes**
- **frames** 接近录音秒数乘以 16000
- 说话时 **Peak level** 达到程序显示的 minimum
- 没有重连时，**discontinuities=0** 且 **timestamp_errors=0**
- **startup_ignored=1** 可以接受，它只表示首包启动标志，不代表会话中途丢帧

## 2. 运行中断开与时间连续性

当 WASAPI 明确报告所选设备已失效时，插件只会重连相同的完整 endpoint ID，不会改用默认设备或其他麦克风。
重连间隔依次为 0.5、1、2、4、8 秒。面板会区分 **RECONNECTING** 和 **FAILED**，便于现场判断。

断开期间不会压缩音频时间轴。插件根据 QPC 经过时间写入等长静音，使 WAV 的样本时间仍能与
`controls.jsonl`、`states.jsonl` 和标记对齐。即使所有重连尝试失败，插件也会封好 WAV 头，
保留已录内容和断档信息；遥测、事件和视频继续采集。

## 3. 配置 X-Plane 插件

关闭 X-Plane，将以下文件复制到目标位置：

    xplane_adaptive_data_collector_plugin\build_output\CoPilotAdaptiveDataCollector\64\Release\win.xpl
      -> <X-Plane>\Resources\plugins\CoPilotAdaptiveDataCollector\64\win.xpl

    xplane_adaptive_data_collector_plugin\config\audio.example.json
      -> <X-Plane>\CoPilotAdaptiveDataCollector\audio.json

完成成功试录后，建议直接复制探针输出目录中的 audio.json。插件配置中的 **endpoint_id**
必须是完整 Windows endpoint ID，不能填写 **1** 或 **[1]**。其格式类似：

    {
      "schema_version": 1,
      "enabled": true,
      "required_in_formal": true,
      "endpoint_id": "{0.0.1.00000000}.{device-guid}",
      "sample_rate_hz": 16000,
      "channels": 1
    }

**endpoint_id** 为空仍可使用默认通信麦克风，但它可能指向无声的虚拟设备，不建议用于正式采集。
如果 **Transport valid** 为 yes 而 **Signal detected** 为 no，应检查设备选择、静音状态、
Windows 麦克风权限和输入音量。
修改后在插件面板点击 **Reload Config**，或重启 X-Plane。

## 4. 在 X-Plane 中测试

1. 先使用 **survey** 模式，确认面板显示 **Audio: armed**。
2. 点击 **Start Session**，确认显示 **Audio: RECORDING**，并观察帧数增长。
3. 连续运行 2 分钟，在开始、中间和结尾分别说几句容易辨认的话，同时操作飞机。
4. 可选地在测试设备上短暂断开再接回麦克风，确认面板显示 **RECONNECTING** 后恢复 **RECORDING**；
   正式训练过程中不要故意拔插设备。
5. 点击 **Stop Session**。
6. 打开最新 Session，确认存在以下文件：

    audio_config_snapshot.json
    audio.wav
    audio_timing.jsonl
    audio_manifest.json

7. 双击当前开发构建的 **CoPilotCollectorManager.exe**，在“验证数据”页选择该 Session。

验证结果应显示音频为 **usable**，采样率为 **16000 Hz/1 ch**，并给出帧数、时长、实际输入设备、
重连次数、错误和音频覆盖率。随后必须人工播放整个 2 分钟 WAV，确认语音清楚且时间范围正确。

2 分钟测试通过后，在正式采集所用设备和环境下完成连续 10 分钟验收，在开头、中间和结尾人工试听。
程序检测到 activity 不等于语音可懂，不能替代试听。**survey** 中音频失败只产生媒体警告；
**formal** Session 要求音频可用，否则不能作为正式多模态训练候选数据，但遥测仍可单独使用。

`audio_manifest.json` schema v2 记录封装、时长、覆盖率、重连和错误状态；`session_summary.json` schema v2
把 `telemetry_usable`、`audio_usable`、`video_usable` 和 `multimodal_usable` 分开报告。

## 数据与隐私

- 开始采集前必须获得在场人员明确同意，并说明用途、保存期限和访问范围。
- 音频可能包含姓名、呼号和背景谈话，应与飞行数据采用相同或更严格的访问控制。
- 本实现不上传音频，也不执行 ASR。后续转写必须保留 Session ID 和时间区间，不能仅按文件名推测对齐。
- 测试后若无需保留录音，应按项目数据治理要求删除整个测试 Session，而不是只删除 WAV。

## 回滚

1. 将 audio.json 的 **enabled** 改为 **false**，即可让 **survey** 停止录音。
2. 如需回退插件，关闭 X-Plane 后恢复此前备份的 win.xpl。
3. 已完成的旧 Session 没有 audio manifest 字段，验证器仍按旧格式接受，不需要迁移。

学校正式采集前必须完成 2 分钟安装初测和 10 分钟验收，并记录录音同意。设备、驱动、Windows
音频设置或插件版本变化后，应重新执行这两级测试。
