# 独立视频胜任力标注台

这是从原数据采集平台中解耦出的独立标注工具。它不依赖实验管理系统或数据采集会话：上传一个本地视频后，即可按视频自身时间轴选取片段，登记匿名被试与训练信息，并进行与原平台一致的四维胜任力标注和总体评分。

## Windows 免安装便携版（航校交付）

航校电脑使用发布目录中的
`CoPilotVideoAnnotator-Windows-x64-v<version>.zip`。完整解压后直接双击
`CoPilotVideoAnnotator.exe`，不需要安装 Python、Node.js、FFmpeg，不需要配置环境变量，
也不需要打开命令行。EXE 启动本机 `127.0.0.1` 服务，并用 Edge 应用窗口显示与源码版
完全相同的网页；系统没有 Edge 时回退到默认浏览器。

请把整个目录解压到当前用户可写的位置，不要在 ZIP 预览窗口中直接运行，也不要以管理员
身份运行。普通上传项目保存在 EXE 同级 `data/`；原地关联 Session 的媒体仍不复制，
标注继续写入原 Session 的 `.copilot-annotations/`。关闭 Edge 应用窗口即可停止服务；
默认浏览器回退模式下，完成标注后点击启动时保留的提示框停止服务。

便携版当前未进行 Authenticode 代码签名，因此 Windows SmartScreen 可能在首次运行时显示
“未知发布者”。这不影响离线功能，但正式大规模部署前应使用项目方证书签名。

开发电脑构建发布包时双击：

```text
build_portable.bat
```

该脚本只在开发电脑安装固定版本的 PyInstaller，随后自动校验网页资源哈希、x64 GUI
启动器、Tk 文件夹选择能力、随包 FFmpeg/FFprobe 和真实 H.264 转码。目标航校电脑不运行
此脚本，只接收已生成并验收的 ZIP。

## 已实现功能

- 上传并管理多个独立视频项目。
- 浏览器内播放、暂停、倍速、前后跳转和精确定位。
- 在自定义时间轴上拖动选择片段，或用当前播放位置设置起点/终点。
- 标注四项胜任力：沟通、团队协作、情景意识、决策。
- 每项使用三态证据：`1` 体现、`0` 未体现、`null` 不相关。
- 记录当前视频事件、客观行为证据、推理逻辑和理想表现。
- 保存学员匿名编号、训练阶段、经验水平、教员匿名编号和机组角色。
- 新增、编辑、删除片段标注；已有标注显示在时间轴上。
- 保存标注员、四维 1–5 分总体评分和总评。
- 导出兼容原平台结构的 JSON，以及便于 Excel/统计软件读取的 CSV。
- 普通视频上传仍保存在本目录的 `data/` 中，复制整个目录即可迁移。
- Adaptive Session 可使用“原地打开 Session”，不复制录像、WAV 或采集数据。
- 可导入 Adaptive Data Collector 的 Session 元数据，在视频时间轴上显示教员事件并跳转。
- 自动使用录像启停 `elapsed_us` 与媒体时长建立端点映射，不再要求教官手工选择对齐锚点。
- Session 的独立 WAV 默认随视频播放，并按同一 `elapsed_us` 时钟同步暂停、跳转与倍速。
- X-Plane AVI 可通过可选 FFmpeg 工具进入单 worker 异步转码队列；任务状态、取消和来源信息均持久化。

```mermaid
flowchart LR
    Upload["Video Upload"] --> Store["Portable Project Folder"]
    Store --> Player["Browser Player"]
    Player --> Timeline["Media Timeline"]
    Timeline --> Segment["Selected Segment"]
    Segment --> Evidence["Competency Evidence"]
    Evidence --> JSON["Atomic JSON Record"]
    JSON --> Export["JSON / CSV Export"]
```

## 快速启动

要求：目标机器已安装 Python 3.11 或更高版本，并带有标准库 `venv` 模块。应用本身没有任何第三方 Python 或 JavaScript 依赖，所以在满足该前提后，创建环境和运行不需要联网；压缩包本身不包含跨平台 Python 解释器。

### macOS / Linux

```bash
cd standalone-video-annotator
./setup.sh
./start.sh --open
```

如不希望自动打开浏览器：

```bash
./start.sh
```

然后访问 `http://127.0.0.1:8765`。按 `Ctrl+C` 停止。

### Windows 源码开发方式

双击或在命令提示符中运行：

```bat
setup.bat
start.bat
```

不带参数双击 `start.bat` 会启动本地服务并自动打开正确的 HTTP 页面。不要直接双击
`app/static/index.html`，该页面需要本地 API 才能上传和保存视频；也不要“以管理员身份运行”
启动脚本或浏览器，否则 Windows 会阻止普通权限的文件资源管理器向高权限浏览器拖放文件。
若点击选择文件有效、但拖放完全没有高亮，请先关闭高权限浏览器，再以普通权限重新启动。
压缩包、邮件客户端或尚未下载的云盘占位文件可能不提供浏览器可读取的本地文件，此时请先将
视频保存到本地目录后再拖入。

`setup` 创建的 `.venv` 只属于当前机器，不应复制到其他操作系统。目标机器解压后重新运行一次 `setup`；脚本发现不可用的旧 `.venv` 时会仅重建这个生成目录。若图形化解压工具丢失了执行权限，可使用 `sh setup.sh` 和 `sh start.sh --open`。

### Docker（可选）

```bash
docker compose up --build
```

页面地址同样是 `http://127.0.0.1:8765`，数据通过目录挂载保存在宿主机的 `data/`。

Docker 首次构建需要取得 `python:3.12-slim` 基础镜像，因此不属于“目标机完全离线”的启动方式；若要离线使用 Docker，应提前在同架构机器上保存并携带镜像。

## 使用方式

1. 在左侧输入可选项目名，选择或拖入视频，点击“创建标注项目”。
2. 在工作区填写匿名被试与训练信息；不要录入姓名、学号等直接身份信息。
3. 视频读取完成后，可以直接播放或在时间轴单击跳转。
4. 在时间轴按住并拖动即可选区；也可播放到目标位置后分别点击“设为起点”“设为终点”。
5. 对四项胜任力选择“体现”“未体现”或“不相关”，填写可复核的证据后保存。
6. 点击标注时间可回到片段起点，点击“编辑”可修改，点击“删除”会二次确认。
7. 需要时填写右侧总体评分，并导出 JSON 或 CSV。

快捷键（焦点不在输入框时）：

- `Space`：播放 / 暂停。
- `J` / `L`：后退 / 前进 5 秒。
- `[` / `]`：把当前位置设为起点 / 终点。
- 时间轴获得焦点后，方向键每次移动 1 秒，`Shift + 方向键` 每次移动 5 秒。

## 数据与兼容性

每个项目使用独立 UUID 目录：

```text
data/projects/<project-id>/
├── project.json       # 项目、匿名被试元数据、媒体、标注与总体评分
├── video.<extension>  # 上传的视频或已验证的 H.264/MP4 输出
├── source.avi         # AVI 导入时保留的原始录像（可选）
└── source_session/    # 经 checksum 验证的 Session 元数据与 WAV（可选）
```

`project.json` 采用临时文件写入、文件与目录同步、原子替换，避免程序中断留下半份 JSON。视频先分块写入临时文件，通过容器签名检查后再原子改名；不会把整个大文件读入内存。读写事务同时使用线程锁和跨进程文件锁，两个进程误用同一数据目录时不会静默丢标注。

“原地打开 Session”模式只在 `data/projects/<project-id>/project.json` 中保存轻量索引，
原 Session 中既有录像、WAV 和采集数据保持不变。标注和必要的浏览器播放派生文件写在：

```text
<session>/.copilot-annotations/<project-id>/
├── annotations.json
├── annotations.csv
└── video.mp4          # 仅当原录像为 AVI 时生成
```

新建项目默认使用 Session 文件夹名，例如 `20260901-001036-115`。进入项目后可直接编辑
工作区顶部标题，按 Enter 或移出输入框保存，按 Escape 放弃本次修改。原地项目依赖原
Session 路径；移动 Session 后项目会明确报错。需要跨机器迁移时仍可使用“上传副本”模式。
创建原地项目时会流式验证 checksum 清单中的全部文件，包括 controls、states、profile、
calibration、音频和元数据；缺失或摘要不一致时拒绝建立项目。

在支持 POSIX 权限的系统上，数据目录默认为 `0700`，视频与 JSON 默认为 `0600`。Windows 上仍应依赖用户账号权限和磁盘加密保护敏感视频。

新平台显式记录：

- `schema_version: "1.2"`（读取兼容 `1.0`、`1.1`，下一次写入时迁移）
- `source_type: "uploaded_video"`
- `time_base: "media"`
- `participant_metadata`：匿名学员/教员编号、训练阶段、经验水平和机组角色
- `media_id`、原始文件名、大小、SHA-256 和时长

这里的 `start_time` / `end_time` 是“上传视频自身从 0 开始的秒数”。原采集平台的标注时间以学员录像/实验会话为主时间轴，两者不能在缺少映射时直接混用。

导出的 JSON 把 `annotations`、`dimension_scores` 等 evaluation 字段保留在根层，兼容原平台的导出形状；同时增加 `participant_metadata`、媒体时间基准和校验信息。CSV 会在每条标注行中重复五个被试元数据字段，便于直接进入统计流程。`session_id` 使用独立项目 ID，以保持字段兼容，但它不代表一个采集会话。

## Session 关联与对齐 API

`PUT /api/projects/{id}/source-session` 接收以下 JSON 文本字段：

- 必需：`manifest_text`、`session_summary_text`、`session_setup_text`、`instructor_marks_text`、`checksums_text`。
- 可选音频对：`audio_manifest_text` 与 `audio_timing_text`，二者必须同时存在。
- 可选：`session_id`；未提供时按 `manifest.created_t_ms` 生成稳定 ID。
- 可选：`file_sha256`，键为 Session 文件名、值为浏览器在本机计算的摘要。若它覆盖 checksum 清单全部文件，响应中的校验范围为 `full_session`；否则明确标为 `imported_metadata`，不会把未读取的 controls/states 误报为已校验。

解析器要求完整 Adaptive Session v1、QPC `elapsed_us` 时钟、核心文件 checksum 声明、成对且顺序合法的 `event_start/event_end`，并把每段事件转换成稳定的 `source_event_id`。标注可用同名字段引用来源事件。

当前页面根据 `video_manifest.json` 中的 `start_request_elapsed_us`、`stop_request_elapsed_us` 和浏览器读取到的媒体时长自动计算 `media_seconds = scale * elapsed_us / 1e6 + offset_seconds`。旧 Session 缺少有效录像端点时回退到 Session 起止时间。既有 alignment API 暂时保留用于读取旧项目，但页面展示、事件跳转和 WAV 播放均不再依赖人工确认。

WAV 使用 `PUT /api/projects/{id}/source-session/audio` 流式上传，必须与 `audio_manifest.json` 的 16 kHz、单声道、PCM16、frames 以及 `audio.wav` checksum 一致。GET/HEAD 同路径支持 Range；`audio/timing` 返回按 `sample_index` 和 `elapsed_us` 严格递增的锚点。锚点间使用分段线性插值：先把 Session 时刻换算为 sample index，再除以 sample rate 得到 WAV 播放位置，避免把 WAV 的 sample 0 错当成 Session 的 0 秒。

AVI 接口为 `POST /api/import-jobs?filename=...&title=...`（raw body）、`GET /api/import-jobs/{job_id}` 和 `DELETE /api/import-jobs/{job_id}`。队列只有一个 worker；queued/running/succeeded/failed/cancelled 状态写入 `data/import_jobs/`。输出只有在 FFprobe 确认为 H.264、尺寸和时长有效后才成为项目视频，原 AVI 和来源 SHA-256 保留用于审计。

## 视频支持边界

浏览器直接上传允许 MP4、M4V、WebM、OGG/OGV、MOV，并验证扩展名和基础容器签名。X-Plane 的 AVI 走独立导入接口：只有检测到完整 FFmpeg/FFprobe 工具链时才允许上传，随后转为 H.264/MP4 并用 FFprobe 再验证；程序运行时不会联网下载工具。

能否播放还取决于目标浏览器和操作系统支持的内部编解码器。跨机器最稳妥的是：

- 容器：MP4
- 视频：H.264
- 音频：AAC

若页面提示无法解码，请先在外部工具中转为上述格式后再上传。MOV 在 macOS 浏览器通常支持较好，在部分 Windows 浏览器可能无法播放。

工具解析顺序：先读取 `ANNOTATOR_FFMPEG_PATH` 与 `ANNOTATOR_FFPROBE_PATH`（必须成对），再检查 `vendor/ffmpeg/windows-x64/` 及其 `bin/` 子目录。打包版若携带工具，还必须同时携带 `vendor/ffmpeg/LICENSE*`。可通过 `GET /api/import-capabilities` 查看当前机器是否具备 AVI 导入能力及明确的缺失原因。航校便携版固定使用包内工具并报告 `tool_source: "bundled"`，不受目标机器同名环境变量影响。

## 打包与迁移

安全默认只打包应用代码，不包含运行时数据：

```bash
.venv/bin/python scripts/package.py
```

明确包含现有视频和标注：

```bash
.venv/bin/python scripts/package.py --with-data
```

如果启动时使用了项目目录外的 `--data-dir`，打包时必须传入同一路径，否则无法知道要迁移哪份数据：

```bash
.venv/bin/python scripts/package.py --with-data --data-dir /path/to/annotator-data
```

Windows 源码包对应命令：

```bat
.venv\Scripts\python.exe scripts\package.py --with-data
```

压缩包输出到 `dist/`。脚本支持 Zip64，可处理大于 4 GB 的视频；它使用应用文件白名单，排除 `.venv`、`.env`、缓存、符号链接和旧打包产物，不覆盖已有输出文件，并通过临时文件原子完成压缩包。

`vendor/` 不是整树打包：仅允许 FFmpeg/FFprobe、`LICENSE*`、来源说明与 checksum 清单。工具必须成对出现，存在二进制却缺少许可证时打包会直接失败。当前仓库不伪造也不在运行时下载二进制；Windows 便携包采用 FFmpeg 官方下载页所链接的 Gyan GPL 构建，并在包内保留许可证和来源记录。

迁移步骤：

1. 停止正在运行的服务，避免打包瞬间仍有上传或保存操作。
2. 运行 `--with-data` 打包；仅在使用默认 `data/` 时，也可复制整个目录，但不要复制 `.venv`。
3. 在目标机器解压并运行对应系统的 `setup`。
4. 启动后，左侧项目列表会从随包 `data/projects` 自动恢复。

建议同时保留一份只读备份。若升级后需要回滚，停止服务并恢复先前整个目录即可。上传副本
项目没有外部路径依赖；原地项目还必须连同原 Session 文件夹一起保留，并保持其路径不变。

## 配置

可通过命令行或环境变量调整：

```bash
./start.sh --host 127.0.0.1 --port 8765 --max-upload-gb 20 --data-dir ./data
```

| 环境变量 | 默认值 | 含义 |
|---|---:|---|
| `ANNOTATOR_HOST` | `127.0.0.1` | 监听地址 |
| `ANNOTATOR_PORT` | `8765` | 监听端口 |
| `ANNOTATOR_MAX_UPLOAD_GB` | `20` | 单个视频上传上限 |
| `ANNOTATOR_FFMPEG_PATH` | 空 | 自定义 `ffmpeg` 可执行文件绝对路径，需与 FFprobe 成对设置 |
| `ANNOTATOR_FFPROBE_PATH` | 空 | 自定义 `ffprobe` 可执行文件绝对路径，需与 FFmpeg 成对设置 |

命令行参数优先于环境变量。

`.env.example` 只是配置示例，原生启动脚本不会自动读取 `.env`。使用环境变量时请先在当前 shell 中 `export`（Windows 使用 `set`），或直接采用上面的命令行参数。

## 安全说明

- 默认只监听本机回环地址，没有远程账号系统；服务会校验 `Host`、`Origin` 和浏览器跨站来源，拒绝 DNS rebinding 与跨站写入。
- 原地文件夹选择仅允许回环地址和同源页面调用；服务端使用 10 分钟有效、单次消费的随机令牌，绝对路径不会返回浏览器。
- 不要在有敏感学员视频时把 `--host` 改成 `0.0.0.0`，除非外围已有可信的认证、TLS 和网络访问控制。
- 上传文件使用生成的存储名，不使用原文件名拼接路径，防止目录穿越和覆盖。
- 标注文本长度、时间范围、胜任力键和值均在服务端校验。
- 请求连接和并发数有界，大文件上传串行执行并在落盘前检查文件大小与剩余空间。
- CSV 导出会转义可能触发电子表格公式执行的文本。
- 应用不上传遥测或数据；磁盘访问保护依赖目标机器本身的账号权限和磁盘加密。
- 当前定位是单机单标注员工具，请勿在多个浏览器标签页中同时修改同一条标注或总体评分；多人协作应在外围增加账号系统和版本冲突控制。
- 单个上传有大小上限，但没有全局磁盘配额；长期使用时应定期检查 `data/` 占用并做好只读备份。

## 验证

项目使用 Python 标准库测试，不依赖 pytest：

```bash
.venv/bin/python -m unittest discover -s tests -v
node --check app/static/app.js
node tests/test_upload_drop.cjs
.venv/bin/python -m compileall -q app tests scripts
```

`node` 只用于可选的前端语法检查，不是运行依赖。测试覆盖项目创建、容器伪装拒绝、SHA-256、私有文件权限、线程与跨存储实例并发、时间和三态校验、标注 CRUD、总体评分、Host/Origin 防护、HTTP Range、静态安全响应头、安全打包、JSON/CSV 导出与 CSV 公式防护。

Windows 便携发布还执行：

```bat
.venv\Scripts\python.exe scripts\build_windows_portable.py
```

构建只有在冻结 EXE 自检通过后才生成 ZIP，并在旁边写出 `.zip.sha256`；ZIP 内的
`PACKAGE_MANIFEST.sha256` 可复核每一个发布文件，且不会包含开发目录已有的视频、标注或
`import_jobs`。
