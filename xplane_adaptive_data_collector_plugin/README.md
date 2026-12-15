# Co-Pilot Adaptive Data Collector

Independent X-Plane 11 data-collection plugin for aircraft-specific control schemas and synchronized media.

This project does **not** replace or modify `xplane_data_collector_plugin`. It uses a separate plugin
signature, install directory, configuration root and session schema. The current eight-channel Encoder
and Runtime do not consume adaptive sessions; a future profile-aware Encoder must use the embedded
Profile snapshot and manifest mapping.

## Runtime identity

- Plugin name: `Co-Pilot Adaptive Data Collector`
- Signature: `co.copilot.adaptivecollector`
- Plugin path: `<X-Plane>/Resources/plugins/CoPilotAdaptiveDataCollector/64/win.xpl`
- Configuration/data root: `<X-Plane>/CoPilotAdaptiveDataCollector/`
- Supported: X-Plane 11 on Windows x64

The plugin does not use networking, Python, XPC or keyboard interception. Aircraft datarefs are read only.
Known aircraft commands are observed with after-handlers that return `1`, so command processing continues.

The collector records one selected Windows microphone through WASAPI. Audio capture is
16 kHz, mono, PCM16. Controls, states, marks and WASAPI packet anchors use one QPC-backed Session clock,
so audio does not need to be aligned by file creation time. Audio is optional in survey mode and required for
a formal multimodal training candidate, but audio failure does not stop telemetry. During installation, the
manager lists active input devices, preserves an existing
active selection during upgrades, otherwise selects the Windows default communications device, and requires a
five-second spoken test before saving an enabled `audio.json`. If Windows invalidates the selected device
during a Session, capture retries only that same endpoint after 0.5, 1, 2, 4 and 8 seconds. Missing QPC time is
represented by silence so the audio timeline does not collapse. Even if recovery fails, the WAV header is
finalized and telemetry continues. A detected signal is only evidence of audio activity, not proof of clear
speech; every acceptance test therefore includes manual listening.
`audio_manifest.json` schema v2 records the finalized WAV, timeline coverage, reconnect count and terminal
error independently from telemetry usability.

The default optional video backend is `xplane_avi`. X-Plane records the cockpit through its native recorder,
then the collector converts the attached AVI in the background to H.264 MP4 with a maximum width of 960,
10 FPS, 800 kbps and `yuv420p`. The packaged FFmpeg executable is the local transcoder; it does not directly
capture the X-Plane window. The installer backs up `X-Plane.prf` and, only for this backend, sets
`_movie_dx=960`, `_movie_framerate=10` and `_time_compression=1`. The manager also exposes one-click
restoration of the original movie preferences.
These native-backend values are a fixed, versioned capture profile in v0.5.0. A hand-edited
`xplane_avi` configuration with different width, frame rate or bitrate is rejected instead of recording
metadata that the transcoder cannot honor. Direct FFmpeg capture remains a legacy schema-v2 fallback and may
use its supported configurable values.

Video is selected independently for each session with `[ ] Record X-Plane video (next session)`, and the
selection resets after Start Session. Start and every instructor `event_start` enqueue a roughly one-second
`SYNC` overlay in the main X-Plane flight window. The mark log records the first and last draw-attempt
timestamps on the same Session clock as controls, states and audio. These fields do not claim that the recorder
captured a particular frame; the resulting picture and sound still require human review.

An invalid or missing `video.json` fails closed: video is disabled and telemetry, marks and audio remain
available. Video processing failure also remains modality-local and does not discard otherwise usable
telemetry.

## Modes

- `survey`: control channels are the ordered resolved subset recorded in the session manifest. State channels
  always preserve the complete Profile order and length; an unresolved or temporarily unreadable state is stored
  as `x=0` with the matching `valid=false`, so zero and missing data remain distinguishable. The shipped
  `xp11-generic-survey-v1` is deliberately broad (20 controls and 100 states): use it once to discover ranges,
  changes, command activity and installed avionics. It is diagnostic data, never a formal training candidate or
  direct model input.
- `formal`: requires one uniquely matched approved Profile, explicit confirmation, configured site IDs,
  all control/required-state bindings, and a passing calibration receipt for the current aircraft/Profile/
  workstation tuple.

Continuous and latched values are stored raw. Command channels are stored in the same vector using:

```text
0 idle, 1 begin, 2 held, 3 end, 4 once
```

The broad generic survey samples controls at 20 Hz and its 100-state diagnostic vector at 10 Hz. The approved
C172SP Profile retains 20 Hz state sampling for closed-loop dynamics. A production aircraft Profile should
keep only the controls and state needed by that aircraft, task and downstream Summarizer; do not promote the
broad survey vector unchanged. The Profile format permits 10-50 Hz control sampling and state sampling from
2 Hz up to the configured control rate. The plugin checks absolute monotonic
deadlines on every simulator frame, skips missed deadlines without backfilling, and therefore avoids cumulative
cadence drift. Every recorded frame includes epoch time for audio/video alignment and monotonic elapsed time for
cadence verification. An isolated sub-second callback gap is retained as an auditable warning; a gap over one
second, or repeated gaps above the configured tolerance, invalidates the session.
Each session embeds exact Profile and calibration snapshots with SHA-256 identities.

## Dynamic and navigation state

The shipped C172 and broad generic survey Profiles can probe numeric X-Plane 11 DataRefs for:

- body roll/pitch/yaw rates, angle of attack, sideslip, flight path, load factors and magnetic heading;
- pilot inputs, augmented control ratios, representative surface deflections, trim and configuration;
- NAV1/NAV2 power, active/standby frequencies, selected course, navaid type, bearing, TO/FROM,
  signal flags, lateral/vertical deviation and DME;
- ADF/NDB receiver settings and bearing;
- GPS course, bearing, deviation, vertical-guidance availability and distance;
- ILS marker beacons and selected numeric FMS vertical-path values.

Navigation channels are optional because an aircraft may not install that receiver, and third-party aircraft
may expose private avionics DataRefs instead of updating X-Plane's standard ones. Optional does not mean the
value is trusted: a survey must exercise each installed receiver and compare the recorded values with the
cockpit instruments. Put a verified aircraft-private source before the standard fallback in a variant Profile.
Frequency decoding is receiver-specific: canonical ADF fields are stored in kHz (`210` means `210 kHz`), while
a NAV raw value such as `11170` displays as `111.70 MHz`. Legacy sessions named ADF fields with a `_10hz`
suffix; treat those recorded numbers as kHz and do not apply the NAV `/100` display conversion.

After a survey, inspect the session against the manifest rather than interpreting vector positions by hand:

```powershell
python .\xplane_adaptive_data_collector_plugin\tools\inspect_session.py `
  "E:\path\to\CoPilotAdaptiveDataCollector\sessions\SESSION_ID"
```

Use the reported resolution, validity, activity and range evidence to create a new versioned aircraft Profile.
Remove unused channels, keep only verified sources, then calibrate and review it before changing its status to
`approved`. The compact approved Profile, not `xp11-generic-survey-v1`, defines formal collection and model data.

The ordered state vector is numeric by design. Station identifiers, GPS waypoint names and FMS CDU text are
X-Plane byte-array DataRefs and are therefore not inserted into states.jsonl.x. A future schema should record
them in a separate low-rate or change-triggered text stream rather than coercing text into unstable numeric
codes.

## Video capture and integrity

With the default `xplane_avi` backend, the collector toggles X-Plane's native recorder, identifies the newly
created AVI under `<X-Plane>/Output`, and attaches it to the Session. When installing this backend, the manager
preserves an original preference backup and updates only these X-Plane movie settings:

```text
_movie_dx 960
_movie_framerate 10
_time_compression 1
```

Use the manager's restore command to put the backed-up movie preferences back. Do not edit or delete the backup
by hand.

After capture, a background worker transcodes the native AVI to `screen_recording.mp4` with H.264,
`max_width_px=960`, `frame_rate_hz=10`, `bitrate_kbps=800` and `yuv420p`. The nominal encoded video
payload at 800 kbps is about 360 MB/hour, although the temporary source AVI can still be much larger. The worker
fully decodes the source and output, requires a non-black output frame, and requires their durations to differ
by no more than `max(2 seconds, 1%)`. The source AVI is deleted only after all checks pass. A failed check keeps
the source for diagnosis and possible retranscoding.

`video_processing.json` is the durable processing checkpoint, while an exclusive lock prevents two workers
from processing the same Session. If X-Plane closes while conversion is pending, the manager can resume it
during Session validation. Stopping a Session may therefore leave video in a processing state even though
telemetry collection has already completed. Conversion completion or failure never changes the recorded
controls, states or marks.

The packaged `video.example.json` contains these defaults. `ffmpeg_relative_path` is constrained beneath the
collector root, and the executable is installed as `tools/ffmpeg.exe`. Before school collection, run both the
two-minute pre-check and the ten-minute acceptance test described in `VIDEO_CAPTURE_TEST_GUIDE.md`. Open the
MP4 and confirm that it contains the real moving cockpit rather than a black or frozen image.

Do not delete or rename a broken `video.json` to request alternate behavior. A missing or invalid configuration
disables video and reports the configuration error. Do not describe a successful telemetry Session as invalid
solely because optional video failed.

`session_summary.json` schema v2 reports `telemetry_usable`, `audio_usable`, `video_usable` and
`multimodal_usable` separately. This allows downstream processing to keep valid telemetry while excluding a
failed media modality. Older summary schemas remain readable.

`video_manifest.json` schema v3, `video_processing.json` and `video_config_snapshot.json` describe capture and
conversion state. Large media is intentionally not synchronously hashed inside X-Plane; calculate an archival
hash later if the research transfer protocol requires it.

## Build

Prerequisites:

- CMake 3.16+
- Visual Studio with x64 C++ tools
- X-Plane SDK under `../xplane_data_collector_plugin/SDK`, or pass `-DXPLANE_SDK_ROOT=<path>`

```powershell
cmake -S xplane_adaptive_data_collector_plugin `
      -B xplane_adaptive_data_collector_plugin\build -A x64 -DBUILD_TESTING=ON
cmake --build xplane_adaptive_data_collector_plugin\build --config Release --parallel
ctest --test-dir xplane_adaptive_data_collector_plugin\build -C Release --output-on-failure
```

Output:

```text
xplane_adaptive_data_collector_plugin/build_output/CoPilotAdaptiveDataCollector/64/Release/win.xpl
xplane_adaptive_data_collector_plugin/build_output/CoPilotCollectorManager/Release/CoPilotCollectorManager.exe
xplane_adaptive_data_collector_plugin/build_output/AudioCaptureProbe/Release/AudioCaptureProbe.exe
```

Build the offline package with:

```powershell
powershell -ExecutionPolicy Bypass -File `
  .\xplane_adaptive_data_collector_plugin\deployment\Build-Release.ps1
```

The v0.5.0 school package is portable: extract the complete folder and double-click
`CoPilotCollectorManager.exe`. The manager validates the package, installs or updates the plugin,
writes workstation identifiers, configures and tests the microphone, preserves locally modified Profiles,
and validates collected Sessions.
PowerShell deployment scripts remain developer fallbacks in the source tree and are not shipped in the
school-facing ZIP.

Audio and screen recording can contain personal data. Do not distribute a school build until microphone
selection, recording consent, target-workstation testing, encrypted transfer and retention rules have been
approved for the study.

See `SCHOOL_USER_GUIDE.txt`, `PROFILE_AUTHORING_GUIDE.md` and `INSTALL_TEST_GUIDE.md` before a
school deployment.
