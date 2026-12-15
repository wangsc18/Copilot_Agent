# Native Video Transcode Integration

`VideoTranscoder` converts the one X-Plane native `.avi` or `.mov` recording in
a session to `screen_recording.mp4` without blocking the caller.

## Output profile

- H.264 (`libx264`), `yuv420p`
- maximum width 960 pixels, aspect ratio preserved and dimensions kept even
- constant 10 fps
- 800 kbit/s target and maximum video bitrate
- no audio track (audio remains in the collector's separate capture artifact)

## Durable lifecycle

The worker writes `video_processing.json` before each destructive or
externally visible transition:

1. `transcoding`: FFmpeg writes only
   `screen_recording.transcode.partial.mp4`.
2. `validating`: FFmpeg decodes the complete partial file and runs
   `blackdetect`.
3. `ready_to_commit`: decode, positive duration/frame count, and non-all-black
   checks have passed.
4. `output_committed`: the partial file has been atomically renamed to
   `screen_recording.mp4`.
5. `completed`: the unchanged native source has been deleted.

On restart, `start_or_resume()` reads the checkpoint and continues at the
recorded phase. A stale partial from an interrupted encode is replaced. A final
file already recorded as committed is not encoded again. A `failed` checkpoint
is terminal so repeated polling or restarts cannot create a retry loop; retain
the source and checkpoint for diagnosis before explicitly clearing the failed
checkpoint for an operator-requested retry.

The source file is deleted only after the validated output is committed and its
size and last-write timestamp still match the checkpoint. Any FFmpeg, decode,
duration, black-frame, filesystem, or source-identity failure preserves it.

`video_transcode.lock` is opened with Windows sharing disabled for the entire
active lifecycle. A second plugin/Manager instance receives
`already_processing`; the operating system releases the lock after a crash. The
file's existence is never treated as ownership, so a stale filename is harmless.

## Caller contract

Keep one `VideoTranscoder` instance alive while a job is active. Call
`start_or_resume()` after X-Plane has stopped recording and closed its AVI/MOV.
The session must be below `<collector_directory>/sessions`, and FFmpeg must be a
regular file below the collector directory (normally `tools/ffmpeg.exe`).

```cpp
adaptive::VideoTranscoder video_transcoder;
std::string error;
if (!video_transcoder.start_or_resume({}, collector_dir, session_dir, &error)) {
    // Surface error; the native source remains untouched.
}

// From the existing non-blocking manager/plugin tick:
const auto state = video_transcoder.poll();
if (state.finished) {
    // screen_recording.mp4 is committed and the native source is gone.
} else if (state.failed) {
    // Report state.error; preserve source/checkpoint/logs.
}
```

`status()` is a side-effect-free snapshot. `poll()` advances a completed child
stage and never waits for a running FFmpeg process. `interrupt()` or destruction
terminates the owned process tree and deliberately leaves a resumable checkpoint.

## CMake integration

No CMake file is changed by this implementation. Add `src/VideoTranscoder.cpp`
to both `adaptive_collector_core` and `adaptive_manager_core` when the plugin and
Manager both construct it. The header is found through their existing `src`
include directory.

Register the independent test with the following target; do not also compile
`VideoTranscoder.cpp` directly into the test because the linked core owns it.

```cmake
add_executable(video_transcoder_tests tests/VideoTranscoderTests.cpp)
target_compile_options(video_transcoder_tests PRIVATE /utf-8 /W4 /permissive-)
target_compile_definitions(video_transcoder_tests PRIVATE
    NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00
)
target_link_libraries(video_transcoder_tests PRIVATE adaptive_collector_core)
set_target_properties(video_transcoder_tests PROPERTIES
    MSVC_RUNTIME_LIBRARY MultiThreaded$<$<CONFIG:Debug>:Debug>
)
add_test(NAME video_transcoder_tests COMMAND video_transcoder_tests)
```
