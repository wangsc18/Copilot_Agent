# X-Plane Native Capture and Compressed Video Test Guide

Video is optional supporting evidence for instructor annotation. It does not replace controls, states,
instructor marks or synchronized microphone audio. Obtain participant consent before recording.

## Default v0.5.0 pipeline

The v0.5.0 package uses X-Plane's native recorder for capture and the packaged FFmpeg executable for
post-capture conversion:

```text
capture backend: xplane_avi
X-Plane movie width: 960
X-Plane movie frame rate: 10 FPS
X-Plane time compression: 1
output codec/container: H.264/MP4
output maximum width: 960
output frame rate: 10 FPS
output bitrate: 800 kbps
output pixel format: yuv420p
```

The installer changes the X-Plane movie settings only while the installed `video.json` uses
`backend: xplane_avi`. It first backs up `X-Plane.prf`, then sets `_movie_dx=960`,
`_movie_framerate=10` and `_time_compression=1`. Use the manager's one-click restore action to restore the
backup. Do not edit or delete the backup manually.

The nominal H.264 payload at 800 kbps is about `360 MB/hour`, with some container variation. The temporary
native AVI can be much larger, so ensure the X-Plane and Session drives have enough headroom for both the AVI
and MP4 during conversion. The video intentionally has no audio track. The separately recorded `audio.wav`
shares the Session clock and is combined by the annotation workflow.

## Processing and integrity

After Stop Session, the plugin attaches the newly created native AVI and starts background conversion. It fully
decodes the source and converted output, checks that the output contains a non-black frame, and requires:

```text
abs(source duration - output duration) <= max(2 seconds, 1% of source duration)
```

The source AVI is deleted only after every check passes. If conversion or validation fails, the source remains
available for diagnosis and retranscoding.

`video_manifest.json` schema v3 separates source capture from final content validity.
`video_processing.json` records durable processing progress. A lock file prevents two workers from converting
the same Session. Stop Session can therefore complete telemetry collection while video still shows
`processing`. Do not assume the video failed just because the MP4 is not immediately present. If X-Plane
closes before processing finishes, opening the Session in `CoPilotCollectorManager.exe` resumes recoverable
work. Video completion or failure does not alter controls, states, marks or audio.

## Workstation pre-check

1. Install the complete v0.5.0 package with `CoPilotCollectorManager.exe`.
2. Confirm that `video.json` uses `xplane_avi` and that
   `<X-Plane>/CoPilotAdaptiveDataCollector/tools/ffmpeg.exe` exists.
3. Confirm the manager reports that the X-Plane movie preferences were backed up and configured.
4. Keep sufficient free space for the temporary native AVI as well as the final MP4.
5. Start X-Plane 11, load the real training aircraft, and wait until its cockpit is fully visible.
6. Ensure X-Plane's recorder is not already running before starting the collector Session.

A missing or invalid `video.json` fails closed: video is disabled and the configuration error is reported.
Telemetry, marks and audio can still be recorded.

## Two-minute pre-check

Perform this check after installation, microphone changes, X-Plane preference changes, or plugin updates:

1. Enable `[ ] Record X-Plane video (next session)`, then click `Start Session`.
2. Keep the Session running for two minutes. Move the cockpit view, operate visible controls and instruments,
   and start/end one instructor event so the image cannot be mistaken for a static frame.
3. Speak several clearly identifiable sentences into the selected microphone.
4. Click `Stop Session`. Observe whether video is still processing; keep X-Plane open when practical, or close
   it and use the manager to resume processing.
5. In the manager, validate the Session and wait until video reaches either a completed or failed terminal state.
6. Open the final `screen_recording.mp4` and manually confirm the real cockpit is visible, moving and not black
   or frozen.
7. Play `audio.wav` and manually confirm the spoken sentences are clear and correspond to the test period.

Automatic non-black, decode, duration and audio-activity checks are necessary but not sufficient. Audio activity
does not prove intelligible speech, and a decoded video does not prove that it shows the intended cockpit.

## Ten-minute acceptance test

Before any formal school collection, run one continuous ten-minute Session using the real aircraft, display
mode, plugins and microphone that will be used in training:

1. Exercise representative controls, avionics and instructor event marks throughout the ten minutes.
2. Include speech near the beginning, middle and end.
3. Stop the Session and allow or resume background video processing.
4. Validate with the manager. Review `session_summary.json` schema v2 and confirm the separate
   `telemetry_usable`, `audio_usable`, `video_usable` and `multimodal_usable` results.
5. Watch samples from the beginning, middle and end of the MP4, including visible motion and event markers.
6. Listen to the corresponding beginning, middle and end of `audio.wav`.
7. Compare the source/output duration result against the `max(2 seconds, 1%)` tolerance.

Do not approve the workstation for formal multimodal collection until both manual viewing and listening pass.
A video or audio failure may leave telemetry usable, but the Session is not a usable multimodal sample.

## Files to retain when reporting a problem

```text
video_config_snapshot.json
video_manifest.json
video_processing.json
video_transcode.lock (if present)
video_source_probe.log
video_transcode.log
video_validation.log
screen_recording.mp4, partial MP4, and retained source AVI
session_summary.json
<X-Plane>/Log.txt
```

Do not modify these files before copying the complete Session for diagnosis. If the manager resumes processing,
wait for its terminal result before making the diagnostic copy.

## Recovery and preference rollback

For interrupted processing, select the Session in `CoPilotCollectorManager.exe` and run validation. The manager
uses `video_processing.json` to resume work and reports the resulting video status separately from telemetry.

To restore the pre-install X-Plane movie settings, close X-Plane and use the manager's one-click movie preference
restore action. Restoring preferences does not remove the collector, delete Sessions or change completed media.
Reinstalling with the default `xplane_avi` backend backs up/configures the applicable settings again.
