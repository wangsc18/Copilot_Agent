# Third-Party Notices

This project vendors `nlohmann/json` version 3.12.0 as a single header under
`third_party/nlohmann/json.hpp`.

- Upstream: https://github.com/nlohmann/json
- License: MIT; see `third_party/nlohmann/LICENSE.MIT`
- Pinned `json.hpp` SHA-256: `AAF127C04CB31C406E5B04A63F1AE89369FCCDE6D8FA7CDDA1ED4F32DFC5DE63`

## FFmpeg

The Windows school package redistributes a 64-bit static FFmpeg executable for local H.264 screen capture.

- Project: FFmpeg
- Upstream and official source downloads: https://ffmpeg.org/download.html#get-sources
- Bundled-build provider: https://www.gyan.dev/ffmpeg/builds/
- Corresponding source revision: https://github.com/FFmpeg/FFmpeg/commit/bf1b838f2a
- License: GNU General Public License, version 3 (GPLv3)
- Packaged license: `payload/CoPilotAdaptiveDataCollector/tools/FFmpeg-LICENSE.txt`
- Packaged build/source record: `payload/CoPilotAdaptiveDataCollector/tools/FFmpeg-SOURCE.txt`

FFmpeg runs as a separate local process. It is not linked into the X-Plane plugin, and the collector never
downloads an executable or uploads recorded media at runtime.
