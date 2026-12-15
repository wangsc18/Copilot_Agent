#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace adaptive {

inline constexpr int kVideoConfigSchemaVersion = 1;
inline constexpr const char* kVideoPartialFilename = "screen_recording.partial.mp4";
inline constexpr const char* kVideoFilename = "screen_recording.mp4";
inline constexpr const char* kVideoEncoderLogFilename = "video_encoder.log";
inline constexpr std::uint32_t kXPlaneAviMaxWidthPx = 960;
inline constexpr std::uint32_t kXPlaneAviFrameRateHz = 10;
inline constexpr std::uint32_t kXPlaneAviTranscodeBitrateKbps = 800;

enum class VideoBackend {
    Ffmpeg,
    XPlaneAvi,
};

enum class VideoCaptureTarget {
    XPlaneWindow,
    Desktop,
};

enum class VideoEncoder {
    Libx264,
    MediaFoundationH264,
};

struct VideoConfig {
    int schema_version = kVideoConfigSchemaVersion;
    bool enabled = true;
    bool required_in_formal = false;
    VideoBackend backend = VideoBackend::XPlaneAvi;
    std::filesystem::path ffmpeg_relative_path = std::filesystem::path("tools") / "ffmpeg.exe";
    VideoCaptureTarget capture_target = VideoCaptureTarget::XPlaneWindow;
    VideoEncoder encoder = VideoEncoder::Libx264;
    std::uint32_t frame_rate_hz = kXPlaneAviFrameRateHz;
    std::uint32_t max_width_px = kXPlaneAviMaxWidthPx;
    std::uint32_t bitrate_kbps = kXPlaneAviTranscodeBitrateKbps;
    std::uint32_t stop_timeout_ms = 10'000;
    std::uint32_t startup_probe_ms = 100;
    std::uint32_t minimum_free_space_mb = 2'048;
    bool draw_mouse = false;
};

VideoConfig load_video_config(const std::filesystem::path& path);
std::string serialize_video_config(const VideoConfig& config);
void validate_video_config(const VideoConfig& config);

std::string video_capture_target_name(VideoCaptureTarget target);
std::string video_encoder_name(VideoEncoder encoder);
std::string video_backend_name(VideoBackend backend);

// Nominal payload estimate. Container overhead is deliberately not included.
std::uint64_t estimated_video_bytes(const VideoConfig& config, std::uint64_t duration_seconds);

}  // namespace adaptive
