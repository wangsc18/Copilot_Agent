#pragma once

#include "VideoConfig.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace adaptive {

inline constexpr int kVideoTranscodeCheckpointSchemaVersion = 2;
inline constexpr std::uint32_t kVideoTranscodeMaxWidthPx = kXPlaneAviMaxWidthPx;
inline constexpr std::uint32_t kVideoTranscodeFrameRateHz = kXPlaneAviFrameRateHz;
inline constexpr std::uint32_t kVideoTranscodeBitrateKbps = kXPlaneAviTranscodeBitrateKbps;
inline constexpr const char* kVideoTranscodePartialFilename =
    "screen_recording.transcode.partial.mp4";
inline constexpr const char* kVideoTranscodeFinalFilename = "screen_recording.mp4";
inline constexpr const char* kVideoTranscodeCheckpointFilename =
    "video_processing.json";
inline constexpr const char* kVideoTranscodeLockFilename = "video_transcode.lock";
inline constexpr const char* kVideoTranscodeLogFilename = "video_transcode.log";
inline constexpr const char* kVideoValidationLogFilename = "video_validation.log";
inline constexpr std::int64_t kVideoDurationAbsoluteToleranceUs = 2'000'000;
inline constexpr double kVideoDurationRelativeTolerance = 0.01;

enum class VideoTranscodePhase {
    Idle,
    ProbingSource,
    Transcoding,
    Validating,
    ReadyToCommit,
    OutputCommitted,
    Completed,
    Failed,
};

const char* video_transcode_phase_name(VideoTranscodePhase phase) noexcept;

struct VideoTranscodeConfig {
    std::filesystem::path ffmpeg_relative_path =
        std::filesystem::path("tools") / "ffmpeg.exe";
};

struct VideoTranscodeStatus {
    VideoTranscodePhase phase = VideoTranscodePhase::Idle;
    bool attempted = false;
    bool resumed = false;
    bool running = false;
    bool finished = false;
    bool failed = false;
    bool source_deleted = false;
    std::uint32_t process_id = 0;
    std::optional<std::uint32_t> exit_code;
    std::filesystem::path source_path;
    std::filesystem::path partial_path;
    std::filesystem::path output_path;
    std::filesystem::path checkpoint_path;
    std::int64_t source_duration_us = 0;
    std::int64_t output_duration_us = 0;
    std::int64_t duration_us = 0;
    std::int64_t black_duration_us = 0;
    std::string error;
};

class VideoTranscoder {
public:
    VideoTranscoder();
    ~VideoTranscoder();
    VideoTranscoder(const VideoTranscoder&) = delete;
    VideoTranscoder& operator=(const VideoTranscoder&) = delete;

    // Starts a new job from the unique AVI/MOV in session_directory, or resumes
    // the durable checkpoint already present there. The FFmpeg executable is
    // constrained beneath collector_directory and no command shell is used.
    bool start_or_resume(const VideoTranscodeConfig& config,
                         const std::filesystem::path& collector_directory,
                         const std::filesystem::path& session_directory,
                         std::string* error = nullptr);

    // As above, but requires a particular AVI/MOV source for a new job. A
    // checkpoint always remains authoritative during resume.
    bool start_or_resume(const VideoTranscodeConfig& config,
                         const std::filesystem::path& collector_directory,
                         const std::filesystem::path& session_directory,
                         const std::filesystem::path& source_path,
                         std::string* error = nullptr);

    // poll() advances completed child-process stages without blocking on an
    // active encode. status() only returns the latest snapshot.
    VideoTranscodeStatus poll();
    VideoTranscodeStatus status() const;

    // Stops an owned child process while deliberately leaving its checkpoint
    // resumable. The destructor provides the same process-ownership guarantee.
    void interrupt() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace adaptive
