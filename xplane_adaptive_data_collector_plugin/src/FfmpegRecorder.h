#pragma once

#include "VideoConfig.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace adaptive {

struct FfmpegRecorderStatus {
    bool attempted = false;
    bool starting = false;
    bool startup_confirmed = false;
    bool running = false;
    bool stop_requested = false;
    bool finished = false;
    bool failed = false;
    std::uint32_t process_id = 0;
    std::optional<std::uint32_t> exit_code;
    std::filesystem::path partial_path;
    std::string error;
};

struct FfmpegRecorderResult : FfmpegRecorderStatus {
    bool valid = false;
    bool stop_signal_sent = false;
    bool graceful_stop = false;
    bool forced_termination = false;
    std::filesystem::path output_path;
    std::uintmax_t file_size_bytes = 0;
    std::uint64_t nominal_bytes_per_hour = 0;
};

class FfmpegRecorder {
public:
    FfmpegRecorder();
    ~FfmpegRecorder();
    FfmpegRecorder(const FfmpegRecorder&) = delete;
    FfmpegRecorder& operator=(const FfmpegRecorder&) = delete;

    // ffmpeg_relative_path is resolved beneath collector_directory. No shell is involved.
    bool start(const VideoConfig& config,
               const std::filesystem::path& collector_directory,
               const std::filesystem::path& session_directory,
               std::uintptr_t target_window,
               std::string* error = nullptr);
    // Both methods are non-blocking. request_stop() sends FFmpeg's stdin quit
    // command once; poll_stop() returns a result only after the process exits.
    bool request_stop(std::string* error = nullptr);
    std::optional<FfmpegRecorderResult> poll_stop();

    // Used only while the plugin is being disabled/unloaded. It terminates the
    // process and releases owned handles without waiting for process exit.
    FfmpegRecorderResult terminate_now(const std::string& reason);
    FfmpegRecorderStatus status() const;
    bool running() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace adaptive
