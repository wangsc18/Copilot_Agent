#pragma once

#include "SessionClock.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace adaptive {

constexpr int kAudioConfigSchemaVersion = 1;
constexpr int kAudioManifestSchemaVersion = 2;
// Sanity threshold only: rejects digital silence and one-LSB virtual-device noise; it is not VAD.
constexpr double kMinimumAudioSignalPeak = 0.001;
constexpr std::uint32_t kAudioActivityWindowMs = 20;
constexpr double kMinimumAudioActivityWindowRms = 0.0031622776601683794;  // -50 dBFS
constexpr std::uint64_t kMinimumSpeechActiveDurationMs = 400;
constexpr double kMinimumSpeechActiveFraction = 0.02;
constexpr std::array<std::uint32_t, 5> kAudioReconnectBackoffMs = {
    500, 1'000, 2'000, 4'000, 8'000,
};

inline bool audio_signal_detected(double peak_level) {
    return peak_level >= kMinimumAudioSignalPeak;
}

inline bool audio_speech_activity_detected(std::uint64_t activity_window_count,
                                           std::uint64_t active_window_count) {
    if (activity_window_count == 0 || active_window_count > activity_window_count) return false;
    const auto active_duration_ms = active_window_count * kAudioActivityWindowMs;
    const auto active_fraction = static_cast<double>(active_window_count) /
                                 static_cast<double>(activity_window_count);
    return active_duration_ms >= kMinimumSpeechActiveDurationMs &&
           active_fraction >= kMinimumSpeechActiveFraction;
}

std::uint64_t audio_frames_for_duration_us(std::int64_t duration_us,
                                           std::uint32_t sample_rate_hz);
std::uint64_t audio_duration_us_for_frames(std::uint64_t frames,
                                           std::uint32_t sample_rate_hz);
double audio_capture_coverage_ratio(std::uint64_t captured_frames,
                                    std::uint64_t requested_duration_us,
                                    std::uint32_t sample_rate_hz);

struct AudioActivityMetrics {
    double overall_rms = 0.0;
    std::uint64_t activity_window_count = 0;
    std::uint64_t active_window_count = 0;
    std::uint64_t active_duration_ms = 0;
    double active_fraction = 0.0;
    bool speech_activity_detected = false;
};

class AudioActivityAccumulator {
public:
    AudioActivityAccumulator(std::uint32_t sample_rate_hz, std::uint16_t channels);

    void observe_pcm16(const std::int16_t* interleaved_samples, std::uint64_t frames);
    AudioActivityMetrics metrics() const;

private:
    void finish_window();

    std::uint16_t channels_ = 0;
    std::uint64_t samples_per_window_ = 0;
    std::uint64_t total_sample_count_ = 0;
    double total_square_sum_ = 0.0;
    std::uint64_t window_sample_count_ = 0;
    double window_square_sum_ = 0.0;
    std::uint64_t activity_window_count_ = 0;
    std::uint64_t active_window_count_ = 0;
};

struct AudioConfig {
    int schema_version = kAudioConfigSchemaVersion;
    bool enabled = false;
    bool required_in_formal = true;
    std::string endpoint_id;
    std::uint32_t sample_rate_hz = 16'000;
    std::uint16_t channels = 1;
};

struct AudioEndpoint {
    std::string id;
    std::string name;
    bool is_default_communications = false;
};

struct AudioCaptureStatus {
    bool running = false;
    bool reconnecting = false;
    bool failed = false;
    bool header_finalized = false;
    std::string requested_endpoint_id;
    std::string actual_endpoint_id;
    // Schema 2 compatibility alias for actual_endpoint_id.
    std::string endpoint_id;
    std::string endpoint_name;
    std::string error;
    std::string terminal_error;
    std::string last_reconnect_error;
    std::uint64_t frames = 0;
    std::uint64_t captured_frames = 0;
    std::uint64_t gap_frames = 0;
    std::uint64_t requested_duration_us = 0;
    std::uint64_t actual_duration_us = 0;
    double coverage_ratio = 0.0;
    std::uint32_t reconnect_attempts = 0;
    std::uint32_t reconnect_successes = 0;
    std::uint32_t reconnect_failures = 0;
    std::uint64_t reconnect_gap_count = 0;
    std::uint64_t reconnect_gap_duration_us = 0;
    std::uint64_t discontinuities = 0;
    std::uint64_t startup_discontinuities_ignored = 0;
    std::uint64_t timestamp_errors = 0;
    std::uint64_t silent_packets = 0;
    double peak_level = 0.0;
    double recent_peak_level = 0.0;
    std::uint64_t level_updated_tick_ms = 0;
    double overall_rms = 0.0;
    std::uint64_t activity_window_count = 0;
    std::uint64_t active_window_count = 0;
    std::uint64_t active_duration_ms = 0;
    double active_fraction = 0.0;
    bool speech_activity_detected = false;
};

struct AudioCaptureResult : AudioCaptureStatus {
    bool attempted = false;
    bool valid = false;
    std::int64_t first_elapsed_us = -1;
    std::int64_t last_elapsed_us = -1;
};

AudioConfig load_audio_config(const std::filesystem::path& path);
std::string serialize_audio_config(const AudioConfig& config);

class AudioRecorder {
public:
    AudioRecorder();
    ~AudioRecorder();
    AudioRecorder(const AudioRecorder&) = delete;
    AudioRecorder& operator=(const AudioRecorder&) = delete;

    bool start(const AudioConfig& config, const std::filesystem::path& session_directory,
               const SessionClock& clock, std::string* error = nullptr);
    AudioCaptureResult stop();
    AudioCaptureStatus status() const;
    bool running() const;

    static std::vector<AudioEndpoint> enumerate_input_endpoints(std::string* error = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace adaptive
