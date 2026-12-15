#pragma once

#include "AudioCapture.h"
#include "XPlaneMoviePreferences.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace adaptive::manager {

struct SiteIdentifiers {
    std::string site_id;
    std::string station_id;
    std::string hardware_profile_id;
};

struct InstallRequest {
    std::filesystem::path package_root;
    std::filesystem::path xplane_root;
    SiteIdentifiers site;
    std::optional<adaptive::AudioConfig> audio_config;
};

struct AudioEndpointSelection {
    std::optional<std::size_t> index;
    bool preserved_preferred = false;
    bool used_default_communications = false;
};

struct AudioProbeResult {
    bool success = false;
    std::string endpoint_id;
    std::string endpoint_name;
    std::uint64_t frames = 0;
    double peak_level = 0.0;
    double overall_rms = 0.0;
    std::uint64_t activity_window_count = 0;
    std::uint64_t active_window_count = 0;
    std::uint64_t active_duration_ms = 0;
    double active_fraction = 0.0;
    bool speech_activity_detected = false;
    std::string error;
};

struct InstallResult {
    bool success = false;
    std::filesystem::path plugin_path;
    std::filesystem::path collector_root;
    std::vector<std::string> messages;
    std::vector<std::string> warnings;
    std::string error;
};

struct ValidationResult {
    bool passed = false;
    bool telemetry_usable = false;
    bool audio_usable = false;
    bool video_usable = false;
    bool multimodal_usable = false;
    std::string mode;
    std::string profile_id;
    std::uint64_t control_frames = 0;
    std::uint64_t state_frames = 0;
    std::size_t control_vector_length = 0;
    std::size_t state_vector_length = 0;
    std::optional<double> control_median_ms;
    std::optional<double> state_median_ms;
    bool state_validity_mask_present = false;
    std::uint64_t state_valid_values = 0;
    std::uint64_t state_invalid_values = 0;
    std::vector<std::string> invalid_state_channels;
    bool audio_present = false;
    bool audio_required = false;
    bool audio_valid = false;
    std::uint64_t audio_frames = 0;
    std::uint64_t audio_captured_frames = 0;
    std::uint64_t audio_gap_frames = 0;
    std::uint32_t audio_sample_rate_hz = 0;
    std::uint16_t audio_channels = 0;
    std::optional<double> audio_duration_s;
    double audio_coverage_ratio = 0.0;
    double audio_device_coverage_ratio = 0.0;
    double audio_timeline_coverage_ratio = 0.0;
    bool audio_header_finalized = false;
    std::uint32_t audio_reconnect_attempts = 0;
    std::uint32_t audio_reconnect_successes = 0;
    std::uint32_t audio_reconnect_failures = 0;
    std::uint64_t audio_reconnect_gap_count = 0;
    std::uint64_t audio_reconnect_gap_duration_us = 0;
    std::string audio_last_reconnect_error;
    std::string audio_terminal_error;
    std::string audio_endpoint_name;
    bool audio_activity_metrics_present = false;
    double audio_overall_rms = 0.0;
    std::uint64_t audio_activity_window_count = 0;
    std::uint64_t audio_active_window_count = 0;
    std::uint64_t audio_active_duration_ms = 0;
    double audio_active_fraction = 0.0;
    bool audio_speech_activity_detected = false;
    bool video_requested = false;
    bool video_required = false;
    bool video_present = false;
    bool video_valid = false;
    bool video_recovered = false;
    std::uintmax_t video_size_bytes = 0;
    std::uint64_t video_source_duration_us = 0;
    std::uint64_t video_output_duration_us = 0;
    std::string video_status;
    std::string video_filename;
    std::string video_processing_status;
    std::string video_processing_error;
    bool video_content_validated = false;
    std::vector<std::string> warnings;
    std::vector<std::string> failures;
};

bool valid_identifier(const std::string& value);
bool verify_package(const std::filesystem::path& package_root, std::string* error);
bool xplane_is_running();
std::vector<adaptive::AudioEndpoint> enumerate_audio_endpoints(std::string* error = nullptr);
AudioEndpointSelection choose_audio_endpoint(
    const std::vector<adaptive::AudioEndpoint>& endpoints,
    const std::string& preferred_endpoint_id = {});
std::optional<adaptive::AudioConfig> load_installed_audio_config(
    const std::filesystem::path& xplane_root, std::string* error = nullptr);
AudioProbeResult test_audio_endpoint(const std::string& endpoint_id, int duration_seconds = 5);
InstallResult install(const InstallRequest& request);
MoviePreferencesResult restore_installed_movie_preferences(
    const std::filesystem::path& xplane_root);
ValidationResult validate_session(const std::filesystem::path& session_directory);
// Intended for the Manager verification worker. A schema-3 native recording
// with resumable processing is completed here before the session is validated.
ValidationResult validate_session_with_video_recovery(
    const std::filesystem::path& session_directory);

std::optional<SiteIdentifiers> load_site_identifiers(const std::filesystem::path& xplane_root);
std::optional<std::filesystem::path> load_last_xplane_root();
void save_last_xplane_root(const std::filesystem::path& xplane_root);

}  // namespace adaptive::manager
