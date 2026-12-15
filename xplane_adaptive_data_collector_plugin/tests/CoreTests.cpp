#include "AudioCapture.h"
#include "CommandPhase.h"
#include "FfmpegRecorder.h"
#include "Profile.h"
#include "SamplingClock.h"
#include "SessionClock.h"
#include "SessionWriter.h"
#include "Sha256.h"
#include "VideoCapture.h"
#include "VideoConfig.h"
#include "XPlaneVersion.h"

#include <nlohmann/json.hpp>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using json = nlohmann::json;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

std::filesystem::path test_directory() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("adaptive-collector-tests-" + std::to_string(GetCurrentProcessId()));
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    return path;
}

json valid_profile() {
    return {
        {"profile_schema_version", 1},
        {"profile_id", "test-profile-v1"},
        {"display_name", "Test Profile"},
        {"status", "approved"},
        {"aircraft_match", {{"xplane_major", 11}, {"acf_filenames", {"Test.acf"}},
                            {"acf_path_suffixes", json::array()}, {"icao", {"TEST"}}}},
        {"sampling", {{"control_hz", 20}, {"state_hz", 5}, {"max_gap_periods", 3}}},
        {"controls", json::array({
            {{"name", "pitch"}, {"label", "Pitch"}, {"kind", "continuous"},
             {"sources", {{{"path", "sim/test/pitch"}}}},
             {"raw", {{"min", -1.0}, {"max", 1.0}, {"neutral", 0.0}, {"deadband", 0.01}}},
             {"normalization", {{"output_min", -1.0}, {"output_max", 1.0}, {"invert", false}}},
             {"calibration", {{"min_span", 0.5}, {"direction", "increasing"},
                              {"crosstalk_tolerance", 0.2}, {"enforce_crosstalk", false}}}},
            {{"name", "ap_disconnect"}, {"label", "AP Disconnect"}, {"kind", "command_phase"},
             {"sources", {{{"path", "sim/test/ap_disconnect"}}}},
             {"calibration", {{"require_short_press", true}, {"require_hold", true}}}},
        })},
        {"states", json::array({
            {{"name", "airspeed"}, {"label", "Airspeed"}, {"required", true},
             {"sources", {{{"path", "sim/test/airspeed"}}}}},
        })},
    };
}

void write_json(const std::filesystem::path& path, const json& value) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output << value.dump(2) << '\n';
}

void write_test_avi(const std::filesystem::path& path, const std::string& payload = {}) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    const char header[12] = {'R', 'I', 'F', 'F', 4, 0, 0, 0, 'A', 'V', 'I', ' '};
    output.write(header, sizeof(header));
    output.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    if (!output) throw std::runtime_error("test AVI write failed");
}

int run_fake_ffmpeg(int argc, char** argv) {
    char mode_buffer[32]{};
    const DWORD mode_length = GetEnvironmentVariableA(
        "COPILOT_TEST_FFMPEG_MODE", mode_buffer, static_cast<DWORD>(std::size(mode_buffer)));
    const std::string mode = mode_length > 0 && mode_length < std::size(mode_buffer)
                                 ? std::string(mode_buffer, mode_length) : "normal";
    if (mode == "early_exit") return 23;
    if (argc < 2) return 24;
    const auto output_path = std::filesystem::u8path(argv[argc - 1]);
    {
        std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
        output << "fake-fragmented-mp4";
    }
    if (mode == "hang") {
        std::this_thread::sleep_for(std::chrono::seconds(30));
        return 25;
    }
    std::string command;
    std::getline(std::cin, command);
    return command == "q" ? 0 : 26;
}

void install_fake_ffmpeg(const std::filesystem::path& root) {
    wchar_t executable[MAX_PATH]{};
    const DWORD length = GetModuleFileNameW(nullptr, executable, MAX_PATH);
    require(length > 0 && length < MAX_PATH, "cannot locate core test executable");
    std::filesystem::create_directories(root / "tools");
    std::filesystem::copy_file(executable, root / "tools" / "ffmpeg.exe",
                               std::filesystem::copy_options::overwrite_existing);
}

std::optional<adaptive::FfmpegRecorderResult> wait_for_recorder_result(
    adaptive::FfmpegRecorder& recorder, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (auto result = recorder.poll_stop(); result.has_value()) return result;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return std::nullopt;
}

void test_ffmpeg_nonblocking_lifecycle(const std::filesystem::path& root) {
    install_fake_ffmpeg(root);
    std::filesystem::create_directories(root / "sessions");
    adaptive::VideoConfig config;
    config.backend = adaptive::VideoBackend::Ffmpeg;
    config.capture_target = adaptive::VideoCaptureTarget::Desktop;
    config.startup_probe_ms = 1'000;
    config.stop_timeout_ms = 1'000;
    config.minimum_free_space_mb = 256;

    const auto graceful_session = root / "sessions" / "graceful.partial";
    std::filesystem::create_directories(graceful_session);
    adaptive::FfmpegRecorder recorder;
    std::string error;
    const bool started = recorder.start(config, root, graceful_session, 0, &error);
    require(started, "fake FFmpeg did not start: " + error);
    const auto starting = recorder.status();
    require(starting.running && starting.starting && !starting.startup_confirmed,
            "FFmpeg did not expose its pending startup state");
    std::this_thread::sleep_for(std::chrono::milliseconds(1'100));
    const auto confirmed = recorder.status();
    require(confirmed.running && !confirmed.starting && confirmed.startup_confirmed,
            "FFmpeg startup was not confirmed by polling");

    require(recorder.request_stop(&error), "FFmpeg stop request failed: " + error);
    require(recorder.status().stop_requested, "FFmpeg stop request did not enter the pending state");
    const auto stopped = wait_for_recorder_result(recorder, std::chrono::seconds(3));
    require(stopped.has_value() && stopped->valid && stopped->graceful_stop &&
                !stopped->forced_termination && stopped->exit_code == std::uint32_t{0} &&
                std::filesystem::is_regular_file(graceful_session / adaptive::kVideoFilename),
            "FFmpeg graceful stop did not publish a valid MP4");

    const auto failed_session = root / "sessions" / "early-exit.partial";
    std::filesystem::create_directories(failed_session);
    SetEnvironmentVariableW(L"COPILOT_TEST_FFMPEG_MODE", L"early_exit");
    adaptive::FfmpegRecorder failed_recorder;
    require(failed_recorder.start(config, root, failed_session, 0, &error),
            "early-exit fake FFmpeg could not be created");
    SetEnvironmentVariableW(L"COPILOT_TEST_FFMPEG_MODE", nullptr);
    const auto exit_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!failed_recorder.status().failed && std::chrono::steady_clock::now() < exit_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    require(failed_recorder.status().failed, "early FFmpeg exit was not detected by polling");
    require(failed_recorder.request_stop(&error), "failed recorder result could not be requested");
    const auto failed = wait_for_recorder_result(failed_recorder, std::chrono::seconds(1));
    require(failed.has_value() && !failed->valid && failed->failed &&
                failed->exit_code == std::uint32_t{23},
            "early FFmpeg exit produced an incorrect terminal result");

    const auto hanging_session = root / "sessions" / "hanging.partial";
    std::filesystem::create_directories(hanging_session);
    SetEnvironmentVariableW(L"COPILOT_TEST_FFMPEG_MODE", L"hang");
    adaptive::FfmpegRecorder hanging_recorder;
    require(hanging_recorder.start(config, root, hanging_session, 0, &error),
            "hanging fake FFmpeg could not be created");
    SetEnvironmentVariableW(L"COPILOT_TEST_FFMPEG_MODE", nullptr);
    const auto terminated = hanging_recorder.terminate_now("test lifecycle shutdown");
    require(terminated.finished && terminated.failed && terminated.forced_termination && !terminated.valid,
            "immediate FFmpeg termination reported an incorrect terminal state");
}

void test_video_config(const std::filesystem::path& root) {
    const auto minimal_path = root / "video-minimal.json";
    write_json(minimal_path, {{"schema_version", 1}});
    const auto defaults = adaptive::load_video_config(minimal_path);
    require(defaults.backend == adaptive::VideoBackend::XPlaneAvi &&
                defaults.capture_target == adaptive::VideoCaptureTarget::XPlaneWindow &&
                defaults.encoder == adaptive::VideoEncoder::Libx264 &&
                defaults.frame_rate_hz == 10 && defaults.max_width_px == 960 &&
                defaults.bitrate_kbps == 800,
            "video config defaults are wrong");
    require(adaptive::estimated_video_bytes(defaults, 3'600) == 360'000'000ULL,
            "video bitrate estimate is wrong");

    auto legacy = defaults;
    legacy.backend = adaptive::VideoBackend::XPlaneAvi;
    const auto legacy_path = root / "video-legacy.json";
    std::ofstream(legacy_path, std::ios::binary | std::ios::trunc)
        << adaptive::serialize_video_config(legacy);
    require(adaptive::load_video_config(legacy_path).backend == adaptive::VideoBackend::XPlaneAvi,
            "legacy video backend did not round-trip");

    const auto invalid_backend_path = root / "video-invalid-backend.json";
    write_json(invalid_backend_path, {{"schema_version", 1}, {"backend", "shell"}});
    bool invalid_backend_rejected = false;
    try {
        (void)adaptive::load_video_config(invalid_backend_path);
    } catch (const std::exception&) {
        invalid_backend_rejected = true;
    }
    require(invalid_backend_rejected, "unknown video backend was accepted");

    const auto overflowing_number_path = root / "video-overflow.json";
    write_json(overflowing_number_path,
               {{"schema_version", 1}, {"frame_rate_hz", (std::numeric_limits<std::uint64_t>::max)()}});
    bool overflowing_number_rejected = false;
    try {
        (void)adaptive::load_video_config(overflowing_number_path);
    } catch (const std::exception&) {
        overflowing_number_rejected = true;
    }
    require(overflowing_number_rejected, "overflowing video integer was accepted");

    auto unsafe_path = defaults;
    unsafe_path.ffmpeg_relative_path = "../ffmpeg.exe";
    bool unsafe_path_rejected = false;
    try {
        adaptive::validate_video_config(unsafe_path);
    } catch (const std::exception&) {
        unsafe_path_rejected = true;
    }
    require(unsafe_path_rejected, "escaping FFmpeg path was accepted");

    auto invalid_enum = defaults;
    invalid_enum.backend = static_cast<adaptive::VideoBackend>(999);
    bool invalid_enum_rejected = false;
    try {
        adaptive::validate_video_config(invalid_enum);
    } catch (const std::exception&) {
        invalid_enum_rejected = true;
    }
    require(invalid_enum_rejected, "invalid programmatic video enum was accepted");

    auto unsupported_native_profile = defaults;
    unsupported_native_profile.max_width_px = 1'280;
    bool unsupported_native_profile_rejected = false;
    try {
        adaptive::validate_video_config(unsupported_native_profile);
    } catch (const std::exception&) {
        unsupported_native_profile_rejected = true;
    }
    require(unsupported_native_profile_rejected,
            "xplane_avi accepted output settings that its fixed transcoder cannot honor");

    auto custom_ffmpeg_profile = defaults;
    custom_ffmpeg_profile.backend = adaptive::VideoBackend::Ffmpeg;
    custom_ffmpeg_profile.capture_target = adaptive::VideoCaptureTarget::Desktop;
    custom_ffmpeg_profile.encoder = adaptive::VideoEncoder::MediaFoundationH264;
    custom_ffmpeg_profile.frame_rate_hz = 15;
    custom_ffmpeg_profile.max_width_px = 1'280;
    custom_ffmpeg_profile.bitrate_kbps = 1'500;
    adaptive::validate_video_config(custom_ffmpeg_profile);

    adaptive::FfmpegRecorder recorder;
    std::string recorder_error;
    require(!recorder.start(legacy, root, root, 0, &recorder_error) &&
                recorder_error.find("requires the ffmpeg") != std::string::npos,
            "FFmpeg recorder accepted the legacy X-Plane backend");

    std::filesystem::create_directories(root / "tools");
    std::filesystem::create_directories(root / "sessions");
    const auto outside_session = root / "outside-session.partial";
    std::filesystem::create_directories(outside_session);
    std::ofstream(root / "tools" / "ffmpeg.exe", std::ios::binary) << "not an executable";
    auto desktop = defaults;
    desktop.backend = adaptive::VideoBackend::Ffmpeg;
    desktop.capture_target = adaptive::VideoCaptureTarget::Desktop;
    adaptive::FfmpegRecorder contained_recorder;
    std::string containment_error;
    require(!contained_recorder.start(desktop, root, outside_session, 0, &containment_error) &&
                containment_error.find("outside the collector sessions") != std::string::npos,
            "FFmpeg recorder accepted an output directory outside collector sessions");
}

void test_sha256() {
    require(adaptive::sha256_text("abc") ==
                "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD",
            "SHA256 known vector failed");
}

void test_xplane_version_decode() {
    const auto xp1155 = adaptive::decode_xplane_version(11550);
    require(xp1155.major == 11 && xp1155.minor == 55,
            "X-Plane 11.55 version was decoded incorrectly");
    const auto xp1155_revision = adaptive::decode_xplane_version(11551);
    require(xp1155_revision.major == 11 && xp1155_revision.minor == 55,
            "the lower-order version digit changed the minor version");
    const auto xp1100 = adaptive::decode_xplane_version(11000);
    require(xp1100.major == 11 && xp1100.minor == 0,
            "X-Plane 11.00 version was decoded incorrectly");
    const auto xp940 = adaptive::decode_xplane_version(9400);
    require(xp940.major == 9 && xp940.minor == 40,
            "X-Plane 9.40 version was decoded incorrectly");
    const auto legacy606 = adaptive::decode_xplane_version(606);
    require(legacy606.major == 6 && legacy606.minor == 6,
            "legacy X-Plane 6.06 version was decoded incorrectly");
    const auto invalid = adaptive::decode_xplane_version(0);
    require(invalid.major == 0 && invalid.minor == 0,
            "invalid X-Plane version did not fail closed");
    const auto negative = adaptive::decode_xplane_version(-1);
    require(negative.major == 0 && negative.minor == 0,
            "negative X-Plane version did not fail closed");
}

void test_command_tracker() {
    adaptive::CommandPhaseTracker tracker;
    tracker.observe(adaptive::CommandInputPhase::Begin);
    tracker.observe(adaptive::CommandInputPhase::End);
    auto tick = tracker.consume_tick();
    require(tick.code == 4 && tick.overflow_count == 0, "command once was not encoded as 4");

    tracker.observe(adaptive::CommandInputPhase::Begin);
    tick = tracker.consume_tick();
    require(tick.code == 1, "command begin was not encoded as 1");
    tick = tracker.consume_tick();
    require(tick.code == 2, "held command was not encoded as 2");
    tracker.observe(adaptive::CommandInputPhase::End);
    tick = tracker.consume_tick();
    require(tick.code == 3 && !tracker.active(), "command end was not encoded as 3");

    tracker.observe(adaptive::CommandInputPhase::Begin);
    tracker.observe(adaptive::CommandInputPhase::End);
    tracker.observe(adaptive::CommandInputPhase::Begin);
    tracker.observe(adaptive::CommandInputPhase::End);
    tick = tracker.consume_tick();
    require(tick.overflow_count > 0, "multiple command cycles in one tick were not rejected");
}

void test_sampling_deadline() {
    require(adaptive::advance_sampling_deadline(0, 20'000, 200'000) == 200'000,
            "initial state deadline drifted from the session time grid");
    require(adaptive::advance_sampling_deadline(200'000, 237'000, 200'000) == 400'000,
            "late callback accumulated delay into the next state deadline");
    require(adaptive::advance_sampling_deadline(400'000, 650'000, 200'000) == 800'000,
            "missed state deadlines were backfilled instead of skipped");
    require(adaptive::advance_sampling_deadline(50'000, 59'493, 50'000) == 100'000,
            "control deadline did not preserve the absolute sampling grid");

    const auto observed_session = adaptive::assess_sampling_gaps(1, 1674, 178'708, 1'000'000, 0.01, 3);
    require(!observed_session.excessive && observed_session.fraction < 0.001,
            "an isolated real-world callback gap was classified as excessive");
    require(adaptive::assess_sampling_gaps(3, 100, 180'000, 1'000'000, 0.01, 3).excessive,
            "repeated sampling gaps were not classified as excessive");
    const auto isolated_long_gap =
        adaptive::assess_sampling_gaps(1, 1000, 1'200'000, 1'000'000, 0.01, 3);
    require(!isolated_long_gap.excessive && isolated_long_gap.long_gap_observed,
            "a single long sampling stall was not retained as an isolated diagnostic");
}

void test_audio_config_and_clock(const std::filesystem::path& root) {
    const auto config_path = root / "audio.json";
    write_json(config_path, {
        {"schema_version", 1}, {"enabled", true}, {"required_in_formal", true},
        {"endpoint_id", "test-endpoint"}, {"sample_rate_hz", 16000}, {"channels", 1},
    });
    const auto config = adaptive::load_audio_config(config_path);
    require(config.enabled && config.required_in_formal && config.endpoint_id == "test-endpoint",
            "audio configuration was not parsed");
    require(adaptive::serialize_audio_config(config).find("test-endpoint") != std::string::npos,
            "audio configuration was not serialized");
    require(!adaptive::audio_signal_detected(1.0 / 32768.0),
            "one-LSB virtual-device noise was accepted as a meaningful signal");
    require(adaptive::audio_signal_detected(0.01),
            "a normal microphone signal was rejected");
    require(adaptive::kAudioReconnectBackoffMs.size() == 5 &&
                adaptive::kAudioReconnectBackoffMs[0] == 500 &&
                adaptive::kAudioReconnectBackoffMs[1] == 1'000 &&
                adaptive::kAudioReconnectBackoffMs[2] == 2'000 &&
                adaptive::kAudioReconnectBackoffMs[3] == 4'000 &&
                adaptive::kAudioReconnectBackoffMs[4] == 8'000,
            "audio reconnect backoff policy changed unexpectedly");
    require(adaptive::audio_frames_for_duration_us(500'000, 16'000) == 8'000 &&
                adaptive::audio_frames_for_duration_us(500'031, 16'000) == 8'000 &&
                adaptive::audio_frames_for_duration_us(500'032, 16'000) == 8'001 &&
                adaptive::audio_frames_for_duration_us(-1, 16'000) == 0,
            "QPC gap duration was not converted to the nearest PCM frame");
    require(adaptive::audio_duration_us_for_frames(8'000, 16'000) == 500'000,
            "PCM frames were not converted back to duration");
    require(std::abs(adaptive::audio_capture_coverage_ratio(
                         8'000, 1'000'000, 16'000) -
                     0.5) < 1e-12 &&
                adaptive::audio_capture_coverage_ratio(
                    20'000, 1'000'000, 16'000) == 1.0 &&
                adaptive::audio_capture_coverage_ratio(0, 0, 16'000) == 0.0,
            "audio capture coverage ratio is incorrect");

    constexpr std::uint32_t activity_test_rate_hz = 1'000;
    constexpr std::size_t window_samples =
        activity_test_rate_hz * adaptive::kAudioActivityWindowMs / 1'000U;
    std::vector<std::int16_t> samples(window_samples * 50, 0);
    std::fill(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(window_samples * 20),
              static_cast<std::int16_t>(2'000));
    adaptive::AudioActivityAccumulator activity(activity_test_rate_hz, 1);
    activity.observe_pcm16(samples.data(), 7);
    activity.observe_pcm16(samples.data() + 7, samples.size() - 7);
    const auto sustained = activity.metrics();
    require(sustained.activity_window_count == 50 && sustained.active_window_count == 20 &&
                sustained.active_duration_ms == 400 && sustained.active_fraction == 0.4 &&
                sustained.speech_activity_detected && sustained.overall_rms > 0.0,
            "sustained activity metrics were not accumulated across packet boundaries");

    adaptive::AudioActivityAccumulator transient(activity_test_rate_hz, 1);
    transient.observe_pcm16(samples.data(), window_samples * 10);
    transient.observe_pcm16(nullptr, window_samples * 40);
    const auto short_activity = transient.metrics();
    require(short_activity.active_duration_ms == 200 && !short_activity.speech_activity_detected,
            "a short high-level transient was accepted as sustained speech activity");

    adaptive::AudioActivityAccumulator quiet(activity_test_rate_hz, 1);
    std::vector<std::int16_t> sub_threshold(window_samples * 50, 50);
    quiet.observe_pcm16(sub_threshold.data(), sub_threshold.size());
    const auto quiet_metrics = quiet.metrics();
    require(quiet_metrics.activity_window_count == 50 && quiet_metrics.active_window_count == 0 &&
                !quiet_metrics.speech_activity_detected,
            "sub-threshold background noise was accepted as sustained speech activity");

    auto invalid = json::parse(adaptive::serialize_audio_config(config));
    invalid["sample_rate_hz"] = 48000;
    write_json(root / "invalid-audio.json", invalid);
    bool rejected = false;
    try { (void)adaptive::load_audio_config(root / "invalid-audio.json"); }
    catch (const std::exception&) { rejected = true; }
    require(rejected, "unsupported audio format was accepted");

    invalid = json::parse(adaptive::serialize_audio_config(config));
    invalid["endpoint_id"] = "[1]";
    write_json(root / "index-audio.json", invalid);
    rejected = false;
    try { (void)adaptive::load_audio_config(root / "index-audio.json"); }
    catch (const std::exception&) { rejected = true; }
    require(rejected, "a transient endpoint list index was accepted as a stable endpoint ID");

    adaptive::SessionClock clock;
    clock.start();
    const auto origin = clock.from_qpc_100ns(clock.qpc_origin_100ns());
    const auto one_millisecond = clock.from_qpc_100ns(clock.qpc_origin_100ns() + 10'000);
    require(origin.elapsed_us == 0 && origin.epoch_ms == clock.epoch_origin_ms(),
            "session clock origin is inconsistent");
    require(one_millisecond.elapsed_us == 1'000 &&
            one_millisecond.epoch_ms == clock.epoch_origin_ms() + 1,
            "WASAPI QPC timestamp conversion is inconsistent");
    require(clock.now().elapsed_us >= 0, "session clock moved before its origin");
}

void test_audio_start_failure_finalizes_artifacts(const std::filesystem::path& root) {
    const auto session = root / "audio-start-failure";
    std::filesystem::create_directories(session);
    adaptive::AudioConfig config;
    config.enabled = true;
    config.endpoint_id = "{00000000-0000-0000-0000-000000000000}";
    adaptive::SessionClock clock;
    clock.start();
    adaptive::AudioRecorder recorder;
    std::string error;
    require(!recorder.start(config, session, clock, &error) && !error.empty(),
            "a nonexistent audio endpoint unexpectedly started");
    const auto result = recorder.stop();
    require(result.attempted && result.failed && result.header_finalized && !result.valid,
            "audio startup failure did not publish a finalized invalid result");
    require(result.requested_endpoint_id == config.endpoint_id &&
                result.actual_endpoint_id.empty() && result.endpoint_id.empty(),
            "audio startup failure did not distinguish the requested endpoint from an actual device");
    require(std::filesystem::file_size(session / "audio.wav") == 44,
            "audio startup failure did not retain a finalized empty WAV");
    require(std::filesystem::is_regular_file(session / "audio_timing.jsonl") &&
                std::filesystem::file_size(session / "audio_timing.jsonl") == 0,
            "audio startup failure did not retain an empty timing file");
    std::ifstream manifest_input(session / "audio_manifest.json", std::ios::binary);
    json manifest;
    manifest_input >> manifest;
    require(manifest.at("schema_version") == adaptive::kAudioManifestSchemaVersion &&
                manifest.at("attempted").get<bool>() &&
                manifest.at("failed").get<bool>() &&
                manifest.at("header_finalized").get<bool>() &&
                !manifest.at("capture_valid").get<bool>() &&
                manifest.at("requested_endpoint_id").get<std::string>() == config.endpoint_id &&
                manifest.at("actual_endpoint_id").get<std::string>().empty() &&
                manifest.at("endpoint_id").get<std::string>().empty(),
            "audio startup failure manifest is incomplete");
}

void test_video_capture_helpers(const std::filesystem::path& root) {
    require(!adaptive::should_block_external_video_toggle(false, false, false, false, true) &&
                !adaptive::should_block_external_video_toggle(false, false, true, false, true) &&
                !adaptive::should_block_external_video_toggle(false, false, true, true, false) &&
                !adaptive::should_block_external_video_toggle(false, true, true, true, true) &&
                !adaptive::should_block_external_video_toggle(true, false, true, true, true) &&
                adaptive::should_block_external_video_toggle(false, false, true, true, true),
            "native video command ownership predicate is incorrect");
    const auto output = root / "video-output";
    std::filesystem::create_directories(output);
    const auto overwritten = output / "X-Plane Screen Recording.avi";
    write_test_avi(overwritten);
    const auto baseline = adaptive::snapshot_video_directory(output);
    require(baseline.files.size() == 1, "video baseline did not find the existing AVI");

    write_test_avi(overwritten, "new recording payload");
    auto current = adaptive::snapshot_video_directory(output);
    auto candidates = adaptive::new_video_candidates(baseline, current);
    require(candidates.size() == 1 && candidates.front().path == overwritten,
            "an in-place overwritten X-Plane recording was not detected");
    require(adaptive::detect_video_container(overwritten) == std::optional<std::string>("avi"),
            "AVI container signature was not detected");

    const auto updated_baseline = current;
    const auto first = output / "first-new.avi";
    const auto second = output / "second-new.avi";
    write_test_avi(first, "one");
    write_test_avi(second, "two");
    current = adaptive::snapshot_video_directory(output);
    candidates = adaptive::new_video_candidates(updated_baseline, current);
    require(candidates.size() == 2, "ambiguous new video candidates were not preserved");

    const HANDLE lock = CreateFileW(first.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    require(lock != INVALID_HANDLE_VALUE, "test video could not be locked");
    require(adaptive::probe_exclusive_read(first).status == adaptive::ExclusiveFileStatus::Busy,
            "an open recording file was not reported as busy");
    CloseHandle(lock);
    require(adaptive::probe_exclusive_read(first).status == adaptive::ExclusiveFileStatus::Ready,
            "a closed recording file was not reported as ready");
    const auto moved = root / "screen_recording.avi";
    std::string error;
    require(adaptive::move_video_file(first, moved, &error), "video move failed: " + error);
    require(std::filesystem::is_regular_file(moved) && !std::filesystem::exists(first),
            "video move did not preserve exactly one destination file");
}

void test_profile(const std::filesystem::path& root) {
    const auto path = root / "profile.json";
    write_json(path, valid_profile());
    const auto profile = adaptive::load_profile(path);
    require(profile.profile_id == "test-profile-v1", "profile id was not parsed");
    require(profile.controls.size() == 2 && profile.states.size() == 1, "profile channel counts are wrong");
    require(profile.controls[1].kind == adaptive::ChannelKind::CommandPhase, "command kind was not parsed");

    auto high_rate = valid_profile();
    high_rate["sampling"]["control_hz"] = 20;
    high_rate["sampling"]["state_hz"] = 20;
    write_json(root / "high-rate.json", high_rate);
    require(adaptive::load_profile(root / "high-rate.json").sampling.state_hz == 20,
            "state sampling could not be aligned with the 20 Hz control stream");

    auto invalid_rate = valid_profile();
    invalid_rate["sampling"]["control_hz"] = 50;
    invalid_rate["sampling"]["state_hz"] = 51;
    write_json(root / "invalid-rate.json", invalid_rate);
    bool rejected_rate = false;
    try { (void)adaptive::load_profile(root / "invalid-rate.json"); }
    catch (const std::exception&) { rejected_rate = true; }
    require(rejected_rate, "state sampling above the supported 50 Hz ceiling was accepted");

    adaptive::AircraftIdentity aircraft;
    aircraft.xplane_major = 11;
    aircraft.acf_filename = "test.acf";
    aircraft.icao = "test";
    require(adaptive::profile_matches_aircraft(profile, aircraft), "case-insensitive aircraft match failed");

    auto invalid = valid_profile();
    invalid["controls"][0]["typo"] = true;
    write_json(root / "invalid.json", invalid);
    bool rejected = false;
    try { (void)adaptive::load_profile(root / "invalid.json"); }
    catch (const std::exception&) { rejected = true; }
    require(rejected, "unknown profile field was accepted");

    std::vector<std::string> errors;
    const auto shipped = adaptive::load_profiles(std::filesystem::u8path(ADAPTIVE_SOURCE_DIR) / "profiles", &errors);
    require(errors.empty(), errors.empty() ? "" : "shipped Profile failed validation: " + errors.front());
    require(shipped.size() == 2, "expected two shipped Profiles");
    require(std::count_if(shipped.begin(), shipped.end(), [](const adaptive::Profile& item) { return item.approved(); }) == 1,
            "exactly one shipped Profile must be approved");

    const auto find_profile = [&](const std::string& profile_id) -> const adaptive::Profile* {
        const auto found = std::find_if(shipped.begin(), shipped.end(), [&](const adaptive::Profile& item) {
            return item.profile_id == profile_id;
        });
        return found == shipped.end() ? nullptr : &*found;
    };
    const auto* generic_survey = find_profile("xp11-generic-survey-v1");
    require(generic_survey != nullptr, "generic survey Profile is missing");
    require(generic_survey->status == "draft", "generic survey Profile must remain draft-only");
    require(generic_survey->sampling.control_hz == 20 && generic_survey->sampling.state_hz == 10,
            "generic survey must sample controls at 20 Hz and broad state at 10 Hz");
    require(generic_survey->controls.size() == 20 && generic_survey->states.size() == 100,
            "generic survey channel contract must retain the reviewed 20/100 survey shape");
    const auto generic_source = json::parse(generic_survey->source_text);
    const json generic_contract = {
        {"aircraft_match", generic_source.at("aircraft_match")},
        {"sampling", generic_source.at("sampling")},
        {"controls", generic_source.at("controls")},
        {"states", generic_source.at("states")},
    };
    const auto generic_contract_sha256 = adaptive::sha256_text(generic_contract.dump());
    require(generic_contract_sha256 == "A4D98834E456DDBA462BE7616D6329A7B94D05B3BC5AFD1B059A9DED70EE9DD8",
            "reviewed generic survey v1 schema changed unexpectedly (actual " +
                generic_contract_sha256 + ")");

    const auto* default_c172 = find_profile("xp11-default-c172sp-v1");
    require(default_c172 != nullptr, "default C172SP Profile is missing");
    require(default_c172->sampling.state_hz == 20,
            "approved C172SP Profile must retain its 20 Hz state sampling rate");

    adaptive::AircraftIdentity rep_c172;
    rep_c172.xplane_major = 11;
    rep_c172.acf_filename = "Cessna_172SP_G1000.acf";
    rep_c172.acf_relative_path =
        "Aircraft/Laminar Research/REP C-172S/Cessna_172SP_G1000.acf";
    rep_c172.icao = "C172";
    require(adaptive::matching_approved_profiles(shipped, rep_c172).empty(),
            "REP C172 unexpectedly matched the stock C172 Profile");
    const auto rep_selection = adaptive::automatic_profile_index(shipped, rep_c172);
    require(rep_selection.has_value() &&
                shipped[*rep_selection].profile_id == adaptive::kGenericSurveyProfileId,
            "unmatched REP C172 did not fall back to Generic Survey");

    adaptive::AircraftIdentity stock_c172;
    stock_c172.xplane_major = 11;
    stock_c172.acf_filename = "Cessna_172SP.acf";
    stock_c172.acf_relative_path =
        "Aircraft/Laminar Research/Cessna 172SP/Cessna_172SP.acf";
    stock_c172.icao = "C172";
    const auto stock_selection = adaptive::automatic_profile_index(shipped, stock_c172);
    require(stock_selection.has_value() &&
                shipped[*stock_selection].profile_id == "xp11-default-c172sp-v1",
            "unique approved C172 Profile was not preferred over Generic Survey");

    auto without_generic = shipped;
    without_generic.erase(
        std::remove_if(without_generic.begin(), without_generic.end(),
                       [](const adaptive::Profile& item) {
                           return item.profile_id == adaptive::kGenericSurveyProfileId;
                       }),
        without_generic.end());
    require(!adaptive::automatic_profile_index(without_generic, rep_c172).has_value(),
            "an arbitrary Profile was selected when Generic Survey was missing");

    auto xp12_rep = rep_c172;
    xp12_rep.xplane_major = 12;
    require(!adaptive::automatic_profile_index(shipped, xp12_rep).has_value(),
            "XP11 Generic Survey was selected for an incompatible X-Plane major version");

    for (const auto& item : shipped) {
        const auto has_state = [&](const std::string& name) {
            return std::any_of(item.states.begin(), item.states.end(), [&](const adaptive::StateDefinition& state) {
                return state.name == name;
            });
        };
        require(has_state("roll_rate_deg_s") && has_state("pitch_rate_deg_s") &&
                    has_state("yaw_rate_deg_s") && has_state("angle_of_attack_deg") &&
                    has_state("sideslip_deg"),
                "shipped Profile is missing closed-loop dynamic state");
        require(has_state("ground_speed_mps") && !has_state("ground_speed_kts"),
                "shipped Profile must expose standard XP11 ground speed in meters per second");
        require(!has_state("wind_direction_deg"),
                "shipped Profile must not expose wind reference frame with an ambiguous name");
        if (has_state("wind_speed_kts")) {
            require(has_state("wind_direction_deg_mag"),
                    "wind speed must be paired with explicitly magnetic wind direction");
        }
        require(has_state("nav1_lateral_deviation_dots") && has_state("nav1_vertical_deviation_dots") &&
                    has_state("adf1_bearing_deg_mag") && has_state("gps1_lateral_deviation_dots"),
                "shipped Profile is missing navigation-instrument state");
        for (const auto& state : item.states) {
            if (state.name == "ground_speed_mps") {
                require(state.sources.size() == 1 &&
                            state.sources[0].path == "sim/flightmodel2/position/groundspeed",
                        "ground speed must use the standard XP11 meters-per-second DataRef");
            }
            if (state.name == "wind_direction_deg_mag") {
                require(state.sources.size() == 1 &&
                            state.sources[0].path ==
                                "sim/cockpit2/gauges/indicators/wind_heading_deg_mag",
                        "magnetic wind direction must use the matching XP11 cockpit2 DataRef");
            }
            if (state.name == "nav1_dme_distance_nm" || state.name == "nav2_dme_distance_nm" ||
                state.name == "gps1_distance_nm") {
                require(state.sources.size() == 2,
                        "distance channel should contain modern and XP11 legacy sources");
                require(state.sources[0].path.find("_dme_distance_nm") != std::string::npos,
                        "distance channel should prefer the cockpit2 nautical-mile source");
                require(state.sources[1].path.find("_dme_dist_m") != std::string::npos,
                        "distance channel should retain the XP11 legacy nautical-mile source");
            }
        }
    }
}

void test_session_writer(const std::filesystem::path& root) {
    adaptive::SessionWriter writer;
    adaptive::AudioConfig audio_config;
    audio_config.enabled = true;
    const auto audio_snapshot = adaptive::serialize_audio_config(audio_config);
    const std::string video_snapshot = "{\"schema_version\":1,\"backend\":\"ffmpeg\"}\n";
    writer.start({root, "formal", {{"schema_version", 1}}, valid_profile().dump(), "{\"passed\":true}\n",
                  {{"training_subject_id", "test"}}, audio_snapshot, video_snapshot});
    {
        std::ofstream(writer.partial_directory() / "audio.wav", std::ios::binary) << "wav";
        std::ofstream(writer.partial_directory() / "audio_timing.jsonl", std::ios::binary) << "{}\n";
        std::ofstream(writer.partial_directory() / "audio_manifest.json", std::ios::binary) << "{}\n";
        std::ofstream(writer.partial_directory() / "video_manifest.json", std::ios::binary) << "{}\n";
        write_test_avi(writer.partial_directory() / "screen_recording.avi", "large media sentinel");
    }
    require(writer.write_controls(0, 1000, 0, {0.1, 4.0}), "control frame write failed");
    require(writer.write_states(1, 1000, 0, {55.0}), "state frame write failed");
    require(writer.write_mark({{"kind", "session_start"}, {"t_ms", 1000}}), "start mark write failed");
    require(writer.write_mark({{"kind", "sampling_end"}, {"t_ms", 1900}}), "sampling_end mark write failed");
    require(writer.write_mark({{"kind", "video_stop_requested"}, {"t_ms", 1901}}),
            "video stop mark write failed");
    require(writer.write_mark({{"kind", "session_end"}, {"t_ms", 2000}}), "final mark write failed");
    const auto final_path = writer.finish({{"collection_valid", true}, {"formal_training_candidate", true}});
    require(std::filesystem::exists(final_path / "checksums.sha256"), "session checksums were not created");
    std::ifstream checksum_input(final_path / "checksums.sha256", std::ios::binary);
    const std::string checksums((std::istreambuf_iterator<char>(checksum_input)),
                                std::istreambuf_iterator<char>());
    require(checksums.find("audio_config_snapshot.json") != std::string::npos &&
            checksums.find("video_config_snapshot.json") != std::string::npos &&
            checksums.find("audio.wav") != std::string::npos &&
            checksums.find("audio_timing.jsonl") != std::string::npos &&
            checksums.find("audio_manifest.json") != std::string::npos &&
            checksums.find("video_manifest.json") != std::string::npos,
            "small metadata artifacts were not covered by session checksums");
    require(checksums.find("screen_recording.avi") == std::string::npos,
            "large X-Plane video was unexpectedly hashed on the simulator path");
    std::ifstream marks_input(final_path / "instructor_marks.jsonl", std::ios::binary);
    std::string mark_line;
    std::string final_kind;
    std::size_t session_end_count = 0;
    while (std::getline(marks_input, mark_line)) {
        if (mark_line.empty()) continue;
        final_kind = json::parse(mark_line).value("kind", "");
        if (final_kind == "session_end") ++session_end_count;
    }
    require(session_end_count == 1 && final_kind == "session_end",
            "completed marks must contain one final session_end");
    require(!std::filesystem::exists(final_path.string() + ".partial"), "completed session remained partial");

    adaptive::SessionWriter masked;
    masked.start({root, "survey", {{"schema_version", 1}}, valid_profile().dump(),
                  "{\"not_required\":true}\n", json::object()});
    require(masked.write_states(0, 1000, 0, {55.0, 0.0}, {true, false}),
            "masked state frame write failed");
    const auto masked_path = masked.finish({{"collection_valid", true},
                                            {"formal_training_candidate", false}});
    std::ifstream masked_input(masked_path / "states.jsonl", std::ios::binary);
    std::string masked_line;
    std::getline(masked_input, masked_line);
    const auto masked_record = json::parse(masked_line);
    require(masked_record.at("x") == json::array({55.0, 0.0}) &&
                masked_record.at("valid") == json::array({true, false}),
            "state validity mask was not serialized beside the state vector");

    adaptive::SessionWriter invalid_mask;
    invalid_mask.start({root, "survey", {{"schema_version", 1}}, valid_profile().dump(),
                        "{\"not_required\":true}\n", json::object()});
    require(!invalid_mask.write_states(0, 1000, 0, {55.0, 0.0}, {true}),
            "state validity mask with the wrong length was accepted");
    require(invalid_mask.failed(), "invalid state mask did not fail the writer");
    const auto failed_partial = invalid_mask.partial_directory();
    const auto failed_final = invalid_mask.final_directory();
    const auto failed_path = invalid_mask.finish({
        {"complete", true},
        {"collection_valid", true},
        {"formal_training_candidate", true},
    });
    require(failed_path == failed_partial && failed_path.extension() == ".partial",
            "failed writer did not preserve the partial session directory");
    require(!std::filesystem::exists(failed_final),
            "failed writer published a completed session directory");
    json failed_manifest;
    std::ifstream failed_manifest_input(failed_path / "manifest.json", std::ios::binary);
    failed_manifest_input >> failed_manifest;
    require(!failed_manifest.value("complete", true),
            "failed writer marked the manifest complete");
    json failed_summary;
    std::ifstream failed_summary_input(failed_path / "session_summary.json", std::ios::binary);
    failed_summary_input >> failed_summary;
    require(!failed_summary.value("complete", true) &&
                failed_summary.value("writer_failed", false) &&
                !failed_summary.value("collection_valid", true) &&
                !failed_summary.value("formal_training_candidate", true) &&
                !failed_summary.value("writer_failure_reason", std::string{}).empty(),
            "failed writer published successful summary semantics");
    require(std::filesystem::is_regular_file(failed_path / "checksums.sha256"),
            "failed writer did not checksum the retained partial artifacts");

    adaptive::SessionWriter aborted;
    aborted.start({root, "survey", {{"schema_version", 1}}, valid_profile().dump(), "{\"not_required\":true}\n",
                   json::object()});
    const auto partial = aborted.partial_directory();
    aborted.abort("test_abort");
    require(std::filesystem::exists(partial / "ABORTED.txt"), "aborted session marker is missing");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "-hide_banner") return run_fake_ffmpeg(argc, argv);
    try {
        const auto root = test_directory();
        if (argc > 1 && std::string(argv[1]) == "--audio-only") {
            test_audio_config_and_clock(root);
            std::filesystem::remove_all(root);
            std::cout << "adaptive collector audio core tests passed\n";
            return 0;
        }
        test_sha256();
        test_xplane_version_decode();
        test_command_tracker();
        test_sampling_deadline();
        test_audio_config_and_clock(root);
        test_audio_start_failure_finalizes_artifacts(root);
        test_video_config(root);
        test_ffmpeg_nonblocking_lifecycle(root / "ffmpeg-runtime");
        test_video_capture_helpers(root);
        test_profile(root);
        test_session_writer(root / "sessions-root");
        std::filesystem::remove_all(root);
        std::cout << "adaptive collector core tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "adaptive collector core tests failed: " << error.what() << '\n';
        return 1;
    }
}
