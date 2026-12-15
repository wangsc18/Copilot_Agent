#include "ManagerCore.h"
#include "Sha256.h"
#include "VideoConfig.h"
#include "VideoTranscoder.h"

#include <nlohmann/json.hpp>
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

bool has_failure(const adaptive::manager::ValidationResult& result, const std::string& text) {
    return std::any_of(result.failures.begin(), result.failures.end(), [&](const std::string& failure) {
        return failure.find(text) != std::string::npos;
    });
}

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output << text;
    if (!output) throw std::runtime_error("test file write failed");
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::ostringstream output;
    output << input.rdbuf();
    return output.str();
}

void write_json(const std::filesystem::path& path, const json& value) {
    write_text(path, value.dump(2) + "\n");
}

std::vector<json> read_json_lines(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::vector<json> records;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty()) records.push_back(json::parse(line));
    }
    return records;
}

void write_json_lines(const std::filesystem::path& path, const std::vector<json>& records) {
    std::ostringstream output;
    for (const auto& record : records) output << record.dump() << '\n';
    write_text(path, output.str());
}

void write_u16(std::ostream& output, std::uint16_t value) {
    const char bytes[] = {static_cast<char>(value & 0xffU), static_cast<char>((value >> 8U) & 0xffU)};
    output.write(bytes, sizeof(bytes));
}

void write_u32(std::ostream& output, std::uint32_t value) {
    const char bytes[] = {
        static_cast<char>(value & 0xffU), static_cast<char>((value >> 8U) & 0xffU),
        static_cast<char>((value >> 16U) & 0xffU), static_cast<char>((value >> 24U) & 0xffU),
    };
    output.write(bytes, sizeof(bytes));
}

void write_test_wav(const std::filesystem::path& path, std::uint32_t frames) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    const std::uint32_t data_bytes = frames * 2U;
    output.write("RIFF", 4);
    write_u32(output, 36U + data_bytes);
    output.write("WAVEfmt ", 8);
    write_u32(output, 16);
    write_u16(output, 1);
    write_u16(output, 1);
    write_u32(output, 16'000);
    write_u32(output, 32'000);
    write_u16(output, 2);
    write_u16(output, 16);
    output.write("data", 4);
    write_u32(output, data_bytes);
    std::vector<char> samples(data_bytes, 0);
    output.write(samples.data(), static_cast<std::streamsize>(samples.size()));
    if (!output) throw std::runtime_error("test WAV write failed");
}

void write_test_avi(const std::filesystem::path& path, const std::string& payload = {}) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    const char header[12] = {'R', 'I', 'F', 'F', 4, 0, 0, 0, 'A', 'V', 'I', ' '};
    output.write(header, sizeof(header));
    output.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    if (!output) throw std::runtime_error("test AVI write failed");
}

void write_test_mp4(const std::filesystem::path& path, const std::string& payload = {}) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    const char header[12] = {0, 0, 0, 12, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm'};
    output.write(header, sizeof(header));
    output.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    if (!output) throw std::runtime_error("test MP4 write failed");
}

std::filesystem::path test_root() {
    const auto root = std::filesystem::temp_directory_path() /
                      ("adaptive-manager-tests-" + std::to_string(GetCurrentProcessId()));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    return root;
}

void write_checksums(const std::filesystem::path& root, const std::filesystem::path& checksum_path,
                     const std::vector<std::string>& names) {
    std::ofstream output(checksum_path, std::ios::binary | std::ios::trunc);
    for (const auto& name : names) {
        output << adaptive::sha256_file(root / std::filesystem::u8path(name)) << "  " << name << '\n';
    }
}

std::filesystem::path create_package(const std::filesystem::path& root) {
    const auto package = root / "package";
    const auto collector = package / "payload/CoPilotAdaptiveDataCollector";
    write_text(package / L"使用说明.txt", "guide");
    write_text(package / "payload/Resources/plugins/CoPilotAdaptiveDataCollector/64/win.xpl", "plugin-v1");
    write_text(collector / "training_catalog.json", "{\"subjects\":[{\"id\":\"test\",\"label\":\"Test\",\"task_text\":\"Test\"}]}\n");
    write_text(collector / "event_types.json", "{\"events\":[{\"id\":\"test\",\"label\":\"Test\"}]}\n");
    write_text(collector / "site.example.json", "{}\n");
    write_text(collector / "session_setup.example.json", "{}\n");
    write_text(collector / "audio.example.json",
               "{\"schema_version\":1,\"enabled\":true,\"required_in_formal\":true,"
               "\"endpoint_id\":\"\",\"sample_rate_hz\":16000,\"channels\":1}\n");
    write_text(collector / "video.example.json", adaptive::serialize_video_config({}));
    write_text(collector / "tools/ffmpeg.exe", "ffmpeg-v1");
    write_text(collector / "tools/FFmpeg-LICENSE.txt", "ffmpeg license");
    write_text(collector / "tools/FFmpeg-SOURCE.txt", "ffmpeg source");
    write_text(collector / "profiles/test-profile.json", "{\"profile_schema_version\":1}\n");
    const std::vector<std::string> names = {
        "payload/Resources/plugins/CoPilotAdaptiveDataCollector/64/win.xpl",
        "payload/CoPilotAdaptiveDataCollector/training_catalog.json",
        "payload/CoPilotAdaptiveDataCollector/event_types.json",
        "payload/CoPilotAdaptiveDataCollector/site.example.json",
        "payload/CoPilotAdaptiveDataCollector/session_setup.example.json",
        "payload/CoPilotAdaptiveDataCollector/audio.example.json",
        "payload/CoPilotAdaptiveDataCollector/video.example.json",
        "payload/CoPilotAdaptiveDataCollector/tools/ffmpeg.exe",
        "payload/CoPilotAdaptiveDataCollector/tools/FFmpeg-LICENSE.txt",
        "payload/CoPilotAdaptiveDataCollector/tools/FFmpeg-SOURCE.txt",
        "payload/CoPilotAdaptiveDataCollector/profiles/test-profile.json",
        "使用说明.txt",
    };
    write_checksums(package, package / "SHA256SUMS.txt", names);
    return package;
}

void test_audio_endpoint_selection() {
    const std::vector<adaptive::AudioEndpoint> endpoints = {
        {"virtual", "Virtual microphone", true},
        {"real", "Real microphone", false},
    };
    auto selection = adaptive::manager::choose_audio_endpoint(endpoints, "real");
    require(selection.index == 1 && selection.preserved_preferred &&
                !selection.used_default_communications,
            "active installed microphone was not preserved");

    selection = adaptive::manager::choose_audio_endpoint(endpoints, "missing");
    require(selection.index == 0 && !selection.preserved_preferred &&
                selection.used_default_communications,
            "missing installed microphone did not fall back to default communications");

    const std::vector<adaptive::AudioEndpoint> no_default = {
        {"first", "First microphone", false}, {"second", "Second microphone", false},
    };
    selection = adaptive::manager::choose_audio_endpoint(no_default);
    require(selection.index == 0 && !selection.used_default_communications,
            "first active microphone was not used when no communications default exists");
    require(!adaptive::manager::choose_audio_endpoint({}).index.has_value(),
            "an endpoint was selected from an empty list");
}

void test_install(const std::filesystem::path& root) {
    const auto package = create_package(root);
    std::string error;
    require(adaptive::manager::verify_package(package, &error), "valid package rejected: " + error);

    const auto xplane = root / "fake-xplane";
    write_text(xplane / "X-Plane.exe", "fake");
    const auto preferences_path = xplane / "Output/preferences/X-Plane.prf";
    const std::string original_preferences =
        "_movie_dx 640\n_movie_framerate 20.000000\n_time_compression 2\n_keep_me 42\n";
    write_text(preferences_path, original_preferences);
    const auto legacy = xplane / "Resources/plugins/CoPilotDataCollector/64/win.xpl";
    write_text(legacy, "legacy-sentinel");
    const auto legacy_hash = adaptive::sha256_file(legacy);
    adaptive::AudioConfig audio_config;
    audio_config.enabled = true;
    audio_config.endpoint_id = "endpoint-a";
    adaptive::manager::InstallRequest request{
        package, xplane, {"school_a", "station_01", "controls_v1"}, audio_config};
    const auto installed = adaptive::manager::install(request);
    require(installed.success, "installation failed: " + installed.error);
    require(adaptive::sha256_file(legacy) == legacy_hash, "legacy plugin was modified");
    require(std::filesystem::exists(xplane / "CoPilotAdaptiveDataCollector/site.json"), "site config missing");
    require(read_text(xplane / "Resources/plugins/CoPilotAdaptiveDataCollector/64/win.xpl") == "plugin-v1",
            "plugin payload mismatch");
    const auto collector_root = xplane / "CoPilotAdaptiveDataCollector";
    const auto video_path = collector_root / "video.json";
    const auto ffmpeg_path = collector_root / "tools/ffmpeg.exe";
    require(std::filesystem::is_regular_file(video_path), "video config missing");
    require(adaptive::load_video_config(video_path).backend == adaptive::VideoBackend::XPlaneAvi,
            "default native X-Plane video config was not installed");
    const auto configured_preferences = read_text(preferences_path);
    require(configured_preferences.find("_movie_dx 960") != std::string::npos &&
                configured_preferences.find("_movie_framerate 10") != std::string::npos &&
                configured_preferences.find("_time_compression 1") != std::string::npos &&
                configured_preferences.find("_keep_me 42") != std::string::npos,
            "native X-Plane movie preferences were not configured safely");
    require(read_text(collector_root / adaptive::manager::kMoviePreferencesBackupFilename) ==
                original_preferences,
            "original X-Plane movie preferences were not preserved");
    require(read_text(ffmpeg_path) == "ffmpeg-v1", "managed FFmpeg payload mismatch");
    require(std::filesystem::is_regular_file(collector_root / "tools/FFmpeg-LICENSE.txt") &&
                std::filesystem::is_regular_file(collector_root / "tools/FFmpeg-SOURCE.txt"),
            "FFmpeg license metadata was not installed");
    const auto install_manifest = json::parse(read_text(collector_root / "install_manifest.json"));
    require(install_manifest.value("manager_version", std::string{}) == "0.5.0" &&
                !install_manifest.value("build_id", std::string{}).empty(),
            "manager version was not updated");
    require(install_manifest.at("managed_files").contains("tools/ffmpeg.exe"),
            "FFmpeg executable is not tracked as a managed file");
    const auto audio_path = xplane / "CoPilotAdaptiveDataCollector/audio.json";
    require(std::filesystem::exists(audio_path), "audio config missing");
    const auto installed_audio = adaptive::load_audio_config(audio_path);
    require(installed_audio.enabled && installed_audio.required_in_formal &&
                installed_audio.endpoint_id == "endpoint-a",
            "installed audio config is wrong");
    std::string audio_error;
    const auto loaded_audio = adaptive::manager::load_installed_audio_config(xplane, &audio_error);
    require(loaded_audio.has_value() && loaded_audio->endpoint_id == "endpoint-a" && audio_error.empty(),
            "manager could not reload installed audio config");

    adaptive::VideoConfig legacy_video;
    legacy_video.backend = adaptive::VideoBackend::Ffmpeg;
    legacy_video.max_width_px = 1'280;
    legacy_video.bitrate_kbps = 1'200;
    write_text(video_path, adaptive::serialize_video_config(legacy_video));
    auto migrate_request = request;
    migrate_request.audio_config.reset();
    const auto migrated = adaptive::manager::install(migrate_request);
    require(migrated.success, "legacy video default migration failed: " + migrated.error);
    require(adaptive::load_video_config(video_path).backend == adaptive::VideoBackend::XPlaneAvi,
            "the exact v0.4 video default was not migrated to native recording");

    const auto local_profile = xplane / "CoPilotAdaptiveDataCollector/profiles/test-profile.json";
    write_text(local_profile, "{\"locally_modified\":true}\n");
    adaptive::VideoConfig custom_video;
    custom_video.backend = adaptive::VideoBackend::Ffmpeg;
    custom_video.bitrate_kbps = 777;
    write_text(video_path, adaptive::serialize_video_config(custom_video));
    const std::string custom_preferences =
        "_movie_dx 777\n_movie_framerate 17.000000\n_time_compression 3\n";
    write_text(preferences_path, custom_preferences);
    auto preserve_request = request;
    preserve_request.audio_config.reset();
    const auto updated = adaptive::manager::install(preserve_request);
    require(updated.success, "update failed");
    require(read_text(local_profile).find("locally_modified") != std::string::npos,
            "locally modified Profile was overwritten");
    require(!updated.warnings.empty(), "preserved local Profile did not produce a warning");
    require(adaptive::load_audio_config(audio_path).endpoint_id == "endpoint-a",
            "valid microphone configuration was not preserved during update");
    require(adaptive::load_video_config(video_path).bitrate_kbps == 777,
            "valid customized video configuration was not preserved during update");
    require(read_text(preferences_path) == custom_preferences,
            "custom direct FFmpeg configuration unexpectedly changed X-Plane preferences");

    write_text(ffmpeg_path, "locally-tampered-executable");
    write_text(package / "payload/Resources/plugins/CoPilotAdaptiveDataCollector/64/win.xpl", "plugin-v2");
    write_text(package / "payload/CoPilotAdaptiveDataCollector/tools/ffmpeg.exe", "ffmpeg-v2");
    const std::vector<std::string> names = {
        "payload/Resources/plugins/CoPilotAdaptiveDataCollector/64/win.xpl",
        "payload/CoPilotAdaptiveDataCollector/training_catalog.json",
        "payload/CoPilotAdaptiveDataCollector/event_types.json",
        "payload/CoPilotAdaptiveDataCollector/site.example.json",
        "payload/CoPilotAdaptiveDataCollector/session_setup.example.json",
        "payload/CoPilotAdaptiveDataCollector/audio.example.json",
        "payload/CoPilotAdaptiveDataCollector/video.example.json",
        "payload/CoPilotAdaptiveDataCollector/tools/ffmpeg.exe",
        "payload/CoPilotAdaptiveDataCollector/tools/FFmpeg-LICENSE.txt",
        "payload/CoPilotAdaptiveDataCollector/tools/FFmpeg-SOURCE.txt",
        "payload/CoPilotAdaptiveDataCollector/profiles/test-profile.json",
        "使用说明.txt",
    };
    write_checksums(package, package / "SHA256SUMS.txt", names);
    auto changed_request = request;
    changed_request.audio_config->endpoint_id = "endpoint-b";
    const auto upgraded = adaptive::manager::install(changed_request);
    require(upgraded.success, "plugin upgrade failed");
    require(read_text(xplane / "Resources/plugins/CoPilotAdaptiveDataCollector/64/win.xpl") == "plugin-v2",
            "plugin was not upgraded");
    require(read_text(ffmpeg_path) == "ffmpeg-v2", "managed FFmpeg executable was not upgraded");
    require(adaptive::load_video_config(video_path).bitrate_kbps == 777,
            "video configuration was overwritten during managed-file upgrade");
    require(adaptive::load_audio_config(audio_path).endpoint_id == "endpoint-b",
            "changed microphone configuration was not installed");
    bool backup_found = false;
    bool audio_backup_found = false;
    const auto plugin_dir = xplane / "Resources/plugins/CoPilotAdaptiveDataCollector/64";
    for (const auto& entry : std::filesystem::directory_iterator(plugin_dir)) {
        if (entry.path().filename().wstring().find(L"win.xpl.bak-") == 0) backup_found = true;
    }
    for (const auto& entry : std::filesystem::directory_iterator(audio_path.parent_path())) {
        if (entry.path().filename().wstring().find(L"audio.json.bak-") == 0) audio_backup_found = true;
    }
    require(backup_found, "plugin upgrade backup missing");
    require(audio_backup_found, "microphone configuration backup missing");

    write_text(video_path, "{\"schema_version\":999}\n");
    auto repair_request = request;
    repair_request.audio_config.reset();
    const auto repaired = adaptive::manager::install(repair_request);
    require(repaired.success, "invalid video configuration recovery failed: " + repaired.error);
    require(adaptive::load_video_config(video_path).backend == adaptive::VideoBackend::XPlaneAvi,
            "invalid video configuration was not replaced with package default");
    require(!repaired.warnings.empty(), "invalid video configuration recovery did not warn");
    bool video_backup_found = false;
    for (const auto& entry : std::filesystem::directory_iterator(video_path.parent_path())) {
        if (entry.path().filename().wstring().find(L"video.json.bak-") == 0) video_backup_found = true;
    }
    require(video_backup_found, "invalid video configuration backup missing");

    auto incomplete_names = names;
    incomplete_names.erase(
        std::remove(incomplete_names.begin(), incomplete_names.end(),
                    "payload/CoPilotAdaptiveDataCollector/tools/FFmpeg-SOURCE.txt"),
        incomplete_names.end());
    write_checksums(package, package / "SHA256SUMS.txt", incomplete_names);
    require(!adaptive::manager::verify_package(package, &error),
            "required FFmpeg attribution file without a checksum was accepted");

    write_text(package / "payload/CoPilotAdaptiveDataCollector/video.example.json",
               "{\"schema_version\":999}\n");
    write_checksums(package, package / "SHA256SUMS.txt", names);
    require(!adaptive::manager::verify_package(package, &error),
            "invalid video.example.json was accepted");
    write_text(package / "payload/CoPilotAdaptiveDataCollector/video.example.json",
               adaptive::serialize_video_config({}));
    write_checksums(package, package / "SHA256SUMS.txt", names);

    write_text(package / "SHA256SUMS.txt", std::string(64, '0') + "  ../outside.txt\n");
    require(!adaptive::manager::verify_package(package, &error), "unsafe checksum path accepted");

    write_text(preferences_path,
               "_movie_dx 777\n_movie_framerate 10\n_time_compression 1\n_user_key 9\n");
    const auto restored = adaptive::manager::restore_installed_movie_preferences(xplane);
    require(restored.success && restored.changed && restored.preserved_user_changes &&
                !restored.warning.empty(),
            "original X-Plane movie preferences could not be restored: " + restored.error);
    const auto merged_preferences = read_text(preferences_path);
    require(merged_preferences.find("_movie_dx 777") != std::string::npos &&
                merged_preferences.find("_movie_framerate 20.000000") != std::string::npos &&
                merged_preferences.find("_time_compression 2") != std::string::npos &&
                merged_preferences.find("_user_key 9") != std::string::npos,
            "movie preference restore did not merge managed keys safely");
}

std::filesystem::path create_session(const std::filesystem::path& root) {
    const auto session = root / "session";
    std::filesystem::create_directories(session);
    write_json(session / "profile_snapshot.json", {
        {"profile_schema_version", 1}, {"profile_id", "test-profile"},
        {"controls", json::array({{{"name", "pitch"}, {"kind", "continuous"}},
                                   {{"name", "trim"}, {"kind", "command_phase"}}})},
        {"states", json::array({{{"name", "airspeed"}, {"required", false}}})},
    });
    write_json(session / "calibration_snapshot.json", {{"passed", true}});
    write_json(session / "session_setup_snapshot.json", {{"task", "test"}});
    const auto profile_hash = adaptive::sha256_file(session / "profile_snapshot.json");
    const auto calibration_hash = adaptive::sha256_file(session / "calibration_snapshot.json");
    const json control_channels = json::array({
        {{"index", 0}, {"name", "pitch"}, {"kind", "continuous"}},
        {{"index", 1}, {"name", "trim"}, {"kind", "command_phase"}},
    });
    const json state_channels = json::array({{{"index", 0}, {"name", "airspeed"}}});
    write_json(session / "manifest.json", {
        {"schema_version", 1}, {"complete", true}, {"mode", "formal"},
        {"control_semantics", "profile_ordered_raw_inputs"},
        {"profile", {{"profile_id", "test-profile"}, {"profile_sha256", profile_hash}}},
        {"calibration", {{"snapshot_sha256", calibration_hash}}},
        {"sampling", {{"control_hz", 20}, {"state_hz", 5}}},
        {"control_vector_length", 2}, {"control_channels", control_channels},
        {"state_vector_length", 1}, {"state_channels", state_channels},
    });
    std::ostringstream controls;
    for (int index = 0; index < 20; ++index) {
        const json record = {
            {"seq", index}, {"t_ms", 1000 + index * 50}, {"elapsed_us", index * 50000},
            {"u", json::array({0.1, index == 4 ? 4.0 : 0.0})},
        };
        controls << record.dump() << '\n';
    }
    write_text(session / "controls.jsonl", controls.str());
    std::ostringstream states;
    for (int index = 0; index < 5; ++index) {
        const json record = {
            {"seq", index}, {"t_ms", 1000 + index * 200}, {"elapsed_us", index * 200000},
            {"x", json::array({55.0})},
        };
        states << record.dump() << '\n';
    }
    write_text(session / "states.jsonl", states.str());
    write_text(session / "instructor_marks.jsonl", json{{"kind", "session_end"}, {"t_ms", 2000}}.dump() + "\n");
    write_json(session / "session_summary.json", {
        {"schema_version", 1}, {"complete", true}, {"writer_failed", false},
        {"collection_valid", true}, {"formal_training_candidate", true},
        {"control_frames", 20ULL}, {"state_frames", 5ULL},
        {"quality_reasons", json::array()}, {"quality_warnings", json::array({"isolated_sampling_gap"})},
    });
    const std::vector<std::string> names = {
        "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json",
        "controls.jsonl", "states.jsonl", "instructor_marks.jsonl", "session_summary.json",
    };
    write_checksums(session, session / "checksums.sha256", names);
    return session;
}

void write_base_session_checksums(const std::filesystem::path& session) {
    const std::vector<std::string> names = {
        "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json",
        "controls.jsonl", "states.jsonl", "instructor_marks.jsonl", "session_summary.json",
    };
    write_checksums(session, session / "checksums.sha256", names);
}

void configure_legacy_state_schema(const std::filesystem::path& session,
                                   const std::vector<std::string>& profile_names,
                                   const std::vector<std::string>& manifest_names) {
    auto profile = json::parse(read_text(session / "profile_snapshot.json"));
    profile["states"] = json::array();
    for (const auto& name : profile_names) {
        profile["states"].push_back({{"name", name}, {"required", false}});
    }
    write_json(session / "profile_snapshot.json", profile);

    auto manifest = json::parse(read_text(session / "manifest.json"));
    manifest["profile"]["profile_sha256"] = adaptive::sha256_file(session / "profile_snapshot.json");
    manifest["state_vector_length"] = manifest_names.size();
    manifest["state_channels"] = json::array();
    for (std::size_t index = 0; index < manifest_names.size(); ++index) {
        manifest["state_channels"].push_back(
            {{"index", index}, {"name", manifest_names[index]}, {"required", false}});
    }
    write_json(session / "manifest.json", manifest);

    std::ostringstream states;
    for (int index = 0; index < 5; ++index) {
        json values = json::array();
        for (std::size_t channel = 0; channel < manifest_names.size(); ++channel) {
            values.push_back(55.0 + static_cast<double>(channel));
        }
        states << json{{"seq", index}, {"t_ms", 1000 + index * 200},
                       {"elapsed_us", index * 200000}, {"x", values}}.dump()
               << '\n';
    }
    write_text(session / "states.jsonl", states.str());
    write_base_session_checksums(session);
}

void add_state_validity_masks(const std::filesystem::path& session, bool required) {
    auto manifest = json::parse(read_text(session / "manifest.json"));
    auto profile = json::parse(read_text(session / "profile_snapshot.json"));
    profile["states"][0]["required"] = required;
    write_json(session / "profile_snapshot.json", profile);
    manifest["profile"]["profile_sha256"] = adaptive::sha256_file(session / "profile_snapshot.json");
    manifest["state_semantics"] = "profile_ordered_numeric_with_validity_mask";
    manifest["state_validity"] = {
        {"field", "valid"}, {"scope", "per_frame_per_channel"},
        {"true_means", "x_value_is_valid"},
        {"false_means", "x_value_is_placeholder_and_must_be_ignored"},
        {"invalid_placeholder", 0.0}, {"missing_mask", "invalid_record"},
    };
    manifest["state_channels"][0]["required"] = required;
    write_json(session / "manifest.json", manifest);

    std::ostringstream states;
    for (int index = 0; index < 5; ++index) {
        const bool valid = index != 2;
        const json record = {
            {"seq", index}, {"t_ms", 1000 + index * 200}, {"elapsed_us", index * 200000},
            {"x", json::array({valid ? 55.0 : 0.0})}, {"valid", json::array({valid})},
        };
        states << record.dump() << '\n';
    }
    write_text(session / "states.jsonl", states.str());

    auto summary = json::parse(read_text(session / "session_summary.json"));
    summary["state_valid_values"] = 4ULL;
    summary["state_invalid_values"] = 1ULL;
    summary["invalid_state_channels"] = json::array({"airspeed"});
    summary["state_channel_stats"] = json::array({{
        {"index", 0}, {"name", "airspeed"}, {"required", required},
        {"valid_samples", 4ULL}, {"invalid_samples", 1ULL},
        {"read_failures", 1ULL}, {"non_finite_values", 0ULL}, {"changes", 0ULL},
    }});
    if (!required) summary["quality_warnings"].push_back("optional_state_values_masked");
    write_json(session / "session_summary.json", summary);
    write_base_session_checksums(session);
}

void write_audio_checksums(const std::filesystem::path& session, bool capture_valid,
                           bool include_capture_manifest = true) {
    std::vector<std::string> names = {
        "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json",
        "controls.jsonl", "states.jsonl", "instructor_marks.jsonl", "session_summary.json",
        "audio_config_snapshot.json",
    };
    if (include_capture_manifest) names.push_back("audio_manifest.json");
    if (capture_valid || std::filesystem::is_regular_file(session / "audio.wav")) {
        names.push_back("audio.wav");
    }
    if (capture_valid || std::filesystem::is_regular_file(session / "audio_timing.jsonl")) {
        names.push_back("audio_timing.jsonl");
    }
    write_checksums(session, session / "checksums.sha256", names);
}

void add_audio_capture(const std::filesystem::path& session, bool required, bool capture_valid) {
    auto manifest = json::parse(read_text(session / "manifest.json"));
    auto summary = json::parse(read_text(session / "session_summary.json"));
    if (!required) {
        manifest["mode"] = "survey";
        summary["formal_training_candidate"] = false;
    }

    const json audio_config = {
        {"schema_version", 1}, {"enabled", true}, {"required_in_formal", true},
        {"endpoint_id", "test-endpoint"}, {"sample_rate_hz", 16000}, {"channels", 1},
    };
    write_json(session / "audio_config_snapshot.json", audio_config);
    const auto config_hash = adaptive::sha256_file(session / "audio_config_snapshot.json");
    manifest["audio"] = {
        {"audio_schema_version", 1}, {"enabled", true}, {"required", required},
        {"sample_format", "pcm_s16le"}, {"sample_rate_hz", 16000}, {"channels", 1},
        {"endpoint_id", "test-endpoint"}, {"config_snapshot_sha256", config_hash},
        {"timing", "sample_index+qpc_elapsed_us"},
    };

    const std::uint64_t frames = capture_valid ? 16'000ULL : 0ULL;
    write_json(session / "audio_manifest.json", {
        {"schema_version", 1}, {"attempted", true}, {"capture_valid", capture_valid},
        {"running", false}, {"failed", !capture_valid}, {"endpoint_id", "test-endpoint"},
        {"endpoint_name", "Test microphone"}, {"sample_format", "pcm_s16le"},
        {"sample_rate_hz", 16000}, {"channels", 1}, {"frames", frames},
        {"duration_us", capture_valid ? 1'000'000ULL : 0ULL},
        {"first_elapsed_us", capture_valid ? 10'000 : -1},
        {"last_elapsed_us", capture_valid ? 1'010'000 : -1},
        {"discontinuities", 0ULL}, {"timestamp_errors", 0ULL},
        {"silent_packets", 0ULL}, {"peak_level", capture_valid ? 0.25 : 0.0},
        {"signal_detected", capture_valid},
        {"overall_rms", capture_valid ? 0.05 : 0.0},
        {"activity_window_count", capture_valid ? 50ULL : 0ULL},
        {"active_window_count", capture_valid ? 25ULL : 0ULL},
        {"active_duration_ms", capture_valid ? 500ULL : 0ULL},
        {"active_fraction", capture_valid ? 0.5 : 0.0},
        {"speech_activity_detected", capture_valid},
        {"error", capture_valid ? "" : "test capture failure"},
    });
    summary["audio"] = {
        {"attempted", true}, {"capture_valid", capture_valid}, {"failed", !capture_valid},
        {"endpoint_id", "test-endpoint"}, {"endpoint_name", "Test microphone"},
        {"frames", frames}, {"discontinuities", 0ULL}, {"timestamp_errors", 0ULL},
        {"signal_detected", capture_valid},
        {"overall_rms", capture_valid ? 0.05 : 0.0},
        {"activity_window_count", capture_valid ? 50ULL : 0ULL},
        {"active_window_count", capture_valid ? 25ULL : 0ULL},
        {"active_duration_ms", capture_valid ? 500ULL : 0ULL},
        {"active_fraction", capture_valid ? 0.5 : 0.0},
        {"speech_activity_detected", capture_valid},
    };
    if (!capture_valid) summary["quality_warnings"].push_back("audio_capture_invalid");

    if (capture_valid) {
        write_test_wav(session / "audio.wav", static_cast<std::uint32_t>(frames));
        write_text(session / "audio_timing.jsonl",
                   json{{"seq", 0ULL}, {"sample_index", 0ULL}, {"device_position", 123ULL},
                        {"qpc_100ns", 456ULL}, {"t_ms", 1000}, {"elapsed_us", 10'000},
                        {"flags", json::array()}}.dump() + "\n");
    }
    write_json(session / "manifest.json", manifest);
    write_json(session / "session_summary.json", summary);
    write_audio_checksums(session, capture_valid);
}

void upgrade_audio_capture_to_v2(const std::filesystem::path& session, bool capture_valid) {
    auto capture = json::parse(read_text(session / "audio_manifest.json"));
    auto manifest = json::parse(read_text(session / "manifest.json"));
    auto summary = json::parse(read_text(session / "session_summary.json"));
    const std::uint64_t frames = capture_valid ? 16'000ULL : 8'000ULL;
    const std::uint64_t captured_frames = capture_valid ? 15'840ULL : 8'000ULL;
    const std::uint64_t gap_frames = capture_valid ? 160ULL : 0ULL;
    const std::uint64_t actual_duration_us = frames * 1'000'000ULL / 16'000ULL;
    const double coverage = static_cast<double>(captured_frames) / 16'000.0;
    const std::string terminal_error =
        capture_valid ? "" : "GetNextPacketSize failed (HRESULT=0x88890004)";

    capture["schema_version"] = 2;
    capture["capture_valid"] = capture_valid;
    capture["failed"] = !capture_valid;
    capture["requested_endpoint_id"] = "test-endpoint";
    capture["actual_endpoint_id"] = capture_valid ? "test-endpoint" : "";
    capture["endpoint_id"] = capture["actual_endpoint_id"];
    capture["frames"] = frames;
    capture["duration_us"] = actual_duration_us;
    capture["captured_frames"] = captured_frames;
    capture["gap_frames"] = gap_frames;
    capture["requested_duration_us"] = 1'000'000ULL;
    capture["actual_duration_us"] = actual_duration_us;
    capture["coverage_ratio"] = coverage;
    capture["reconnecting"] = false;
    capture["header_finalized"] = true;
    capture["reconnect_attempts"] = capture_valid ? 1ULL : 5ULL;
    capture["reconnect_successes"] = capture_valid ? 1ULL : 0ULL;
    capture["reconnect_failures"] = capture_valid ? 0ULL : 5ULL;
    capture["reconnect_gap_count"] = capture_valid ? 1ULL : 0ULL;
    capture["reconnect_gap_duration_us"] = capture_valid ? 10'000ULL : 0ULL;
    capture["last_reconnect_error"] = terminal_error;
    capture["terminal_error"] = terminal_error;
    capture["error"] = terminal_error;
    capture["activity_window_count"] = frames / 320ULL;
    capture["active_window_count"] = capture_valid ? 25ULL : 0ULL;
    capture["active_duration_ms"] = capture_valid ? 500ULL : 0ULL;
    capture["active_fraction"] = capture_valid ? 0.5 : 0.0;
    capture["speech_activity_detected"] = capture_valid;

    if (!capture_valid) {
        write_test_wav(session / "audio.wav", static_cast<std::uint32_t>(frames));
        write_text(session / "audio_timing.jsonl",
                   json{{"seq", 0ULL}, {"sample_index", 0ULL}, {"device_position", 123ULL},
                        {"qpc_100ns", 456ULL}, {"t_ms", 1000}, {"elapsed_us", 10'000},
                        {"flags", json::array()}}.dump() + "\n");
    }

    for (const auto* field : {"capture_valid", "failed", "endpoint_id",
                              "requested_endpoint_id", "actual_endpoint_id",
                              "frames", "captured_frames",
                              "gap_frames", "requested_duration_us", "actual_duration_us",
                              "coverage_ratio", "reconnecting", "header_finalized",
                              "reconnect_attempts", "reconnect_successes", "reconnect_failures",
                              "reconnect_gap_count", "reconnect_gap_duration_us",
                              "last_reconnect_error", "terminal_error", "error",
                              "activity_window_count", "active_window_count",
                              "active_duration_ms", "active_fraction",
                              "speech_activity_detected"}) {
        summary["audio"][field] = capture.at(field);
    }
    summary["schema_version"] = 2;
    summary["telemetry_usable"] = true;
    summary["audio_usable"] = capture_valid;
    summary["video_usable"] = false;
    summary["multimodal_usable"] = false;
    manifest["audio"]["audio_schema_version"] = 2;
    manifest["audio"]["config_schema_version"] = 1;
    write_json(session / "manifest.json", manifest);
    write_json(session / "audio_manifest.json", capture);
    write_json(session / "session_summary.json", summary);
    write_audio_checksums(session, capture_valid);
}

void add_disabled_audio(const std::filesystem::path& session) {
    auto manifest = json::parse(read_text(session / "manifest.json"));
    auto summary = json::parse(read_text(session / "session_summary.json"));
    manifest["mode"] = "survey";
    summary["formal_training_candidate"] = false;
    const json audio_config = {
        {"schema_version", 1}, {"enabled", false}, {"required_in_formal", true},
        {"endpoint_id", "configured-but-disabled"}, {"sample_rate_hz", 16000}, {"channels", 1},
    };
    write_json(session / "audio_config_snapshot.json", audio_config);
    manifest["audio"] = {
        {"audio_schema_version", 1}, {"enabled", false}, {"required", false},
        {"sample_format", "pcm_s16le"}, {"sample_rate_hz", 16000}, {"channels", 1},
        {"endpoint_id", "configured-but-disabled"},
        {"config_snapshot_sha256", adaptive::sha256_file(session / "audio_config_snapshot.json")},
        {"timing", "sample_index+qpc_elapsed_us"},
    };
    summary["audio"] = {
        {"enabled", false}, {"sample_rate_hz", 16000}, {"channels", 1},
        {"capture_valid", false}, {"frames", 0ULL}, {"endpoint_id", ""},
    };
    write_json(session / "manifest.json", manifest);
    write_json(session / "session_summary.json", summary);
    write_audio_checksums(session, false, false);
}

void add_video_capture(const std::filesystem::path& session, bool requested, bool capture_valid) {
    auto manifest = json::parse(read_text(session / "manifest.json"));
    auto summary = json::parse(read_text(session / "session_summary.json"));
    manifest["video"] = {
        {"video_schema_version", 1}, {"requested", requested}, {"required", false},
        {"command", "sim/operation/video_record_toggle"},
        {"command_ownership", "exclusive_during_session"},
        {"expected_output_directory", "Output"}, {"final_filename", "screen_recording.<detected>"},
        {"sync_marker_schema_version", 1}, {"alignment", "visible_sync_marker_manual"},
        {"integrity", "unhashed_large_media"},
    };

    std::uintmax_t size = 0;
    const std::string stored = capture_valid ? "screen_recording.avi" : "";
    if (capture_valid) {
        write_test_avi(session / stored, "manager validation payload");
        size = std::filesystem::file_size(session / stored);
    }
    const std::string status = capture_valid ? "attached" : (requested ? "candidate_not_found" : "not_requested");
    write_json(session / "video_manifest.json", {
        {"schema_version", 1}, {"requested", requested}, {"required", false},
        {"capture_valid", capture_valid}, {"status", status},
        {"error", capture_valid ? "" : "test optional video failure"},
        {"command", "sim/operation/video_record_toggle"},
        {"start_command_issued", requested}, {"stop_command_issued", requested},
        {"output_baseline_file_count", 0},
        {"original_filename", capture_valid ? "X-Plane Screen Recording.avi" : ""},
        {"stored_filename", stored}, {"container", capture_valid ? "avi" : ""},
        {"file_size_bytes", size}, {"start_request_elapsed_us", requested ? 1000 : -1},
        {"stop_request_elapsed_us", requested ? 900000 : -1}, {"candidate_count", capture_valid ? 1 : 0},
        {"candidates", json::array()}, {"timeout_us", 30'000'000},
        {"source_preserved_on_failure", !capture_valid},
        {"alignment", {{"method", "visible_sync_marker_manual"}, {"automatic", false},
                       {"timestamp_semantics", "qpc_elapsed_us_at_draw_attempt"}}},
        {"integrity", {{"method", "runtime_size_only"}, {"sha256", nullptr},
                       {"reason", "large_media_not_hashed_in_simulator"}}},
    });
    summary["video"] = {
        {"requested", requested}, {"capture_valid", capture_valid}, {"status", status},
        {"stored_filename", stored}, {"file_size_bytes", size},
        {"error", capture_valid ? "" : "test optional video failure"},
    };
    if (requested && !capture_valid) summary["quality_warnings"].push_back("video_capture_invalid");
    write_json(session / "manifest.json", manifest);
    write_json(session / "session_summary.json", summary);
    const std::vector<std::string> names = {
        "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json",
        "controls.jsonl", "states.jsonl", "instructor_marks.jsonl", "session_summary.json", "video_manifest.json",
    };
    write_checksums(session, session / "checksums.sha256", names);
}

enum class VideoV2Outcome {
    Attached,
    OptionalFailure,
    StoppedLowDisk,
};

void write_video_v2_checksums(const std::filesystem::path& session, bool include_config = true) {
    std::vector<std::string> names = {
        "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json",
        "controls.jsonl", "states.jsonl", "instructor_marks.jsonl", "session_summary.json",
        "video_manifest.json",
    };
    if (include_config) names.push_back("video_config_snapshot.json");
    write_checksums(session, session / "checksums.sha256", names);
}

void add_video_capture_v2(const std::filesystem::path& session, VideoV2Outcome outcome,
                          adaptive::VideoBackend backend = adaptive::VideoBackend::Ffmpeg) {
    auto manifest = json::parse(read_text(session / "manifest.json"));
    auto summary = json::parse(read_text(session / "session_summary.json"));
    adaptive::VideoConfig config;
    config.backend = backend;
    write_text(session / "video_config_snapshot.json", adaptive::serialize_video_config(config));
    const auto config_hash = adaptive::sha256_file(session / "video_config_snapshot.json");
    const bool ffmpeg = backend == adaptive::VideoBackend::Ffmpeg;
    const bool attached = outcome == VideoV2Outcome::Attached;
    const bool stopped_low_disk = outcome == VideoV2Outcome::StoppedLowDisk;
    const bool has_media = attached || stopped_low_disk;
    const std::string backend_name = adaptive::video_backend_name(backend);
    const std::string stored = has_media ? (ffmpeg ? "screen_recording.mp4" : "screen_recording.avi") : "";
    const std::string container = has_media ? (ffmpeg ? "mp4" : "avi") : "";
    const std::string status = attached ? "attached" :
                               (stopped_low_disk ? "stopped_low_disk" : "encoder_start_failed");
    const std::string error = attached ? "" :
                              (stopped_low_disk ? "compressed video stopped early to preserve disk space"
                                                : "test optional video failure");
    const json command = ffmpeg ? json(nullptr) : json("sim/operation/video_record_toggle");
    std::uintmax_t size = 0;
    if (has_media) {
        if (ffmpeg) write_test_mp4(session / stored, "manager validation payload");
        else write_test_avi(session / stored, "manager validation payload");
        size = std::filesystem::file_size(session / stored);
    }

    manifest["video"] = {
        {"video_schema_version", 2}, {"requested", true}, {"required", false},
        {"backend", backend_name}, {"enabled", true}, {"command", command},
        {"command_ownership", ffmpeg ? "not_applicable" : "exclusive_during_session"},
        {"expected_output_directory", ffmpeg ? "session_partial" : "Output"},
        {"final_filename", ffmpeg ? "screen_recording.mp4" : "screen_recording.<detected>"},
        {"config_snapshot_sha256", config_hash},
        {"capture_target", adaptive::video_capture_target_name(config.capture_target)},
        {"encoder", adaptive::video_encoder_name(config.encoder)},
        {"frame_rate_hz", config.frame_rate_hz}, {"max_width_px", config.max_width_px},
        {"bitrate_kbps", config.bitrate_kbps}, {"sync_marker_schema_version", 1},
        {"alignment", "visible_sync_marker_manual"}, {"integrity", "unhashed_large_media"},
    };

    json capture = {
        {"schema_version", 2}, {"requested", true}, {"required", false},
        {"capture_valid", attached}, {"status", status}, {"error", error},
        {"backend", backend_name}, {"command", command},
        {"start_command_issued", has_media}, {"stop_command_issued", has_media},
        {"output_baseline_file_count", 0},
        {"original_filename", has_media ? (ffmpeg ? "screen_recording.partial.mp4"
                                                   : "X-Plane Screen Recording.avi") : ""},
        {"stored_filename", stored}, {"container", container}, {"file_size_bytes", size},
        {"config_snapshot_sha256", config_hash},
        {"capture_target", adaptive::video_capture_target_name(config.capture_target)},
        {"encoder", adaptive::video_encoder_name(config.encoder)},
        {"frame_rate_hz", config.frame_rate_hz}, {"max_width_px", config.max_width_px},
        {"bitrate_kbps", config.bitrate_kbps},
        {"nominal_bytes_per_hour", adaptive::estimated_video_bytes(config, 3'600)},
        {"start_request_elapsed_us", 1000}, {"stop_request_elapsed_us", has_media ? 900000 : -1},
        {"candidate_count", ffmpeg ? 0 : (has_media ? 1 : 0)}, {"candidates", json::array()},
        {"timeout_us", 30'000'000}, {"source_preserved_on_failure", !attached},
        {"alignment", {{"method", "visible_sync_marker_manual"}, {"automatic", false},
                       {"timestamp_semantics", "qpc_elapsed_us_at_draw_attempt"}}},
        {"integrity", {{"method", "runtime_size_only"}, {"sha256", nullptr},
                       {"reason", "large_media_not_hashed_in_simulator"}}},
    };
    if (ffmpeg) {
        capture["encoder_process_id"] = has_media ? 1234 : 0;
        capture["encoder_exit_code"] = has_media ? json(0) : json(nullptr);
        capture["stop_signal_sent"] = has_media;
        capture["graceful_stop"] = has_media;
        capture["forced_termination"] = false;
    }
    write_json(session / "video_manifest.json", capture);
    summary["video"] = {
        {"requested", true}, {"capture_valid", attached}, {"status", status},
        {"backend", backend_name}, {"stored_filename", stored}, {"file_size_bytes", size},
        {"nominal_bytes_per_hour", adaptive::estimated_video_bytes(config, 3'600)}, {"error", error},
    };
    if (!attached) summary["quality_warnings"].push_back("video_capture_invalid");
    if (stopped_low_disk) summary["quality_warnings"].push_back("video_stopped_low_disk");
    write_json(session / "manifest.json", manifest);
    write_json(session / "session_summary.json", summary);
    write_video_v2_checksums(session);
}

enum class VideoV3Outcome { Pending, Failed, Completed };

void add_video_capture_v3(const std::filesystem::path& session, VideoV3Outcome outcome) {
    auto manifest = json::parse(read_text(session / "manifest.json"));
    auto summary = json::parse(read_text(session / "session_summary.json"));
    adaptive::VideoConfig config;
    config.backend = adaptive::VideoBackend::XPlaneAvi;
    write_text(session / "video_config_snapshot.json", adaptive::serialize_video_config(config));
    const auto config_hash = adaptive::sha256_file(session / "video_config_snapshot.json");
    const bool completed = outcome == VideoV3Outcome::Completed;
    const bool failed = outcome == VideoV3Outcome::Failed;
    const std::string source_filename = "screen_recording.avi";
    const std::string stored_filename = completed ? "screen_recording.mp4" : source_filename;
    if (completed) {
        write_test_mp4(session / stored_filename, "validated nonblack MP4 payload");
    } else {
        write_test_avi(session / source_filename, "preserved native source payload");
    }
    const auto media_size = std::filesystem::file_size(session / stored_filename);
    const std::string processing_state = completed ? "completed" :
                                               (failed ? "failed" : "transcoding");
    const std::string status = completed ? "attached" :
                                     (failed ? "transcode_failed" : "transcode_pending");
    const std::string error = failed ? "test transcode failure" : "";

    manifest["video"] = {
        {"video_schema_version", 3}, {"requested", true}, {"required", false},
        {"backend", "xplane_avi"}, {"enabled", true},
        {"command", "sim/operation/video_record_toggle"},
        {"config_snapshot_sha256", config_hash},
        {"capture_target", adaptive::video_capture_target_name(config.capture_target)},
        {"encoder", adaptive::video_encoder_name(config.encoder)},
        {"frame_rate_hz", config.frame_rate_hz}, {"max_width_px", config.max_width_px},
        {"bitrate_kbps", config.bitrate_kbps},
        {"integrity", "unhashed_large_media"},
    };
    write_json(session / "video_manifest.json", {
        {"schema_version", 3}, {"requested", true}, {"required", false},
        {"capture_valid", completed}, {"source_capture_valid", true},
        {"content_valid", completed}, {"status", status}, {"error", error},
        {"backend", "xplane_avi"}, {"command", "sim/operation/video_record_toggle"},
        {"start_command_issued", true}, {"stop_command_issued", true},
        {"stored_filename", stored_filename}, {"container", completed ? "mp4" : "avi"},
        {"file_size_bytes", media_size}, {"config_snapshot_sha256", config_hash},
        {"capture_target", adaptive::video_capture_target_name(config.capture_target)},
        {"encoder", adaptive::video_encoder_name(config.encoder)},
        {"frame_rate_hz", config.frame_rate_hz}, {"max_width_px", config.max_width_px},
        {"bitrate_kbps", config.bitrate_kbps},
        {"source", {{"original_filename", "X-Plane Screen Recording.avi"},
                    {"stored_filename", source_filename}, {"container", "avi"},
                    {"file_size_bytes", completed ? 0ULL : media_size},
                    {"preserved", !completed}}},
        {"processing", {{"status", processing_state},
                        {"manifest", "video_processing.json"},
                        {"resumable", !completed},
                        {"output_filename", "screen_recording.mp4"}}},
        {"content_validation", {{"performed", completed},
                                {"source_duration_us", completed ? 1'000'000 : 0},
                                {"output_duration_us", completed ? 1'000'000 : 0},
                                {"duration_us", completed ? 1'000'000 : 0},
                                {"black_duration_us", 0}, {"nonblack", completed}}},
        {"alignment", {{"method", "visible_sync_marker_manual"}, {"automatic", false}}},
        {"integrity", {{"method", "runtime_size_only"}, {"sha256", nullptr}}},
    });
    write_json(session / "video_processing.json", {
        {"schema_version", adaptive::kVideoTranscodeCheckpointSchemaVersion},
        {"state", processing_state},
        {"source_filename", source_filename}, {"source_size_bytes", completed ? 0ULL : media_size},
        {"source_write_time_ticks", 1},
        {"partial_filename", "screen_recording.transcode.partial.mp4"},
        {"output_filename", "screen_recording.mp4"},
        {"profile", {{"encoder", "libx264"},
                     {"max_width_px", adaptive::kVideoTranscodeMaxWidthPx},
                     {"frame_rate_hz", adaptive::kVideoTranscodeFrameRateHz},
                     {"bitrate_kbps", adaptive::kVideoTranscodeBitrateKbps},
                     {"pixel_format", "yuv420p"}}},
        {"source_duration_us", 1'000'000},
        {"output_duration_us", completed ? 1'000'000 : 0},
        {"duration_us", completed ? 1'000'000 : 0}, {"black_duration_us", 0},
        {"source_deleted", completed}, {"error", error},
    });
    summary["schema_version"] = 2;
    summary["telemetry_usable"] = true;
    summary["audio_usable"] = false;
    summary["video_usable"] = completed;
    summary["multimodal_usable"] = false;
    summary["video"] = {
        {"requested", true}, {"capture_valid", completed}, {"status", status},
        {"backend", "xplane_avi"}, {"stored_filename", stored_filename},
        {"file_size_bytes", media_size}, {"error", error},
    };
    write_json(session / "manifest.json", manifest);
    write_json(session / "session_summary.json", summary);
    write_video_v2_checksums(session);
}

void make_video_v3_not_requested(const std::filesystem::path& session) {
    add_video_capture_v3(session, VideoV3Outcome::Pending);
    auto manifest = json::parse(read_text(session / "manifest.json"));
    auto capture = json::parse(read_text(session / "video_manifest.json"));
    auto summary = json::parse(read_text(session / "session_summary.json"));
    manifest["video"]["requested"] = false;
    capture["requested"] = false;
    capture["source_capture_valid"] = false;
    capture["status"] = "not_requested";
    capture["error"] = "";
    capture["start_command_issued"] = false;
    capture["stop_command_issued"] = false;
    capture["stored_filename"] = "";
    capture["container"] = "";
    capture["file_size_bytes"] = 0ULL;
    capture["source"] = nullptr;
    capture["processing"]["status"] = "not_started";
    capture["processing"]["resumable"] = true;  // Compatibility with the initial schema-3 writer.
    summary["video"] = {
        {"requested", false}, {"capture_valid", false}, {"status", "not_requested"},
        {"backend", "xplane_avi"}, {"stored_filename", ""},
        {"file_size_bytes", 0ULL}, {"error", ""},
    };
    std::filesystem::remove(session / "screen_recording.avi");
    std::filesystem::remove(session / "video_processing.json");
    write_json(session / "manifest.json", manifest);
    write_json(session / "video_manifest.json", capture);
    write_json(session / "session_summary.json", summary);
    write_video_v2_checksums(session);
}

void make_video_v3_recovered_required(const std::filesystem::path& session) {
    add_video_capture_v3(session, VideoV3Outcome::Pending);
    auto config = adaptive::load_video_config(session / "video_config_snapshot.json");
    config.required_in_formal = true;
    write_text(session / "video_config_snapshot.json", adaptive::serialize_video_config(config));
    const auto config_hash = adaptive::sha256_file(session / "video_config_snapshot.json");
    auto manifest = json::parse(read_text(session / "manifest.json"));
    auto capture = json::parse(read_text(session / "video_manifest.json"));
    auto summary = json::parse(read_text(session / "session_summary.json"));
    manifest["video"]["required"] = true;
    manifest["video"]["config_snapshot_sha256"] = config_hash;
    capture["required"] = true;
    capture["config_snapshot_sha256"] = config_hash;
    summary["collection_valid"] = false;
    summary["formal_training_candidate"] = false;
    summary["quality_reasons"] = json::array({"video_capture_invalid"});

    auto checkpoint = json::parse(read_text(session / "video_processing.json"));
    checkpoint["state"] = "completed";
    checkpoint["source_duration_us"] = 1'000'000;
    checkpoint["output_duration_us"] = 1'000'000;
    checkpoint["duration_us"] = 1'000'000;
    checkpoint["black_duration_us"] = 0;
    checkpoint["source_deleted"] = true;
    checkpoint["error"] = "";
    write_test_mp4(session / "screen_recording.mp4", "recovered nonblack MP4 payload");
    std::filesystem::remove(session / "screen_recording.avi");
    write_json(session / "manifest.json", manifest);
    write_json(session / "video_manifest.json", capture);
    write_json(session / "video_processing.json", checkpoint);
    write_json(session / "session_summary.json", summary);
    write_video_v2_checksums(session);
}

void make_unvalidated_direct_video_v3(const std::filesystem::path& session) {
    add_video_capture_v3(session, VideoV3Outcome::Completed);
    auto config = adaptive::load_video_config(session / "video_config_snapshot.json");
    config.backend = adaptive::VideoBackend::Ffmpeg;
    write_text(session / "video_config_snapshot.json", adaptive::serialize_video_config(config));
    const auto config_hash = adaptive::sha256_file(session / "video_config_snapshot.json");
    auto manifest = json::parse(read_text(session / "manifest.json"));
    auto capture = json::parse(read_text(session / "video_manifest.json"));
    auto summary = json::parse(read_text(session / "session_summary.json"));
    manifest["video"]["backend"] = "ffmpeg";
    manifest["video"]["command"] = nullptr;
    manifest["video"]["config_snapshot_sha256"] = config_hash;
    capture["backend"] = "ffmpeg";
    capture["command"] = nullptr;
    capture["config_snapshot_sha256"] = config_hash;
    capture["source"] = nullptr;
    capture["processing"] = {{"status", "not_required"}, {"manifest", nullptr},
                             {"resumable", false}, {"output_filename", "screen_recording.mp4"}};
    capture["content_validation"] = {{"performed", false}, {"source_duration_us", 0},
                                     {"output_duration_us", 0}, {"duration_us", 0},
                                     {"black_duration_us", 0}, {"nonblack", false}};
    summary["video"]["backend"] = "ffmpeg";
    std::filesystem::remove(session / "video_processing.json");
    write_json(session / "manifest.json", manifest);
    write_json(session / "video_manifest.json", capture);
    write_json(session / "session_summary.json", summary);
    write_video_v2_checksums(session);
}

void test_validation(const std::filesystem::path& root) {
    const auto session = create_session(root);
    auto result = adaptive::manager::validate_session(session);
    require(result.passed, result.failures.empty() ? "valid session failed" : result.failures.front());
    require(result.control_frames == 20 && result.state_frames == 5, "session frame counts wrong");
    require(result.control_median_ms == 50.0 && result.state_median_ms == 200.0, "session cadence wrong");
    require(result.warnings.size() == 1, "session warning missing");
    require(!result.state_validity_mask_present && result.state_valid_values == 5 &&
                result.state_invalid_values == 0,
            "legacy state rows were not treated as fully valid");

    const auto mismatched_schema_session = create_session(root / "state-schema-mismatch");
    auto mismatched_manifest = json::parse(read_text(mismatched_schema_session / "manifest.json"));
    mismatched_manifest["state_channels"][0]["name"] = "wrong_state";
    write_json(mismatched_schema_session / "manifest.json", mismatched_manifest);
    write_base_session_checksums(mismatched_schema_session);
    require(!adaptive::manager::validate_session(mismatched_schema_session).passed,
            "manifest state schema that differs from profile snapshot was accepted");

    const auto mismatched_control_session = create_session(root / "control-schema-mismatch");
    auto mismatched_control_manifest = json::parse(read_text(mismatched_control_session / "manifest.json"));
    mismatched_control_manifest["control_channels"][0]["name"] = "wrong_control";
    write_json(mismatched_control_session / "manifest.json", mismatched_control_manifest);
    write_base_session_checksums(mismatched_control_session);
    require(!adaptive::manager::validate_session(mismatched_control_session).passed,
            "manifest control schema that differs from profile snapshot was accepted");

    const auto legacy_subset_session = create_session(root / "legacy-state-subset");
    configure_legacy_state_schema(legacy_subset_session, {"airspeed", "middle", "last"},
                                  {"airspeed", "last"});
    const auto legacy_subset_result = adaptive::manager::validate_session(legacy_subset_session);
    require(legacy_subset_result.passed,
            legacy_subset_result.failures.empty() ? "legacy ordered state subset failed"
                                                  : legacy_subset_result.failures.front());

    const auto legacy_reordered_session = create_session(root / "legacy-state-reordered");
    configure_legacy_state_schema(legacy_reordered_session, {"airspeed", "last"},
                                  {"last", "airspeed"});
    require(!adaptive::manager::validate_session(legacy_reordered_session).passed,
            "reordered legacy state subset was accepted");

    const auto undeclared_mask_session = create_session(root / "state-mask-undeclared");
    auto undeclared_records = read_json_lines(undeclared_mask_session / "states.jsonl");
    for (auto& record : undeclared_records) record["valid"] = json::array({true});
    write_json_lines(undeclared_mask_session / "states.jsonl", undeclared_records);
    write_base_session_checksums(undeclared_mask_session);
    require(!adaptive::manager::validate_session(undeclared_mask_session).passed,
            "state validity masks without a manifest contract were accepted");

    const auto frame_count_session = create_session(root / "state-frame-count-mismatch");
    auto frame_count_summary = json::parse(read_text(frame_count_session / "session_summary.json"));
    frame_count_summary["state_frames"] = 4ULL;
    write_json(frame_count_session / "session_summary.json", frame_count_summary);
    write_base_session_checksums(frame_count_session);
    require(!adaptive::manager::validate_session(frame_count_session).passed,
            "summary frame count mismatch was accepted");

    const auto masked_session = create_session(root / "state-masked-optional");
    add_state_validity_masks(masked_session, false);
    const auto masked_result = adaptive::manager::validate_session(masked_session);
    require(masked_result.passed,
            masked_result.failures.empty() ? "valid masked session failed" : masked_result.failures.front());
    require(masked_result.state_validity_mask_present && masked_result.state_valid_values == 4 &&
                masked_result.state_invalid_values == 1 &&
                masked_result.invalid_state_channels == std::vector<std::string>{"airspeed"},
            "masked state value diagnostics are wrong");

    const auto missing_required_session = create_session(root / "state-mask-required-field-missing");
    add_state_validity_masks(missing_required_session, false);
    auto missing_required_manifest = json::parse(read_text(missing_required_session / "manifest.json"));
    missing_required_manifest["state_channels"][0].erase("required");
    write_json(missing_required_session / "manifest.json", missing_required_manifest);
    write_base_session_checksums(missing_required_session);
    require(!adaptive::manager::validate_session(missing_required_session).passed,
            "masked state channel without required flag was accepted");

    const auto required_masked_session = create_session(root / "state-masked-required");
    add_state_validity_masks(required_masked_session, true);
    require(!adaptive::manager::validate_session(required_masked_session).passed,
            "masked required state channel was accepted");

    const auto mixed_mask_session = create_session(root / "state-mask-mixed");
    add_state_validity_masks(mixed_mask_session, false);
    auto mixed_records = read_json_lines(mixed_mask_session / "states.jsonl");
    mixed_records.front().erase("valid");
    write_json_lines(mixed_mask_session / "states.jsonl", mixed_records);
    write_base_session_checksums(mixed_mask_session);
    require(!adaptive::manager::validate_session(mixed_mask_session).passed,
            "mixed masked and legacy state rows were accepted");

    const auto non_boolean_mask_session = create_session(root / "state-mask-non-boolean");
    add_state_validity_masks(non_boolean_mask_session, false);
    auto non_boolean_records = read_json_lines(non_boolean_mask_session / "states.jsonl");
    non_boolean_records.front()["valid"] = json::array({1});
    write_json_lines(non_boolean_mask_session / "states.jsonl", non_boolean_records);
    write_base_session_checksums(non_boolean_mask_session);
    require(!adaptive::manager::validate_session(non_boolean_mask_session).passed,
            "non-boolean state validity mask was accepted");

    const auto wrong_placeholder_session = create_session(root / "state-mask-placeholder");
    add_state_validity_masks(wrong_placeholder_session, false);
    auto placeholder_records = read_json_lines(wrong_placeholder_session / "states.jsonl");
    placeholder_records[2]["x"][0] = 99.0;
    write_json_lines(wrong_placeholder_session / "states.jsonl", placeholder_records);
    write_base_session_checksums(wrong_placeholder_session);
    require(!adaptive::manager::validate_session(wrong_placeholder_session).passed,
            "non-zero masked state placeholder was accepted");

    const auto bad_summary_session = create_session(root / "state-mask-bad-summary");
    add_state_validity_masks(bad_summary_session, false);
    auto bad_summary = json::parse(read_text(bad_summary_session / "session_summary.json"));
    bad_summary["state_invalid_values"] = 2ULL;
    write_json(bad_summary_session / "session_summary.json", bad_summary);
    write_base_session_checksums(bad_summary_session);
    require(!adaptive::manager::validate_session(bad_summary_session).passed,
            "state validity summary mismatch was accepted");

    const auto audio_session = create_session(root / "audio-valid");
    add_audio_capture(audio_session, true, true);
    auto audio_result = adaptive::manager::validate_session(audio_session);
    require(audio_result.passed,
            audio_result.failures.empty() ? "valid audio session failed" : audio_result.failures.front());
    require(audio_result.audio_present && audio_result.audio_required && audio_result.audio_valid,
            "valid formal audio result flags are wrong");
    require(audio_result.audio_frames == 16'000 && audio_result.audio_duration_s == 1.0,
            "valid audio frame count or duration is wrong");

    const auto audio_v2_session = create_session(root / "audio-v2-recovered");
    add_audio_capture(audio_v2_session, true, true);
    upgrade_audio_capture_to_v2(audio_v2_session, true);
    const auto audio_v2_result = adaptive::manager::validate_session(audio_v2_session);
    require(audio_v2_result.passed,
            audio_v2_result.failures.empty() ? "valid audio schema 2 session failed"
                                             : audio_v2_result.failures.front());
    require(audio_v2_result.audio_usable && audio_v2_result.audio_header_finalized &&
                audio_v2_result.audio_captured_frames == 15'840 &&
                audio_v2_result.audio_gap_frames == 160 &&
                std::abs(audio_v2_result.audio_coverage_ratio - 0.99) < 1e-9 &&
                std::abs(audio_v2_result.audio_timeline_coverage_ratio - 1.0) < 1e-9 &&
                audio_v2_result.audio_reconnect_attempts == 1 &&
                audio_v2_result.audio_reconnect_successes == 1,
            "audio schema 2 recovery metrics were not exposed");

    const auto partial_audio_session = create_session(root / "audio-v2-partial-invalid");
    add_audio_capture(partial_audio_session, false, false);
    upgrade_audio_capture_to_v2(partial_audio_session, false);
    const auto partial_audio_result = adaptive::manager::validate_session(partial_audio_session);
    require(partial_audio_result.passed && partial_audio_result.telemetry_usable &&
                !partial_audio_result.audio_usable && partial_audio_result.audio_header_finalized &&
                partial_audio_result.audio_frames == 8'000 &&
                partial_audio_result.audio_terminal_error.find("0x88890004") != std::string::npos,
            "finalized partial WAV or terminal HRESULT was not preserved for invalid audio");

    const auto audio_summary_contract_session = create_session(root / "audio-summary-contract");
    add_audio_capture(audio_summary_contract_session, true, true);
    auto audio_summary = json::parse(read_text(audio_summary_contract_session / "session_summary.json"));
    audio_summary["audio"]["enabled"] = true;
    audio_summary["audio"]["sample_rate_hz"] = 16'000;
    audio_summary["audio"]["channels"] = 1;
    write_json(audio_summary_contract_session / "session_summary.json", audio_summary);
    write_audio_checksums(audio_summary_contract_session, true);
    require(adaptive::manager::validate_session(audio_summary_contract_session).passed,
            "matching extended audio summary fields were rejected");
    audio_summary["audio"]["channels"] = 2;
    write_json(audio_summary_contract_session / "session_summary.json", audio_summary);
    write_audio_checksums(audio_summary_contract_session, true);
    const auto bad_summary_settings = adaptive::manager::validate_session(audio_summary_contract_session);
    require(!bad_summary_settings.passed &&
                has_failure(bad_summary_settings, "summary audio settings"),
            "audio summary settings mismatch was accepted");

    const auto audio_config_mismatch_session = create_session(root / "audio-config-mismatch");
    add_audio_capture(audio_config_mismatch_session, true, true);
    auto audio_config = json::parse(read_text(audio_config_mismatch_session / "audio_config_snapshot.json"));
    audio_config["endpoint_id"] = "different-configured-endpoint";
    write_json(audio_config_mismatch_session / "audio_config_snapshot.json", audio_config);
    auto audio_config_manifest = json::parse(read_text(audio_config_mismatch_session / "manifest.json"));
    audio_config_manifest["audio"]["config_snapshot_sha256"] =
        adaptive::sha256_file(audio_config_mismatch_session / "audio_config_snapshot.json");
    write_json(audio_config_mismatch_session / "manifest.json", audio_config_manifest);
    write_audio_checksums(audio_config_mismatch_session, true);
    const auto bad_audio_config = adaptive::manager::validate_session(audio_config_mismatch_session);
    require(!bad_audio_config.passed &&
                has_failure(bad_audio_config, "manifest audio settings"),
            "audio configuration-to-manifest mismatch was accepted");

    const auto audio_endpoint_mismatch_session = create_session(root / "audio-endpoint-mismatch");
    add_audio_capture(audio_endpoint_mismatch_session, true, true);
    auto capture_manifest = json::parse(read_text(audio_endpoint_mismatch_session / "audio_manifest.json"));
    capture_manifest["endpoint_id"] = "different-captured-endpoint";
    write_json(audio_endpoint_mismatch_session / "audio_manifest.json", capture_manifest);
    auto endpoint_summary = json::parse(read_text(audio_endpoint_mismatch_session / "session_summary.json"));
    endpoint_summary["audio"]["endpoint_id"] = "different-captured-endpoint";
    write_json(audio_endpoint_mismatch_session / "session_summary.json", endpoint_summary);
    write_audio_checksums(audio_endpoint_mismatch_session, true);
    const auto bad_capture_endpoint = adaptive::manager::validate_session(audio_endpoint_mismatch_session);
    require(!bad_capture_endpoint.passed &&
                has_failure(bad_capture_endpoint, "endpoint_id does not match"),
            "configured and captured audio endpoint mismatch was accepted");

    const auto audio_summary_mismatch_session = create_session(root / "audio-summary-mismatch");
    add_audio_capture(audio_summary_mismatch_session, true, true);
    auto mismatched_summary = json::parse(read_text(audio_summary_mismatch_session / "session_summary.json"));
    mismatched_summary["audio"]["endpoint_id"] = "different-summary-endpoint";
    write_json(audio_summary_mismatch_session / "session_summary.json", mismatched_summary);
    write_audio_checksums(audio_summary_mismatch_session, true);
    const auto bad_audio_summary = adaptive::manager::validate_session(audio_summary_mismatch_session);
    require(!bad_audio_summary.passed &&
                has_failure(bad_audio_summary, "summary audio result"),
            "audio summary-to-capture endpoint mismatch was accepted");

    const auto invalid_audio_config_session = create_session(root / "audio-invalid-config");
    add_audio_capture(invalid_audio_config_session, true, true);
    auto invalid_audio_config = json::parse(read_text(invalid_audio_config_session / "audio_config_snapshot.json"));
    invalid_audio_config["unexpected_field"] = true;
    write_json(invalid_audio_config_session / "audio_config_snapshot.json", invalid_audio_config);
    auto invalid_config_manifest = json::parse(read_text(invalid_audio_config_session / "manifest.json"));
    invalid_config_manifest["audio"]["config_snapshot_sha256"] =
        adaptive::sha256_file(invalid_audio_config_session / "audio_config_snapshot.json");
    write_json(invalid_audio_config_session / "manifest.json", invalid_config_manifest);
    write_audio_checksums(invalid_audio_config_session, true);
    const auto bad_config_parse = adaptive::manager::validate_session(invalid_audio_config_session);
    require(!bad_config_parse.passed &&
                has_failure(bad_config_parse, "audio_config_snapshot.json is invalid"),
            "audio configuration snapshot was not parsed with load_audio_config");

    const auto disabled_audio_session = create_session(root / "audio-disabled");
    add_disabled_audio(disabled_audio_session);
    const auto disabled_audio_result = adaptive::manager::validate_session(disabled_audio_session);
    require(disabled_audio_result.passed && disabled_audio_result.audio_present &&
                !disabled_audio_result.audio_required && !disabled_audio_result.audio_valid,
            "disabled Survey audio compatibility failed");

    const auto legacy_no_audio_session = create_session(root / "audio-legacy-absent");
    const auto legacy_no_audio_result = adaptive::manager::validate_session(legacy_no_audio_session);
    require(legacy_no_audio_result.passed && !legacy_no_audio_result.audio_present,
            "legacy session without an audio contract was rejected");

    const auto optional_session = create_session(root / "audio-optional");
    add_audio_capture(optional_session, false, false);
    const auto optional_result = adaptive::manager::validate_session(optional_session);
    require(optional_result.passed, "optional Survey audio failure invalidated the session");
    require(!optional_result.audio_required && !optional_result.audio_valid,
            "optional Survey audio policy was not applied");

    const auto missing_session = create_session(root / "audio-missing");
    add_audio_capture(missing_session, true, true);
    std::filesystem::remove(missing_session / "audio.wav");
    const std::vector<std::string> missing_names = {
        "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json",
        "controls.jsonl", "states.jsonl", "instructor_marks.jsonl", "session_summary.json",
        "audio_config_snapshot.json", "audio_manifest.json", "audio_timing.jsonl",
    };
    write_checksums(missing_session, missing_session / "checksums.sha256", missing_names);
    const auto missing_result = adaptive::manager::validate_session(missing_session);
    require(!missing_result.passed, "formal session with missing audio.wav was accepted");

    const auto video_session = create_session(root / "video-valid");
    add_video_capture(video_session, true, true);
    const auto video_result = adaptive::manager::validate_session(video_session);
    require(video_result.passed,
            video_result.failures.empty() ? "valid video session failed" : video_result.failures.front());
    require(video_result.video_requested && video_result.video_present && video_result.video_valid &&
            video_result.video_filename == "screen_recording.avi" && video_result.video_size_bytes > 0,
            "valid video result fields are wrong");
    require(read_text(video_session / "checksums.sha256").find("screen_recording.avi") == std::string::npos,
            "large video was included in simulator-side checksums");

    const auto compressed_video_session = create_session(root / "video-v2-ffmpeg-valid");
    add_video_capture_v2(compressed_video_session, VideoV2Outcome::Attached);
    const auto compressed_video_result = adaptive::manager::validate_session(compressed_video_session);
    require(compressed_video_result.passed,
            compressed_video_result.failures.empty() ? "valid schema 2 MP4 session failed"
                                                     : compressed_video_result.failures.front());
    require(compressed_video_result.video_requested && compressed_video_result.video_present &&
                compressed_video_result.video_valid &&
                compressed_video_result.video_filename == "screen_recording.mp4",
            "valid schema 2 MP4 result fields are wrong");
    require(read_text(compressed_video_session / "checksums.sha256").find("screen_recording.mp4") ==
                std::string::npos,
            "compressed video was included in simulator-side checksums");

    const auto fallback_video_session = create_session(root / "video-v2-xplane-valid");
    add_video_capture_v2(fallback_video_session, VideoV2Outcome::Attached,
                         adaptive::VideoBackend::XPlaneAvi);
    const auto fallback_video_result = adaptive::manager::validate_session(fallback_video_session);
    require(fallback_video_result.passed,
            fallback_video_result.failures.empty() ? "valid schema 2 X-Plane fallback session failed"
                                                   : fallback_video_result.failures.front());

    const auto completed_v3_session = create_session(root / "video-v3-completed");
    add_video_capture_v3(completed_v3_session, VideoV3Outcome::Completed);
    const auto completed_v3_result = adaptive::manager::validate_session(completed_v3_session);
    require(completed_v3_result.passed && completed_v3_result.video_usable &&
                completed_v3_result.video_content_validated &&
                completed_v3_result.video_processing_status == "completed" &&
                completed_v3_result.video_filename == "screen_recording.mp4",
            completed_v3_result.failures.empty()
                ? "completed schema 3 native video was not accepted"
                : "completed schema 3 native video failed: " +
                      completed_v3_result.failures.front());

    const auto pending_v3_session = create_session(root / "video-v3-pending");
    add_video_capture_v3(pending_v3_session, VideoV3Outcome::Pending);
    const auto pending_v3_result = adaptive::manager::validate_session(pending_v3_session);
    require(pending_v3_result.passed && pending_v3_result.telemetry_usable &&
                !pending_v3_result.video_usable && pending_v3_result.video_present &&
                pending_v3_result.video_processing_status == "transcoding" &&
                std::find(pending_v3_result.warnings.begin(), pending_v3_result.warnings.end(),
                          "video_processing_pending") != pending_v3_result.warnings.end(),
            "pending schema 3 video did not preserve its usable telemetry and source");

    const auto failed_v3_session = create_session(root / "video-v3-failed");
    add_video_capture_v3(failed_v3_session, VideoV3Outcome::Failed);
    const auto failed_v3_result = adaptive::manager::validate_session(failed_v3_session);
    require(failed_v3_result.passed && !failed_v3_result.video_usable &&
                failed_v3_result.video_present &&
                failed_v3_result.video_processing_status == "failed" &&
                failed_v3_result.video_processing_error == "test transcode failure",
            "failed optional schema 3 video did not preserve its source and diagnostics");

    const auto not_requested_v3_session = create_session(root / "video-v3-not-requested");
    make_video_v3_not_requested(not_requested_v3_session);
    const auto not_requested_v3_result =
        adaptive::manager::validate_session(not_requested_v3_session);
    require(not_requested_v3_result.passed && not_requested_v3_result.telemetry_usable &&
                !not_requested_v3_result.video_requested &&
                !not_requested_v3_result.video_present && !not_requested_v3_result.video_usable,
            not_requested_v3_result.failures.empty()
                ? "unrequested schema 3 video contract was not accepted"
                : not_requested_v3_result.failures.front());

    const auto unvalidated_direct_v3_session =
        create_session(root / "video-v3-direct-unvalidated");
    make_unvalidated_direct_video_v3(unvalidated_direct_v3_session);
    const auto unvalidated_direct_v3_result =
        adaptive::manager::validate_session(unvalidated_direct_v3_session);
    require(!unvalidated_direct_v3_result.passed &&
                !unvalidated_direct_v3_result.video_content_validated &&
                !unvalidated_direct_v3_result.video_usable &&
                has_failure(unvalidated_direct_v3_result, "lacks completed nonblack"),
            "unvalidated schema 3 direct MP4 was accepted as usable video");

    const auto recovery_collector = root / "video-recovery-collector";
    write_text(recovery_collector / "tools/ffmpeg.exe", "test ffmpeg placeholder");
    const auto recovered_v3_session = create_session(recovery_collector / "sessions");
    make_video_v3_recovered_required(recovered_v3_session);
    const auto recovered_v3_result =
        adaptive::manager::validate_session_with_video_recovery(recovered_v3_session);
    require(recovered_v3_result.passed && recovered_v3_result.video_required &&
                recovered_v3_result.video_recovered && recovered_v3_result.video_usable &&
                recovered_v3_result.video_content_validated &&
                recovered_v3_result.video_processing_status == "completed" &&
                recovered_v3_result.video_source_duration_us == 1'000'000 &&
                recovered_v3_result.video_output_duration_us == 1'000'000,
            recovered_v3_result.failures.empty()
                ? "recovered schema 3 video was not promoted to authoritative usable media"
                : recovered_v3_result.failures.front());

    const auto optional_v2_session = create_session(root / "video-v2-optional-invalid");
    add_video_capture_v2(optional_v2_session, VideoV2Outcome::OptionalFailure);
    const auto optional_v2_result = adaptive::manager::validate_session(optional_v2_session);
    require(optional_v2_result.passed && !optional_v2_result.video_present &&
                !optional_v2_result.video_valid,
            "optional schema 2 video failure invalidated the session");

    const auto low_disk_session = create_session(root / "video-v2-low-disk");
    add_video_capture_v2(low_disk_session, VideoV2Outcome::StoppedLowDisk);
    const auto low_disk_result = adaptive::manager::validate_session(low_disk_session);
    require(low_disk_result.passed,
            low_disk_result.failures.empty() ? "graceful low-disk partial MP4 failed validation"
                                             : low_disk_result.failures.front());
    require(low_disk_result.video_present && !low_disk_result.video_valid &&
                low_disk_result.video_status == "stopped_low_disk",
            "low-disk partial MP4 result fields are wrong");
    require(std::find(low_disk_result.warnings.begin(), low_disk_result.warnings.end(),
                      "video_stopped_low_disk") != low_disk_result.warnings.end(),
            "low-disk partial MP4 warning is missing");

    const auto missing_snapshot_session = create_session(root / "video-v2-missing-snapshot");
    add_video_capture_v2(missing_snapshot_session, VideoV2Outcome::Attached);
    std::filesystem::remove(missing_snapshot_session / "video_config_snapshot.json");
    write_video_v2_checksums(missing_snapshot_session, false);
    require(!adaptive::manager::validate_session(missing_snapshot_session).passed,
            "schema 2 video without its configuration snapshot was accepted");

    const auto hash_mismatch_session = create_session(root / "video-v2-config-hash-mismatch");
    add_video_capture_v2(hash_mismatch_session, VideoV2Outcome::Attached);
    auto hash_mismatch_manifest = json::parse(read_text(hash_mismatch_session / "manifest.json"));
    hash_mismatch_manifest["video"]["config_snapshot_sha256"] = std::string(64, '0');
    write_json(hash_mismatch_session / "manifest.json", hash_mismatch_manifest);
    write_video_v2_checksums(hash_mismatch_session);
    require(!adaptive::manager::validate_session(hash_mismatch_session).passed,
            "schema 2 video with a mismatched configuration hash was accepted");

    const auto stop_mismatch_session = create_session(root / "video-v2-stop-mismatch");
    add_video_capture_v2(stop_mismatch_session, VideoV2Outcome::Attached);
    auto stop_mismatch_manifest = json::parse(read_text(stop_mismatch_session / "video_manifest.json"));
    stop_mismatch_manifest["stop_command_issued"] = false;
    write_json(stop_mismatch_session / "video_manifest.json", stop_mismatch_manifest);
    write_video_v2_checksums(stop_mismatch_session);
    require(!adaptive::manager::validate_session(stop_mismatch_session).passed,
            "successful schema 2 video without a stop request was accepted");

    const auto forced_encoder_session = create_session(root / "video-v2-forced-encoder");
    add_video_capture_v2(forced_encoder_session, VideoV2Outcome::Attached);
    auto forced_encoder_manifest = json::parse(read_text(forced_encoder_session / "video_manifest.json"));
    forced_encoder_manifest["graceful_stop"] = false;
    forced_encoder_manifest["forced_termination"] = true;
    write_json(forced_encoder_session / "video_manifest.json", forced_encoder_manifest);
    write_video_v2_checksums(forced_encoder_session);
    require(!adaptive::manager::validate_session(forced_encoder_session).passed,
            "forced FFmpeg termination was accepted as a successful capture");

    const auto missing_partial_session = create_session(root / "video-v2-low-disk-missing-file");
    add_video_capture_v2(missing_partial_session, VideoV2Outcome::StoppedLowDisk);
    std::filesystem::remove(missing_partial_session / "screen_recording.mp4");
    require(!adaptive::manager::validate_session(missing_partial_session).passed,
            "low-disk result with a missing partial-duration MP4 was accepted");

    const auto late_video_mark_session = create_session(root / "video-late-mark");
    add_video_capture(late_video_mark_session, true, true);
    {
        std::ofstream marks(late_video_mark_session / "instructor_marks.jsonl", std::ios::binary | std::ios::app);
        marks << json{{"kind", "video_stop_requested"}, {"t_ms", 2001}}.dump() << '\n';
    }
    const std::vector<std::string> late_video_names = {
        "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json",
        "controls.jsonl", "states.jsonl", "instructor_marks.jsonl", "session_summary.json", "video_manifest.json",
    };
    write_checksums(late_video_mark_session, late_video_mark_session / "checksums.sha256", late_video_names);
    require(!adaptive::manager::validate_session(late_video_mark_session).passed,
            "video Session with a mark after session_end was accepted");

    const auto optional_video_session = create_session(root / "video-optional-invalid");
    add_video_capture(optional_video_session, true, false);
    const auto optional_video_result = adaptive::manager::validate_session(optional_video_session);
    require(optional_video_result.passed && !optional_video_result.video_valid,
            "optional video capture failure invalidated the session");

    const auto broken_video_session = create_session(root / "video-broken");
    add_video_capture(broken_video_session, true, true);
    auto broken_video_manifest = json::parse(read_text(broken_video_session / "video_manifest.json"));
    const auto incorrect_size = broken_video_manifest.at("file_size_bytes").get<std::uintmax_t>() + 1;
    broken_video_manifest["file_size_bytes"] = incorrect_size;
    write_json(broken_video_session / "video_manifest.json", broken_video_manifest);
    auto broken_video_summary = json::parse(read_text(broken_video_session / "session_summary.json"));
    broken_video_summary["video"]["file_size_bytes"] = incorrect_size;
    write_json(broken_video_session / "session_summary.json", broken_video_summary);
    const std::vector<std::string> broken_video_names = {
        "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json",
        "controls.jsonl", "states.jsonl", "instructor_marks.jsonl", "session_summary.json", "video_manifest.json",
    };
    write_checksums(broken_video_session, broken_video_session / "checksums.sha256", broken_video_names);
    require(!adaptive::manager::validate_session(broken_video_session).passed,
            "video size mismatch was accepted");

    const auto signature_session = create_session(root / "video-bad-signature");
    add_video_capture(signature_session, true, true);
    write_text(signature_session / "screen_recording.avi", "not an AVI container");
    const auto bad_signature_size = std::filesystem::file_size(signature_session / "screen_recording.avi");
    auto signature_manifest = json::parse(read_text(signature_session / "video_manifest.json"));
    signature_manifest["file_size_bytes"] = bad_signature_size;
    write_json(signature_session / "video_manifest.json", signature_manifest);
    auto signature_summary = json::parse(read_text(signature_session / "session_summary.json"));
    signature_summary["video"]["file_size_bytes"] = bad_signature_size;
    write_json(signature_session / "session_summary.json", signature_summary);
    write_checksums(signature_session, signature_session / "checksums.sha256", broken_video_names);
    require(!adaptive::manager::validate_session(signature_session).passed,
            "video with an invalid container signature was accepted");

    auto lines = std::vector<std::string>{};
    std::ifstream input(session / "controls.jsonl");
    std::string line;
    while (std::getline(input, line)) lines.push_back(line);
    auto first = json::parse(lines.front());
    first["u"] = json::array({0.1});
    lines.front() = first.dump();
    std::ostringstream broken;
    for (const auto& item : lines) broken << item << '\n';
    write_text(session / "controls.jsonl", broken.str());
    const std::vector<std::string> names = {
        "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json",
        "controls.jsonl", "states.jsonl", "instructor_marks.jsonl", "session_summary.json",
    };
    write_checksums(session, session / "checksums.sha256", names);
    result = adaptive::manager::validate_session(session);
    require(!result.passed, "broken control vector was accepted");
}

}  // namespace

int main() {
    try {
        const auto root = test_root();
        const auto settings = root / "settings";
        require(SetEnvironmentVariableW(L"COPILOT_MANAGER_SETTINGS_DIR", settings.c_str()) != FALSE,
                "failed to isolate manager settings");
        require(adaptive::manager::valid_identifier("school-a.1"), "valid identifier rejected");
        require(!adaptive::manager::valid_identifier("1school"), "invalid identifier accepted");
        test_audio_endpoint_selection();
        test_install(root / "install");
        test_validation(root / "validation");
        SetEnvironmentVariableW(L"COPILOT_MANAGER_SETTINGS_DIR", nullptr);
        std::filesystem::remove_all(root);
        std::cout << "adaptive manager core tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "adaptive manager core tests failed: " << error.what() << '\n';
        return 1;
    }
}
