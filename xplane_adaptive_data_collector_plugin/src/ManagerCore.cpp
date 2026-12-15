#include "ManagerCore.h"

#include "BuildInfo.h"
#include "Sha256.h"
#include "VideoCapture.h"
#include "VideoConfig.h"
#include "VideoTranscoder.h"

#include <nlohmann/json.hpp>
#include <windows.h>
#include <tlhelp32.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace adaptive::manager {
namespace {

using json = nlohmann::json;
constexpr std::size_t kMaximumJsonLineBytes = 4U * 1024U * 1024U;
constexpr std::size_t kMaximumDiagnostics = 100;

std::string path_text(const std::filesystem::path& path) { return path.u8string(); }

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("无法读取文件: " + path_text(path));
    std::ostringstream output;
    output << input.rdbuf();
    if (!input.good() && !input.eof()) throw std::runtime_error("读取文件失败: " + path_text(path));
    return output.str();
}

void write_text_atomic(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    const auto temporary = path.wstring() + L".tmp";
    {
        std::ofstream output(std::filesystem::path(temporary), std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("无法创建文件: " + path_text(path));
        output.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!output) throw std::runtime_error("写入文件失败: " + path_text(path));
    }
    if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(temporary.c_str());
        throw std::runtime_error("无法原子替换文件: " + path_text(path));
    }
}

std::string upper_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return value;
}

bool path_is_safe_relative(const std::filesystem::path& relative) {
    if (relative.empty() || relative.is_absolute() || relative.has_root_path()) return false;
    for (const auto& part : relative) if (part == L"..") return false;
    return true;
}

bool is_under(const std::filesystem::path& root, const std::filesystem::path& candidate) {
    const auto normalized_root = std::filesystem::weakly_canonical(root);
    const auto normalized_candidate = std::filesystem::weakly_canonical(candidate);
    auto root_it = normalized_root.begin();
    auto candidate_it = normalized_candidate.begin();
    for (; root_it != normalized_root.end(); ++root_it, ++candidate_it) {
        if (candidate_it == normalized_candidate.end()) return false;
        if (_wcsicmp(root_it->c_str(), candidate_it->c_str()) != 0) return false;
    }
    return true;
}

struct ChecksumEntry {
    std::string expected;
    std::filesystem::path relative;
};

std::vector<ChecksumEntry> read_checksums(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("缺少校验文件: " + path_text(path));
    std::vector<ChecksumEntry> entries;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.size() < 67 || line[64] != ' ' || line[65] != ' ') {
            throw std::runtime_error("校验文件格式错误");
        }
        const auto hash = line.substr(0, 64);
        if (!std::all_of(hash.begin(), hash.end(), [](unsigned char c) { return std::isxdigit(c) != 0; })) {
            throw std::runtime_error("校验文件包含非法SHA-256");
        }
        auto relative_text = line.substr(66);
        std::replace(relative_text.begin(), relative_text.end(), '/', '\\');
        auto relative = std::filesystem::u8path(relative_text);
        if (!path_is_safe_relative(relative)) throw std::runtime_error("校验文件包含不安全路径");
        entries.push_back({upper_ascii(hash), std::move(relative)});
    }
    if (entries.empty()) throw std::runtime_error("校验文件为空");
    return entries;
}

void verify_checksums(const std::filesystem::path& root, const std::filesystem::path& checksum_file) {
    for (const auto& entry : read_checksums(checksum_file)) {
        const auto path = root / entry.relative;
        if (!is_under(root, path)) throw std::runtime_error("校验路径越出安装包目录");
        if (!std::filesystem::is_regular_file(path)) {
            throw std::runtime_error("安装包缺少文件: " + path_text(entry.relative));
        }
        if (sha256_file(path) != entry.expected) {
            throw std::runtime_error("文件校验失败: " + path_text(entry.relative));
        }
    }
}

std::filesystem::path timestamped_backup(const std::filesystem::path& path) {
    SYSTEMTIME time{};
    GetLocalTime(&time);
    std::wostringstream suffix;
    suffix << L".bak-" << std::setfill(L'0') << std::setw(4) << time.wYear << std::setw(2) << time.wMonth
           << std::setw(2) << time.wDay << L'-' << std::setw(2) << time.wHour << std::setw(2) << time.wMinute
           << std::setw(2) << time.wSecond;
    auto backup = std::filesystem::path(path.wstring() + suffix.str());
    for (int index = 1; std::filesystem::exists(backup); ++index) {
        backup = std::filesystem::path(path.wstring() + suffix.str() + L"-" + std::to_wstring(index));
    }
    return backup;
}

void copy_atomic(const std::filesystem::path& source, const std::filesystem::path& destination,
                 bool backup_existing, std::vector<std::string>* messages) {
    std::filesystem::create_directories(destination.parent_path());
    if (std::filesystem::exists(destination) && sha256_file(source) == sha256_file(destination)) return;
    if (backup_existing && std::filesystem::exists(destination)) {
        const auto backup = timestamped_backup(destination);
        std::filesystem::copy_file(destination, backup);
        messages->push_back("已备份: " + path_text(backup));
    }
    const auto temporary = std::filesystem::path(destination.wstring() + L".tmp");
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    std::filesystem::copy_file(source, temporary, std::filesystem::copy_options::overwrite_existing);
    if (!MoveFileExW(temporary.c_str(), destination.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::filesystem::remove(temporary, ignored);
        throw std::runtime_error("无法安装文件: " + path_text(destination));
    }
}

json read_json(const std::filesystem::path& path) { return json::parse(read_text(path)); }

std::map<std::string, std::string> previous_installed_hashes(const std::filesystem::path& path) {
    std::map<std::string, std::string> hashes;
    if (!std::filesystem::exists(path)) return hashes;
    try {
        const auto manifest = read_json(path);
        if (!manifest.contains("managed_files") || !manifest.at("managed_files").is_object()) return hashes;
        for (auto it = manifest.at("managed_files").begin(); it != manifest.at("managed_files").end(); ++it) {
            if (it.value().is_string()) hashes[it.key()] = it.value().get<std::string>();
        }
    } catch (...) {
    }
    return hashes;
}

std::filesystem::path local_settings_path() {
    wchar_t buffer[32768]{};
    const DWORD override_size = GetEnvironmentVariableW(
        L"COPILOT_MANAGER_SETTINGS_DIR", buffer, static_cast<DWORD>(std::size(buffer)));
    if (override_size > 0 && override_size < std::size(buffer)) {
        return std::filesystem::path(buffer) / "manager_settings.json";
    }
    const DWORD size = GetEnvironmentVariableW(L"LOCALAPPDATA", buffer, static_cast<DWORD>(std::size(buffer)));
    if (size == 0 || size >= std::size(buffer)) return {};
    return std::filesystem::path(buffer) / "CoPilotAdaptiveCollector" / "manager_settings.json";
}

void validate_install_audio_config(const adaptive::AudioConfig& audio) {
    if (audio.schema_version != adaptive::kAudioConfigSchemaVersion ||
        audio.sample_rate_hz != 16'000 || audio.channels != 1) {
        throw std::runtime_error(
            "The microphone configuration must use schema 1, PCM16 mono at 16000 Hz");
    }
    if (audio.endpoint_id.size() > 2048) {
        throw std::runtime_error("The microphone endpoint ID is too long");
    }
    if (audio.enabled && audio.endpoint_id.empty()) {
        throw std::runtime_error(
            "Select and test a microphone before enabling synchronized audio");
    }
    std::string possible_index = audio.endpoint_id;
    if (possible_index.size() >= 2 && possible_index.front() == '[' &&
        possible_index.back() == ']') {
        possible_index = possible_index.substr(1, possible_index.size() - 2);
    }
    if (!possible_index.empty() &&
        std::all_of(possible_index.begin(), possible_index.end(), [](unsigned char character) {
            return character >= '0' && character <= '9';
        })) {
        throw std::runtime_error(
            "The microphone endpoint must be a full Windows endpoint ID, not a list index");
    }
}

bool is_legacy_v04_default_video_config(const adaptive::VideoConfig& config) {
    return config.schema_version == adaptive::kVideoConfigSchemaVersion &&
           config.enabled && !config.required_in_formal &&
           config.backend == adaptive::VideoBackend::Ffmpeg &&
           config.ffmpeg_relative_path == std::filesystem::path("tools") / "ffmpeg.exe" &&
           config.capture_target == adaptive::VideoCaptureTarget::XPlaneWindow &&
           config.encoder == adaptive::VideoEncoder::Libx264 &&
           config.frame_rate_hz == 10 && config.max_width_px == 1'280 &&
           config.bitrate_kbps == 1'200 && config.stop_timeout_ms == 10'000 &&
           config.startup_probe_ms == 100 && config.minimum_free_space_mb == 2'048 &&
           !config.draw_mouse;
}

void add_failure(ValidationResult* result, std::string message) {
    if (result->failures.size() < kMaximumDiagnostics) result->failures.push_back(std::move(message));
}

std::optional<json> read_json_checked(const std::filesystem::path& path, const char* label,
                                      ValidationResult* result) {
    try { return read_json(path); }
    catch (const std::exception& error) {
        add_failure(result, std::string(label) + "不是有效JSON: " + error.what());
        return std::nullopt;
    }
}

std::optional<double> median(std::vector<double> values) {
    if (values.empty()) return std::nullopt;
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    if (values.size() % 2 != 0) return *middle;
    const auto lower = *std::max_element(values.begin(), middle);
    return (lower + *middle) / 2.0;
}

bool json_number_is_finite(const json& value, double* number) {
    if (!value.is_number()) return false;
    *number = value.get<double>();
    return std::isfinite(*number);
}

std::set<std::string> checksum_names(const std::filesystem::path& checksum_file) {
    std::set<std::string> names;
    for (const auto& entry : read_checksums(checksum_file)) {
        names.insert(entry.relative.generic_u8string());
    }
    return names;
}

struct WavInfo {
    std::uint16_t format = 0;
    std::uint16_t channels = 0;
    std::uint32_t sample_rate_hz = 0;
    std::uint16_t bits_per_sample = 0;
    std::uint16_t block_align = 0;
    std::uint32_t data_bytes = 0;
    std::uint64_t frames = 0;
};

std::uint16_t read_u16_le(const std::array<unsigned char, 44>& bytes, std::size_t offset) {
    return static_cast<std::uint16_t>(bytes[offset]) |
           static_cast<std::uint16_t>(bytes[offset + 1]) << 8U;
}

std::uint32_t read_u32_le(const std::array<unsigned char, 44>& bytes, std::size_t offset) {
    return static_cast<std::uint32_t>(bytes[offset]) |
           static_cast<std::uint32_t>(bytes[offset + 1]) << 8U |
           static_cast<std::uint32_t>(bytes[offset + 2]) << 16U |
           static_cast<std::uint32_t>(bytes[offset + 3]) << 24U;
}

std::optional<WavInfo> validate_wav(const std::filesystem::path& path, ValidationResult* result,
                                    bool allow_empty = false) {
    std::ifstream input(path, std::ios::binary);
    std::array<unsigned char, 44> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (input.gcount() != static_cast<std::streamsize>(bytes.size())) {
        add_failure(result, "audio.wav is shorter than the PCM WAV header");
        return std::nullopt;
    }
    if (std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVEfmt ", 8) != 0 ||
        std::memcmp(bytes.data() + 36, "data", 4) != 0) {
        add_failure(result, "audio.wav does not use the expected canonical WAV layout");
        return std::nullopt;
    }
    const auto file_bytes = std::filesystem::file_size(path);
    const auto riff_bytes = read_u32_le(bytes, 4);
    WavInfo info;
    info.format = read_u16_le(bytes, 20);
    info.channels = read_u16_le(bytes, 22);
    info.sample_rate_hz = read_u32_le(bytes, 24);
    info.block_align = read_u16_le(bytes, 32);
    info.bits_per_sample = read_u16_le(bytes, 34);
    info.data_bytes = read_u32_le(bytes, 40);
    if (read_u32_le(bytes, 16) != 16 || info.format != 1 || info.channels != 1 ||
        info.sample_rate_hz != 16'000 || info.bits_per_sample != 16 || info.block_align != 2) {
        add_failure(result, "audio.wav must be PCM16 mono at 16000 Hz");
        return std::nullopt;
    }
    if (file_bytes != static_cast<std::uint64_t>(info.data_bytes) + 44U ||
        static_cast<std::uint64_t>(riff_bytes) + 8U != file_bytes ||
        info.data_bytes % info.block_align != 0) {
        add_failure(result, "audio.wav size fields are inconsistent");
        return std::nullopt;
    }
    info.frames = info.data_bytes / info.block_align;
    if (info.frames == 0 && !allow_empty) {
        add_failure(result, "audio.wav contains no audio frames");
        return std::nullopt;
    }
    return info;
}

std::uint64_t validate_audio_timing(const std::filesystem::path& path, std::uint64_t frames,
                                    ValidationResult* result, bool allow_empty = false) {
    std::ifstream input(path, std::ios::binary);
    std::string line;
    std::uint64_t anchors = 0;
    std::uint64_t previous_sample = 0;
    std::int64_t previous_elapsed = -1;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.size() > kMaximumJsonLineBytes) {
            add_failure(result, "audio_timing.jsonl contains an oversized record");
            break;
        }
        try {
            const auto anchor = json::parse(line);
            if (!anchor.contains("sample_index") || !anchor.at("sample_index").is_number_unsigned() ||
                !anchor.contains("elapsed_us") || !anchor.at("elapsed_us").is_number_integer() ||
                !anchor.contains("t_ms") || !anchor.at("t_ms").is_number_integer()) {
                add_failure(result, "audio_timing.jsonl contains an invalid timing anchor");
                break;
            }
            const auto sample = anchor.at("sample_index").get<std::uint64_t>();
            const auto elapsed = anchor.at("elapsed_us").get<std::int64_t>();
            if ((anchors == 0 && sample != 0) || sample >= frames ||
                (anchors > 0 && sample <= previous_sample) ||
                elapsed < 0 || (anchors > 0 && elapsed <= previous_elapsed)) {
                add_failure(result, "audio timing anchors are not strictly ordered or in range");
                break;
            }
            previous_sample = sample;
            previous_elapsed = elapsed;
            ++anchors;
        } catch (const std::exception&) {
            add_failure(result, "audio_timing.jsonl contains invalid JSON");
            break;
        }
    }
    if (anchors == 0 && !(allow_empty && frames == 0)) {
        add_failure(result, "audio_timing.jsonl contains no timing anchors");
    }
    return anchors;
}

void add_warning(ValidationResult* result, const std::string& warning) {
    if (std::find(result->warnings.begin(), result->warnings.end(), warning) == result->warnings.end()) {
        result->warnings.push_back(warning);
    }
}

void validate_audio_files(const std::filesystem::path& session, const json& manifest,
                          const json& summary, const std::set<std::string>& checksummed,
                          ValidationResult* result) {
    if (!manifest.contains("audio")) return;
    result->audio_present = true;
    if (!manifest.at("audio").is_object()) {
        add_failure(result, "manifest audio field must be an object");
        return;
    }
    const auto& spec = manifest.at("audio");
    const int audio_manifest_schema = spec.value("audio_schema_version", 0);
    const int audio_config_schema = spec.value("config_schema_version", audio_manifest_schema);
    const bool valid_spec =
        (audio_manifest_schema == 1 || audio_manifest_schema == 2) &&
        audio_config_schema == adaptive::kAudioConfigSchemaVersion &&
        spec.contains("enabled") && spec.at("enabled").is_boolean() &&
        spec.contains("required") && spec.at("required").is_boolean() &&
        spec.value("sample_format", std::string{}) == "pcm_s16le" &&
        spec.value("sample_rate_hz", 0U) == 16'000 &&
        spec.value("channels", 0U) == 1U &&
        spec.contains("endpoint_id") && spec.at("endpoint_id").is_string() &&
        spec.contains("config_snapshot_sha256") && spec.at("config_snapshot_sha256").is_string();
    if (!valid_spec) {
        add_failure(result, "manifest contains an unsupported audio schema or format");
        return;
    }
    const bool enabled = spec.at("enabled").get<bool>();
    result->audio_required = result->mode == "formal" || spec.at("required").get<bool>();
    const auto sample_rate_hz = spec.at("sample_rate_hz").get<std::uint32_t>();
    const auto channels = spec.at("channels").get<std::uint16_t>();
    const auto configured_endpoint_id = spec.at("endpoint_id").get<std::string>();

    const auto config_path = session / "audio_config_snapshot.json";
    std::optional<adaptive::AudioConfig> audio_config;
    if (!std::filesystem::is_regular_file(config_path)) {
        add_failure(result, "audio_config_snapshot.json is missing");
    } else {
        if (checksummed.find("audio_config_snapshot.json") == checksummed.end()) {
            add_failure(result, "audio_config_snapshot.json is not covered by checksums.sha256");
        }
        const auto expected = spec.value("config_snapshot_sha256", std::string{});
        if (expected.empty() || sha256_file(config_path) != expected) {
            add_failure(result, "audio configuration snapshot hash does not match manifest");
        }
        try {
            audio_config = adaptive::load_audio_config(config_path);
            if (audio_config->schema_version != audio_config_schema ||
                audio_config->enabled != enabled ||
                audio_config->sample_rate_hz != sample_rate_hz ||
                audio_config->channels != channels ||
                audio_config->endpoint_id != configured_endpoint_id) {
                add_failure(result, "manifest audio settings do not match audio_config_snapshot.json");
            }
        } catch (const std::exception& error) {
            add_failure(result, std::string("audio_config_snapshot.json is invalid: ") + error.what());
        }
    }

    const auto validate_summary_config = [&](const json& summary_audio) {
        bool matches = true;
        if (summary_audio.contains("enabled")) {
            matches = summary_audio.at("enabled").is_boolean() &&
                      summary_audio.at("enabled").get<bool>() == enabled && matches;
        }
        if (summary_audio.contains("sample_rate_hz")) {
            matches = summary_audio.at("sample_rate_hz").is_number_integer() &&
                      summary_audio.at("sample_rate_hz").get<std::uint32_t>() == sample_rate_hz && matches;
        }
        if (summary_audio.contains("channels")) {
            matches = summary_audio.at("channels").is_number_integer() &&
                      summary_audio.at("channels").get<std::uint16_t>() == channels && matches;
        }
        if (!matches) {
            add_failure(result, "session summary audio settings do not match the audio configuration");
        }
    };

    if (!enabled) {
        if (summary.contains("audio") && summary.at("audio").is_object()) {
            validate_summary_config(summary.at("audio"));
        }
        if (result->audio_required) add_failure(result, "formal session has audio disabled");
        else add_warning(result, "audio_not_recorded");
        return;
    }

    const auto audio_manifest_path = session / "audio_manifest.json";
    if (!std::filesystem::is_regular_file(audio_manifest_path)) {
        add_failure(result, "audio_manifest.json is missing");
        return;
    }
    if (checksummed.find("audio_manifest.json") == checksummed.end()) {
        add_failure(result, "audio_manifest.json is not covered by checksums.sha256");
    }
    const auto capture_value = read_json_checked(audio_manifest_path, "audio_manifest.json", result);
    if (!capture_value.has_value() || !capture_value->is_object()) return;
    const auto& capture = *capture_value;
    const int capture_schema_version = capture.value("schema_version", 0);
    const bool current_capture_schema = capture_schema_version == 2;
    const bool valid_capture_shape =
        (capture_schema_version == 1 || current_capture_schema) &&
        capture_schema_version == audio_manifest_schema &&
        capture.contains("attempted") && capture.at("attempted").is_boolean() &&
        capture.contains("capture_valid") && capture.at("capture_valid").is_boolean() &&
        capture.contains("failed") && capture.at("failed").is_boolean() &&
        capture.contains("endpoint_id") && capture.at("endpoint_id").is_string() &&
        capture.contains("endpoint_name") && capture.at("endpoint_name").is_string() &&
        capture.value("sample_format", std::string{}) == "pcm_s16le" &&
        capture.value("sample_rate_hz", 0U) == sample_rate_hz &&
        capture.value("channels", 0U) == channels &&
        capture.contains("frames") && capture.at("frames").is_number_unsigned() &&
        capture.contains("discontinuities") && capture.at("discontinuities").is_number_unsigned() &&
        capture.contains("timestamp_errors") && capture.at("timestamp_errors").is_number_unsigned();
    double declared_coverage_ratio = 0.0;
    const bool valid_current_shape = !current_capture_schema ||
        (capture.contains("reconnecting") && capture.at("reconnecting").is_boolean() &&
         capture.contains("header_finalized") && capture.at("header_finalized").is_boolean() &&
         capture.contains("captured_frames") && capture.at("captured_frames").is_number_unsigned() &&
         capture.contains("gap_frames") && capture.at("gap_frames").is_number_unsigned() &&
         capture.contains("requested_duration_us") && capture.at("requested_duration_us").is_number_unsigned() &&
         capture.contains("actual_duration_us") && capture.at("actual_duration_us").is_number_unsigned() &&
         capture.contains("coverage_ratio") &&
             json_number_is_finite(capture.at("coverage_ratio"), &declared_coverage_ratio) &&
         capture.contains("reconnect_attempts") && capture.at("reconnect_attempts").is_number_unsigned() &&
         capture.contains("reconnect_successes") && capture.at("reconnect_successes").is_number_unsigned() &&
         capture.contains("reconnect_failures") && capture.at("reconnect_failures").is_number_unsigned() &&
         capture.contains("reconnect_gap_count") && capture.at("reconnect_gap_count").is_number_unsigned() &&
         capture.contains("reconnect_gap_duration_us") &&
             capture.at("reconnect_gap_duration_us").is_number_unsigned() &&
         capture.contains("last_reconnect_error") && capture.at("last_reconnect_error").is_string() &&
         capture.contains("terminal_error") && capture.at("terminal_error").is_string());
    if (!valid_capture_shape || !valid_current_shape) {
        add_failure(result, "audio_manifest.json format does not match manifest");
        return;
    }
    const bool capture_valid = capture.at("capture_valid").get<bool>();
    const auto legacy_endpoint_id = capture.at("endpoint_id").get<std::string>();
    const auto requested_endpoint_id =
        capture.value("requested_endpoint_id", configured_endpoint_id);
    const auto actual_endpoint_id =
        capture.value("actual_endpoint_id", legacy_endpoint_id);
    result->audio_valid = capture_valid;
    result->audio_endpoint_name = capture.at("endpoint_name").get<std::string>();
    result->audio_sample_rate_hz = sample_rate_hz;
    result->audio_channels = channels;
    result->audio_frames = capture.at("frames").get<std::uint64_t>();
    result->audio_captured_frames = result->audio_frames;
    if (current_capture_schema) {
        result->audio_header_finalized = capture.at("header_finalized").get<bool>();
        result->audio_captured_frames = capture.at("captured_frames").get<std::uint64_t>();
        result->audio_gap_frames = capture.at("gap_frames").get<std::uint64_t>();
        result->audio_coverage_ratio = declared_coverage_ratio;
        result->audio_device_coverage_ratio = declared_coverage_ratio;
        result->audio_reconnect_attempts = capture.at("reconnect_attempts").get<std::uint32_t>();
        result->audio_reconnect_successes = capture.at("reconnect_successes").get<std::uint32_t>();
        result->audio_reconnect_failures = capture.at("reconnect_failures").get<std::uint32_t>();
        result->audio_reconnect_gap_count = capture.at("reconnect_gap_count").get<std::uint64_t>();
        result->audio_reconnect_gap_duration_us =
            capture.at("reconnect_gap_duration_us").get<std::uint64_t>();
        result->audio_last_reconnect_error = capture.at("last_reconnect_error").get<std::string>();
        result->audio_terminal_error = capture.at("terminal_error").get<std::string>();

        const auto requested_duration_us = capture.at("requested_duration_us").get<std::uint64_t>();
        const auto actual_duration_us = capture.at("actual_duration_us").get<std::uint64_t>();
        const auto expected_actual_duration_us = sample_rate_hz == 0 ? 0ULL :
            result->audio_frames * 1'000'000ULL / sample_rate_hz;
        const auto duration_error = actual_duration_us > expected_actual_duration_us
            ? actual_duration_us - expected_actual_duration_us
            : expected_actual_duration_us - actual_duration_us;
        const auto requested_frames = requested_duration_us * sample_rate_hz / 1'000'000ULL;
        const double expected_device_coverage = requested_frames == 0 ? 1.0 :
            (std::min)(1.0, static_cast<double>(result->audio_captured_frames) /
                               static_cast<double>(requested_frames));
        result->audio_timeline_coverage_ratio = requested_frames == 0 ? 1.0 :
            (std::min)(1.0, static_cast<double>(result->audio_frames) /
                               static_cast<double>(requested_frames));
        if (result->audio_frames != result->audio_captured_frames + result->audio_gap_frames ||
            duration_error > (1'000'000ULL / sample_rate_hz + 1ULL) ||
            declared_coverage_ratio < 0.0 || declared_coverage_ratio > 1.0 ||
            std::abs(declared_coverage_ratio - expected_device_coverage) > 1e-6 ||
            result->audio_reconnect_successes + result->audio_reconnect_failures >
                result->audio_reconnect_attempts ||
            result->audio_reconnect_gap_count > result->audio_reconnect_successes) {
            add_failure(result, "audio reconnect and coverage metrics are internally inconsistent");
        }
        if (!result->audio_header_finalized) {
            add_failure(result, "audio WAV header was not finalized");
        }
    }
    if (requested_endpoint_id != configured_endpoint_id) {
        add_failure(result,
                    "audio_manifest.json requested_endpoint_id does not match audio configuration");
    }
    if (capture.contains("actual_endpoint_id") && legacy_endpoint_id != actual_endpoint_id) {
        add_failure(result, "audio_manifest.json endpoint_id does not match actual_endpoint_id");
    }
    if (capture_valid && actual_endpoint_id.empty()) {
        add_failure(result, "valid audio capture has no actual endpoint_id");
    } else if (!configured_endpoint_id.empty() && !actual_endpoint_id.empty() &&
        actual_endpoint_id != configured_endpoint_id) {
        add_failure(result, "audio_manifest.json endpoint_id does not match audio_config_snapshot.json");
    }

    const std::array<const char*, 6> activity_fields = {
        "overall_rms", "activity_window_count", "active_window_count",
        "active_duration_ms", "active_fraction", "speech_activity_detected",
    };
    const bool has_activity_metrics = std::any_of(
        activity_fields.begin(), activity_fields.end(),
        [&](const char* field) { return capture.contains(field); });
    bool coherent_activity_metrics = false;
    if (has_activity_metrics) {
        double overall_rms = 0.0;
        double active_fraction = 0.0;
        const bool valid_shape =
            std::all_of(activity_fields.begin(), activity_fields.end(),
                        [&](const char* field) { return capture.contains(field); }) &&
            json_number_is_finite(capture.at("overall_rms"), &overall_rms) &&
            capture.at("activity_window_count").is_number_unsigned() &&
            capture.at("active_window_count").is_number_unsigned() &&
            capture.at("active_duration_ms").is_number_unsigned() &&
            json_number_is_finite(capture.at("active_fraction"), &active_fraction) &&
            capture.at("speech_activity_detected").is_boolean();
        if (!valid_shape) {
            add_failure(result, "audio activity metrics are incomplete or malformed");
        } else {
            const auto window_count = capture.at("activity_window_count").get<std::uint64_t>();
            const auto active_count = capture.at("active_window_count").get<std::uint64_t>();
            const auto active_duration_ms = capture.at("active_duration_ms").get<std::uint64_t>();
            const auto speech_detected = capture.at("speech_activity_detected").get<bool>();
            const auto frames_per_window =
                static_cast<std::uint64_t>(sample_rate_hz) * adaptive::kAudioActivityWindowMs / 1'000U;
            const double expected_fraction = window_count == 0
                                                 ? 0.0
                                                 : static_cast<double>(active_count) /
                                                       static_cast<double>(window_count);
            coherent_activity_metrics =
                overall_rms >= 0.0 && overall_rms <= 1.0 &&
                active_fraction >= 0.0 && active_fraction <= 1.0 &&
                active_count <= window_count && frames_per_window > 0 &&
                window_count == result->audio_frames / frames_per_window &&
                active_duration_ms == active_count * adaptive::kAudioActivityWindowMs &&
                std::abs(active_fraction - expected_fraction) <= 1e-9 &&
                speech_detected ==
                    adaptive::audio_speech_activity_detected(window_count, active_count);
            if (!coherent_activity_metrics) {
                add_failure(result, "audio activity metrics are internally inconsistent");
            } else {
                result->audio_activity_metrics_present = true;
                result->audio_overall_rms = overall_rms;
                result->audio_activity_window_count = window_count;
                result->audio_active_window_count = active_count;
                result->audio_active_duration_ms = active_duration_ms;
                result->audio_active_fraction = active_fraction;
                result->audio_speech_activity_detected = speech_detected;
            }
        }
    }

    if (!summary.contains("audio") || !summary.at("audio").is_object()) {
        add_failure(result, "session_summary.json is missing audio results");
    } else {
        const auto& summary_audio = summary.at("audio");
        validate_summary_config(summary_audio);
        bool summary_matches =
            summary_audio.contains("capture_valid") && summary_audio.at("capture_valid").is_boolean() &&
            summary_audio.at("capture_valid").get<bool>() == capture_valid &&
            summary_audio.contains("frames") && summary_audio.at("frames").is_number_unsigned() &&
            summary_audio.at("frames").get<std::uint64_t>() == result->audio_frames &&
            summary_audio.contains("endpoint_id") && summary_audio.at("endpoint_id").is_string() &&
            summary_audio.at("endpoint_id").get<std::string>() == actual_endpoint_id;
        for (const auto* field : {"attempted", "failed", "endpoint_name", "first_elapsed_us",
                                  "last_elapsed_us", "discontinuities", "startup_discontinuities_ignored",
                                  "timestamp_errors", "silent_packets", "peak_level", "signal_detected",
                                  "overall_rms", "activity_window_count", "active_window_count",
                                  "active_duration_ms", "active_fraction", "speech_activity_detected",
                                  "reconnecting", "header_finalized", "captured_frames", "gap_frames",
                                  "requested_duration_us", "actual_duration_us", "coverage_ratio",
                                  "reconnect_attempts", "reconnect_successes", "reconnect_failures",
                                  "reconnect_gap_count", "reconnect_gap_duration_us",
                                  "last_reconnect_error", "terminal_error",
                                  "requested_endpoint_id", "actual_endpoint_id",
                                  "error"}) {
            if (summary_audio.contains(field) &&
                (!capture.contains(field) || summary_audio.at(field) != capture.at(field))) {
                summary_matches = false;
            }
        }
        if (has_activity_metrics) {
            for (const auto* field : activity_fields) {
                if (!summary_audio.contains(field) || summary_audio.at(field) != capture.at(field)) {
                    summary_matches = false;
                }
            }
        }
        if (!summary_matches) {
            add_failure(result, "session summary audio result does not match audio_manifest.json");
        }
    }

    if (capture_valid &&
        (!capture.at("attempted").get<bool>() || capture.at("failed").get<bool>() ||
         result->audio_endpoint_name.empty() ||
         (!current_capture_schema && capture.at("discontinuities").get<std::uint64_t>() != 0) ||
         capture.at("timestamp_errors").get<std::uint64_t>() != 0 ||
         (current_capture_schema &&
          (capture.at("reconnecting").get<bool>() || !result->audio_header_finalized ||
           !result->audio_terminal_error.empty())))) {
        add_failure(result, "audio_manifest.json contradicts capture_valid=true");
    }
    if (coherent_activity_metrics && !result->audio_speech_activity_detected) {
        add_warning(result, "audio_activity_missing");
    }

    const auto wav_path = session / "audio.wav";
    const auto timing_path = session / "audio_timing.jsonl";
    const bool files_expected = capture_valid || current_capture_schema;
    if (files_expected) {
        for (const auto* name : {"audio.wav", "audio_timing.jsonl"}) {
            if (!std::filesystem::is_regular_file(session / name)) {
                add_failure(result, std::string(name) + " is missing");
            } else if (checksummed.find(name) == checksummed.end()) {
                add_failure(result, std::string(name) + " is not covered by checksums.sha256");
            }
        }
    }
    if (std::filesystem::is_regular_file(wav_path)) {
        const auto wav = validate_wav(wav_path, result, current_capture_schema && !capture_valid);
        if (wav.has_value()) {
            if (wav->frames != result->audio_frames ||
                wav->sample_rate_hz != result->audio_sample_rate_hz ||
                wav->channels != result->audio_channels) {
                add_failure(result, "audio WAV metadata does not match audio_manifest.json");
            }
            result->audio_duration_s = static_cast<double>(wav->frames) / wav->sample_rate_hz;
            if (std::filesystem::is_regular_file(timing_path)) {
                (void)validate_audio_timing(timing_path, wav->frames, result,
                                            current_capture_schema && !capture_valid);
            }
        }
    }
    if (!capture_valid) {
        if (result->audio_required) add_failure(result, "required audio capture is invalid");
        else add_warning(result, "audio_capture_invalid");
    }
}

void validate_video_files(const std::filesystem::path& session, const json& manifest,
                          const json& summary, const std::set<std::string>& checksummed,
                          ValidationResult* result) {
    if (!manifest.contains("video")) return;
    if (!manifest.at("video").is_object()) {
        add_failure(result, "manifest video field must be an object");
        return;
    }
    const auto& spec = manifest.at("video");
    const int schema_version = spec.value("video_schema_version", 0);
    if ((schema_version < 1 || schema_version > 3) ||
        !spec.contains("requested") || !spec.at("requested").is_boolean() ||
        !spec.contains("required") || !spec.at("required").is_boolean() ||
        spec.value("integrity", std::string{}) != "unhashed_large_media") {
        add_failure(result, "manifest contains an unsupported video schema");
        return;
    }
    result->video_requested = spec.at("requested").get<bool>();
    const bool required = spec.at("required").get<bool>();
    result->video_required = required;
    const bool current_schema = schema_version >= 2;
    const bool processing_schema = schema_version == 3;
    std::string backend = "xplane_avi";
    std::optional<adaptive::VideoConfig> video_config;

    if (!current_schema) {
        if (spec.value("command", std::string{}) != "sim/operation/video_record_toggle") {
            add_failure(result, "legacy manifest video command is unsupported");
            return;
        }
    } else {
        backend = spec.value("backend", std::string{});
        const bool backend_supported = backend == "ffmpeg" || backend == "xplane_avi";
        const bool command_matches =
            (backend == "ffmpeg" && spec.contains("command") && spec.at("command").is_null()) ||
            (backend == "xplane_avi" &&
             spec.value("command", std::string{}) == "sim/operation/video_record_toggle");
        if (!backend_supported || !command_matches ||
            !spec.contains("enabled") || !spec.at("enabled").is_boolean()) {
            add_failure(result, "manifest contains an unsupported video backend contract");
        }

        const auto config_path = session / "video_config_snapshot.json";
        if (!std::filesystem::is_regular_file(config_path)) {
            add_failure(result, "video_config_snapshot.json is missing");
        } else {
            if (checksummed.find("video_config_snapshot.json") == checksummed.end()) {
                add_failure(result, "video_config_snapshot.json is not covered by checksums.sha256");
            }
            const auto expected_hash = spec.value("config_snapshot_sha256", std::string{});
            if (expected_hash.empty() || sha256_file(config_path) != expected_hash) {
                add_failure(result, "video configuration snapshot hash does not match manifest");
            }
            try {
                video_config = adaptive::load_video_config(config_path);
                const auto& config = *video_config;
                const bool config_matches =
                    adaptive::video_backend_name(config.backend) == backend &&
                    spec.at("enabled").get<bool>() == config.enabled &&
                    spec.value("capture_target", std::string{}) ==
                        adaptive::video_capture_target_name(config.capture_target) &&
                    spec.value("encoder", std::string{}) == adaptive::video_encoder_name(config.encoder) &&
                    spec.value("frame_rate_hz", 0U) == config.frame_rate_hz &&
                    spec.value("max_width_px", 0U) == config.max_width_px &&
                    spec.value("bitrate_kbps", 0U) == config.bitrate_kbps;
                if (!config_matches) {
                    add_failure(result, "manifest video settings do not match video_config_snapshot.json");
                }
            } catch (const std::exception& error) {
                add_failure(result, std::string("video_config_snapshot.json is invalid: ") + error.what());
            }
        }
    }

    const auto video_manifest_path = session / "video_manifest.json";
    if (!std::filesystem::is_regular_file(video_manifest_path)) {
        add_failure(result, "video_manifest.json is missing");
        return;
    }
    if (checksummed.find("video_manifest.json") == checksummed.end()) {
        add_failure(result, "video_manifest.json is not covered by checksums.sha256");
    }
    const auto capture_value = read_json_checked(video_manifest_path, "video_manifest.json", result);
    if (!capture_value.has_value() || !capture_value->is_object()) return;
    const auto& capture = *capture_value;
    if (capture.value("schema_version", 0) != schema_version ||
        !capture.contains("requested") || !capture.at("requested").is_boolean() ||
        !capture.contains("required") || !capture.at("required").is_boolean() ||
        !capture.contains("capture_valid") || !capture.at("capture_valid").is_boolean() ||
        capture.at("requested").get<bool>() != result->video_requested ||
        capture.at("required").get<bool>() != required) {
        add_failure(result, "video_manifest.json does not match the manifest video contract");
        return;
    }
    if (!current_schema) {
        if (capture.value("command", std::string{}) != "sim/operation/video_record_toggle") {
            add_failure(result, "legacy video_manifest.json command is unsupported");
        }
    } else {
        const bool command_matches =
            (backend == "ffmpeg" && capture.contains("command") && capture.at("command").is_null()) ||
            (backend == "xplane_avi" &&
             capture.value("command", std::string{}) == "sim/operation/video_record_toggle");
        const auto snapshot_hash = spec.value("config_snapshot_sha256", std::string{});
        if (capture.value("backend", std::string{}) != backend || !command_matches ||
            capture.value("config_snapshot_sha256", std::string{}) != snapshot_hash) {
            add_failure(result, "video_manifest.json backend or configuration hash does not match manifest");
        }
        if (video_config.has_value()) {
            const auto& config = *video_config;
            if (capture.value("capture_target", std::string{}) !=
                    adaptive::video_capture_target_name(config.capture_target) ||
                capture.value("encoder", std::string{}) != adaptive::video_encoder_name(config.encoder) ||
                capture.value("frame_rate_hz", 0U) != config.frame_rate_hz ||
                capture.value("max_width_px", 0U) != config.max_width_px ||
                capture.value("bitrate_kbps", 0U) != config.bitrate_kbps) {
                add_failure(result, "video_manifest.json settings do not match video configuration snapshot");
            }
        }
    }
    if (!capture.contains("integrity") || !capture.at("integrity").is_object() ||
        capture.at("integrity").value("method", std::string{}) != "runtime_size_only" ||
        !capture.at("integrity").contains("sha256") || !capture.at("integrity").at("sha256").is_null()) {
        add_failure(result, "video_manifest.json has an unsupported large-media integrity declaration");
    }
    if (!capture.contains("alignment") || !capture.at("alignment").is_object() ||
        capture.at("alignment").value("method", std::string{}) != "visible_sync_marker_manual" ||
        capture.at("alignment").value("automatic", true)) {
        add_failure(result, "video_manifest.json has an unsupported or misleading alignment declaration");
    }

    if (processing_schema) {
        if (!capture.contains("source_capture_valid") ||
            !capture.at("source_capture_valid").is_boolean() ||
            !capture.contains("content_valid") || !capture.at("content_valid").is_boolean() ||
            !capture.contains("processing") || !capture.at("processing").is_object() ||
            !capture.contains("content_validation") ||
            !capture.at("content_validation").is_object()) {
            add_failure(result, "schema 3 video processing contract is incomplete");
            return;
        }

        const bool declared_capture_valid = capture.at("capture_valid").get<bool>();
        const bool declared_content_valid = capture.at("content_valid").get<bool>();
        const bool source_capture_valid = capture.at("source_capture_valid").get<bool>();
        const auto& declared_processing = capture.at("processing");
        const auto& declared_content = capture.at("content_validation");
        const std::string declared_processing_status =
            declared_processing.value("status", std::string{});
        result->video_status = capture.value("status", std::string{});
        result->video_filename = capture.value("stored_filename", std::string{});
        result->video_processing_status = declared_processing_status;
        result->video_processing_error = capture.value("error", std::string{});
        if (capture.contains("file_size_bytes") && capture.at("file_size_bytes").is_number_unsigned()) {
            result->video_size_bytes = capture.at("file_size_bytes").get<std::uintmax_t>();
        } else {
            add_failure(result, "video_manifest.json has an invalid file_size_bytes value");
        }

        const auto validate_media = [&](const std::string& filename, std::uintmax_t declared_size,
                                        const std::string& declared_container,
                                        const std::string& required_container) -> bool {
            const auto relative = std::filesystem::u8path(filename);
            if (!path_is_safe_relative(relative) || relative != relative.filename() ||
                filename.rfind("screen_recording.", 0) != 0) {
                add_failure(result, "video stored_filename is not a safe supported basename");
                return false;
            }
            const auto path = session / relative;
            if (!std::filesystem::is_regular_file(path)) {
                add_failure(result, "attached video file is missing");
                return false;
            }
            std::error_code size_error;
            const auto actual_size = std::filesystem::file_size(path, size_error);
            if (size_error || actual_size == 0 ||
                (declared_size != 0 && actual_size != declared_size)) {
                add_failure(result, "attached video size does not match video metadata");
                return false;
            }
            const auto container = adaptive::detect_video_container(path);
            if (!container.has_value() ||
                (!declared_container.empty() && *container != declared_container) ||
                (!required_container.empty() && *container != required_container)) {
                add_failure(result, "attached video container signature does not match its declaration");
                return false;
            }
            result->video_present = true;
            result->video_size_bytes = actual_size;
            return true;
        };

        if (!summary.contains("video") || !summary.at("video").is_object()) {
            add_failure(result, "session_summary.json is missing video results");
        } else {
            const auto& summary_video = summary.at("video");
            if (summary_video.value("requested", !result->video_requested) != result->video_requested ||
                summary_video.value("capture_valid", !declared_capture_valid) != declared_capture_valid ||
                summary_video.value("status", std::string{}) != result->video_status ||
                summary_video.value("backend", std::string{}) != backend ||
                summary_video.value("stored_filename", std::string{}) != result->video_filename ||
                summary_video.value("file_size_bytes", std::uintmax_t{0}) != result->video_size_bytes) {
                add_failure(result, "session summary video result does not match video_manifest.json");
            }
        }

        if (!result->video_requested) {
            const bool no_capture_contract =
                !declared_capture_valid && !source_capture_valid && !declared_content_valid &&
                result->video_status == "not_requested" && result->video_filename.empty() &&
                result->video_size_bytes == 0 && declared_processing_status == "not_started" &&
                (!capture.contains("source") || capture.at("source").is_null()) &&
                !declared_content.value("performed", false) &&
                !declared_content.value("nonblack", false);
            if (!no_capture_contract) {
                add_failure(result, "unrequested schema 3 video declares capture or processing output");
            }
            add_warning(result, "video_not_recorded");
            return;
        }

        if (backend == "ffmpeg") {
            if (declared_processing_status != "not_required") {
                add_failure(result, "schema 3 direct FFmpeg video has an invalid processing status");
            }
            if (!declared_capture_valid) {
                if (declared_content_valid || result->video_status == "attached" ||
                    !result->video_filename.empty() || result->video_size_bytes != 0) {
                    add_failure(result, "failed schema 3 direct FFmpeg capture declares usable media");
                }
                add_warning(result, "video_capture_invalid");
                if (required) add_failure(result, "required video capture is invalid");
                return;
            }
            const bool media_valid = result->video_status == "attached" &&
                result->video_filename == adaptive::kVideoFilename &&
                validate_media(result->video_filename, result->video_size_bytes,
                               capture.value("container", std::string{}), "mp4");
            const auto source_duration = declared_content.value(
                "source_duration_us", declared_content.value("duration_us", std::int64_t{0}));
            const auto output_duration = declared_content.value(
                "output_duration_us", declared_content.value("duration_us", std::int64_t{0}));
            result->video_source_duration_us = source_duration > 0
                ? static_cast<std::uint64_t>(source_duration) : 0;
            result->video_output_duration_us = output_duration > 0
                ? static_cast<std::uint64_t>(output_duration) : 0;
            const bool content_evidence_valid = declared_content.value("performed", false) &&
                declared_content.value("nonblack", false) && output_duration > 0 &&
                declared_content.value("black_duration_us", std::int64_t{0}) + 1'000 <
                    output_duration;
            result->video_content_validated = content_evidence_valid;
            result->video_valid = declared_content_valid && media_valid && content_evidence_valid;
            if (!result->video_valid) {
                add_failure(result,
                            "schema 3 direct FFmpeg MP4 lacks completed nonblack content validation");
            }
            return;
        }

        if (backend != "xplane_avi" ||
            declared_processing.value("manifest", std::string{}) !=
                adaptive::kVideoTranscodeCheckpointFilename ||
            declared_processing.value("output_filename", std::string{}) !=
                adaptive::kVideoTranscodeFinalFilename) {
            add_failure(result, "schema 3 native video processing declaration is unsupported");
            return;
        }

        json processing_checkpoint;
        const auto checkpoint_path = session / adaptive::kVideoTranscodeCheckpointFilename;
        if (std::filesystem::is_regular_file(checkpoint_path)) {
            const auto checkpoint = read_json_checked(
                checkpoint_path, adaptive::kVideoTranscodeCheckpointFilename, result);
            if (checkpoint.has_value() && checkpoint->is_object()) {
                processing_checkpoint = *checkpoint;
                const int checkpoint_schema = processing_checkpoint.value("schema_version", 0);
                if ((checkpoint_schema != 1 &&
                     checkpoint_schema != adaptive::kVideoTranscodeCheckpointSchemaVersion) ||
                    processing_checkpoint.value("output_filename", std::string{}) !=
                        adaptive::kVideoTranscodeFinalFilename) {
                    add_failure(result, "video_processing.json has an unsupported processing contract");
                } else if (checkpoint_schema >= 2 &&
                           (!processing_checkpoint.contains("source_duration_us") ||
                            !processing_checkpoint.at("source_duration_us").is_number_integer() ||
                            !processing_checkpoint.contains("output_duration_us") ||
                            !processing_checkpoint.at("output_duration_us").is_number_integer() ||
                            processing_checkpoint.at("source_duration_us").get<std::int64_t>() < 0 ||
                            processing_checkpoint.at("output_duration_us").get<std::int64_t>() < 0)) {
                    add_failure(result, "video_processing.json has invalid duration evidence");
                } else {
                    result->video_processing_status = processing_checkpoint.value(
                        "state", processing_checkpoint.value("status", declared_processing_status));
                    result->video_processing_error =
                        processing_checkpoint.value("error", result->video_processing_error);
                }
            }
        } else if (declared_processing_status != "not_started") {
            add_failure(result, "video_processing.json is missing");
        }

        const auto validate_preserved_source = [&]() -> bool {
            if (!source_capture_valid || !capture.contains("source") ||
                !capture.at("source").is_object()) return false;
            const auto& source = capture.at("source");
            const std::string filename = source.value("stored_filename", std::string{});
            const std::string container = source.value("container", std::string{});
            const auto size = source.value("file_size_bytes", std::uintmax_t{0});
            return source.value("preserved", false) &&
                   validate_media(filename, size, container, std::string{});
        };

        if (!source_capture_valid) {
            if (declared_capture_valid || declared_content_valid ||
                !result->video_filename.empty() || result->video_size_bytes != 0) {
                add_failure(result, "failed schema 3 native capture declares usable media");
            }
            add_warning(result, "video_capture_invalid");
            if (required) add_failure(result, "required video capture is invalid");
            return;
        }

        if (result->video_processing_status == "completed") {
            const auto output = session / adaptive::kVideoTranscodeFinalFilename;
            std::error_code size_error;
            const auto output_size = std::filesystem::file_size(output, size_error);
            const auto checkpoint_source_duration = processing_checkpoint.value(
                "source_duration_us", processing_checkpoint.value("duration_us", std::int64_t{0}));
            const auto checkpoint_output_duration = processing_checkpoint.value(
                "output_duration_us", processing_checkpoint.value("duration_us", std::int64_t{0}));
            const auto checkpoint_duration_difference =
                checkpoint_source_duration >= checkpoint_output_duration
                    ? checkpoint_source_duration - checkpoint_output_duration
                    : checkpoint_output_duration - checkpoint_source_duration;
            const auto checkpoint_duration_tolerance = (std::max)(
                adaptive::kVideoDurationAbsoluteToleranceUs,
                static_cast<std::int64_t>(std::ceil(
                    static_cast<double>(checkpoint_source_duration) *
                    adaptive::kVideoDurationRelativeTolerance)));
            const bool checkpoint_content_valid = !processing_checkpoint.empty() &&
                checkpoint_source_duration > 0 && checkpoint_output_duration > 0 &&
                checkpoint_duration_difference <= checkpoint_duration_tolerance &&
                processing_checkpoint.value("black_duration_us", std::int64_t{0}) + 1'000 <
                    checkpoint_output_duration &&
                processing_checkpoint.value("source_deleted", false);
            const auto declared_source_duration = declared_content.value(
                "source_duration_us", declared_content.value("duration_us", std::int64_t{0}));
            const auto declared_output_duration = declared_content.value(
                "output_duration_us", declared_content.value("duration_us", std::int64_t{0}));
            const auto declared_duration_difference = declared_source_duration >= declared_output_duration
                ? declared_source_duration - declared_output_duration
                : declared_output_duration - declared_source_duration;
            const auto declared_duration_tolerance = (std::max)(
                adaptive::kVideoDurationAbsoluteToleranceUs,
                static_cast<std::int64_t>(std::ceil(
                    static_cast<double>(declared_source_duration) *
                    adaptive::kVideoDurationRelativeTolerance)));
            const bool declared_content_validated = declared_content.value("performed", false) &&
                declared_source_duration > 0 && declared_output_duration > 0 &&
                declared_duration_difference <= declared_duration_tolerance &&
                declared_content.value("black_duration_us", std::int64_t{0}) + 1'000 <
                    declared_output_duration &&
                declared_content.value("nonblack", false);
            result->video_filename = adaptive::kVideoTranscodeFinalFilename;
            result->video_size_bytes = size_error ? 0 : output_size;
            result->video_source_duration_us = checkpoint_source_duration > 0
                ? static_cast<std::uint64_t>(checkpoint_source_duration)
                : (declared_source_duration > 0
                       ? static_cast<std::uint64_t>(declared_source_duration) : 0);
            result->video_output_duration_us = checkpoint_output_duration > 0
                ? static_cast<std::uint64_t>(checkpoint_output_duration)
                : (declared_output_duration > 0
                       ? static_cast<std::uint64_t>(declared_output_duration) : 0);
            result->video_content_validated = checkpoint_content_valid || declared_content_validated;
            if (!result->video_content_validated ||
                !validate_media(result->video_filename, result->video_size_bytes, "mp4", "mp4")) {
                add_failure(result, "completed native video is missing validated nonblack MP4 content");
            } else {
                result->video_valid = true;
                result->video_status = "attached";
                result->video_recovered = !declared_capture_valid || !declared_content_valid ||
                    declared_processing_status != "completed" ||
                    capture.value("stored_filename", std::string{}) !=
                        adaptive::kVideoTranscodeFinalFilename;
            }
            return;
        }

        const bool source_preserved = validate_preserved_source();
        if (result->video_processing_status == "failed") {
            if (!source_preserved) {
                add_failure(result, "failed native video processing did not preserve a readable source");
            }
            add_warning(result, "video_processing_failed");
            if (required) add_failure(result, "required video processing failed");
        } else {
            if (!source_preserved) {
                add_failure(result, "pending native video processing has no readable source");
            }
            add_warning(result, "video_processing_pending");
        }
        result->video_valid = false;
        return;
    }

    result->video_valid = capture.at("capture_valid").get<bool>();
    result->video_status = capture.value("status", std::string{});
    result->video_filename = capture.value("stored_filename", std::string{});
    if (capture.contains("file_size_bytes") && capture.at("file_size_bytes").is_number_unsigned()) {
        result->video_size_bytes = capture.at("file_size_bytes").get<std::uintmax_t>();
    } else {
        add_failure(result, "video_manifest.json has an invalid file_size_bytes value");
    }
    const bool start_issued = capture.value("start_command_issued", false);
    const bool stop_issued = capture.value("stop_command_issued", false);
    if (result->video_status.empty() ||
        (!result->video_requested && (result->video_status != "not_requested" || start_issued || stop_issued)) ||
        (result->video_requested && result->video_status == "not_requested")) {
        add_failure(result, "video_manifest.json has inconsistent request and command status");
    }

    if (!summary.contains("video") || !summary.at("video").is_object()) {
        add_failure(result, "session_summary.json is missing video results");
    } else {
        const auto& summary_video = summary.at("video");
        const bool summary_shape = summary_video.contains("requested") && summary_video.at("requested").is_boolean() &&
                                   summary_video.contains("capture_valid") && summary_video.at("capture_valid").is_boolean() &&
                                   summary_video.contains("file_size_bytes") && summary_video.at("file_size_bytes").is_number_unsigned();
        if (!summary_shape || summary_video.at("requested").get<bool>() != result->video_requested ||
            summary_video.at("capture_valid").get<bool>() != result->video_valid ||
            summary_video.value("status", std::string{}) != result->video_status ||
            summary_video.value("stored_filename", std::string{}) != result->video_filename ||
            summary_video.at("file_size_bytes").get<std::uintmax_t>() != result->video_size_bytes ||
            (current_schema && summary_video.value("backend", std::string{}) != backend)) {
            add_failure(result, "session summary video result does not match video_manifest.json");
        }
    }

    const auto validate_media = [&](bool require_compressed_mp4) {
        const auto relative = std::filesystem::u8path(result->video_filename);
        if (!path_is_safe_relative(relative) || relative != relative.filename() ||
            result->video_filename.rfind("screen_recording.", 0) != 0 ||
            (require_compressed_mp4 && result->video_filename != adaptive::kVideoFilename)) {
            add_failure(result, "video stored_filename is not a safe supported basename");
            return;
        }
        const auto video_path = session / relative;
        if (!std::filesystem::is_regular_file(video_path)) {
            add_failure(result, "attached video file is missing");
            return;
        }
        result->video_present = true;
        std::error_code size_error;
        const auto actual_size = std::filesystem::file_size(video_path, size_error);
        if (size_error || actual_size == 0 || actual_size != result->video_size_bytes) {
            add_failure(result, "attached video size does not match video_manifest.json");
        }
        const auto container = adaptive::detect_video_container(video_path);
        std::string extension = relative.extension().u8string();
        if (!extension.empty() && extension.front() == '.') extension.erase(extension.begin());
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char character) {
            return static_cast<char>(std::tolower(character));
        });
        if (!container.has_value() || *container != extension ||
            capture.value("container", std::string{}) != *container ||
            (require_compressed_mp4 && *container != "mp4")) {
            add_failure(result, "attached video container signature does not match its declaration");
        }
    };

    if (!result->video_valid) {
        const bool stopped_low_disk = current_schema && result->video_status == "stopped_low_disk";
        if (stopped_low_disk) {
            if (!result->video_requested || backend != "ffmpeg" || !start_issued || !stop_issued ||
                result->video_filename.empty() || result->video_size_bytes == 0 ||
                capture.value("encoder_exit_code", -1) != 0 ||
                !capture.value("graceful_stop", false) ||
                capture.value("forced_termination", true)) {
                add_failure(result, "stopped_low_disk video does not describe a graceful partial MP4");
            }
            validate_media(true);
            add_warning(result, "video_stopped_low_disk");
            add_warning(result, "video_capture_invalid");
            if (required) add_failure(result, "required video capture ended early because disk space was low");
            return;
        }
        if (!result->video_filename.empty() || result->video_size_bytes != 0) {
            add_failure(result, "invalid video capture declares an attached media file");
        }
        if (required && result->video_requested) add_failure(result, "required video capture is invalid");
        else if (result->video_requested) add_warning(result, "video_capture_invalid");
        return;
    }

    if (!result->video_requested || result->video_status != "attached" ||
        !start_issued || !stop_issued) {
        add_failure(result, "video_manifest.json contradicts capture_valid=true");
        return;
    }
    if (current_schema && backend == "ffmpeg" &&
        (capture.value("encoder_exit_code", -1) != 0 ||
         !capture.value("graceful_stop", false) ||
         capture.value("forced_termination", true))) {
        add_failure(result, "successful FFmpeg video does not report a graceful encoder shutdown");
    }
    validate_media(current_schema && backend == "ffmpeg");
}

std::vector<double> validate_control_lines(const std::filesystem::path& path, const json& manifest,
                                           ValidationResult* result) {
    std::ifstream input(path, std::ios::binary);
    std::vector<double> deltas;
    std::string line;
    std::int64_t previous_elapsed = -1;
    std::uint64_t expected_sequence = 0;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.size() > kMaximumJsonLineBytes) { add_failure(result, "controls.jsonl包含超长记录"); break; }
        try {
            const auto record = json::parse(line);
            if (!record.contains("seq") || !record.at("seq").is_number_unsigned() ||
                record.at("seq").get<std::uint64_t>() != expected_sequence) {
                add_failure(result, "控制序号在记录" + std::to_string(expected_sequence) + "处不连续");
            }
            if (!record.contains("u") || !record.at("u").is_array() ||
                record.at("u").size() != result->control_vector_length) {
                add_failure(result, "控制向量在记录" + std::to_string(expected_sequence) + "处长度错误");
            } else {
                for (std::size_t channel = 0; channel < record.at("u").size(); ++channel) {
                    double number = 0.0;
                    if (!json_number_is_finite(record.at("u").at(channel), &number)) {
                        add_failure(result, "控制向量包含非有限数值");
                        break;
                    }
                    const auto kind = manifest.at("control_channels").at(channel).value("kind", "");
                    if (kind == "command_phase" &&
                        (number < 0.0 || number > 4.0 || number != std::trunc(number))) {
                        add_failure(result, "Command phase编码超出0-4");
                        break;
                    }
                }
            }
            if (!record.contains("elapsed_us") || !record.at("elapsed_us").is_number_integer()) {
                add_failure(result, "控制记录缺少有效elapsed_us");
            } else {
                const auto elapsed = record.at("elapsed_us").get<std::int64_t>();
                if (previous_elapsed >= 0) {
                    if (elapsed <= previous_elapsed) add_failure(result, "控制elapsed_us不是严格递增");
                    else deltas.push_back(static_cast<double>(elapsed - previous_elapsed) / 1000.0);
                }
                previous_elapsed = elapsed;
            }
        } catch (const std::exception&) {
            add_failure(result, "controls.jsonl第" + std::to_string(expected_sequence + 1) + "行JSON无效");
        }
        ++expected_sequence;
    }
    result->control_frames = expected_sequence;
    if (expected_sequence == 0) add_failure(result, "controls.jsonl为空");
    return deltas;
}

std::vector<double> validate_state_lines(const std::filesystem::path& path, const json& manifest,
                                         const json& summary, ValidationResult* result) {
    std::ifstream input(path, std::ios::binary);
    std::vector<double> deltas;
    std::string line;
    std::int64_t previous_elapsed = -1;
    std::uint64_t expected_sequence = 0;
    std::set<std::string> invalid_channel_names;
    std::set<std::string> required_invalid_channel_names;
    std::vector<std::uint64_t> valid_counts(result->state_vector_length, 0);
    std::vector<std::uint64_t> invalid_counts(result->state_vector_length, 0);
    bool saw_masked_record = false;
    bool saw_legacy_record = false;
    const bool manifest_requires_masks =
        manifest.value("state_semantics", std::string{}) ==
            "profile_ordered_numeric_with_validity_mask" ||
        manifest.contains("state_validity");
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.size() > kMaximumJsonLineBytes) { add_failure(result, "states.jsonl包含超长记录"); break; }
        try {
            const auto record = json::parse(line);
            if (!record.contains("seq") || !record.at("seq").is_number_unsigned() ||
                record.at("seq").get<std::uint64_t>() != expected_sequence) {
                add_failure(result, "状态序号在记录" + std::to_string(expected_sequence) + "处不连续");
            }
            const bool vector_shape_valid = record.contains("x") && record.at("x").is_array() &&
                                            record.at("x").size() == result->state_vector_length;
            std::vector<bool> validity(result->state_vector_length, true);
            bool mask_shape_valid = true;
            if (record.contains("valid")) {
                saw_masked_record = true;
                result->state_validity_mask_present = true;
                if (!record.at("valid").is_array() ||
                    record.at("valid").size() != result->state_vector_length) {
                    add_failure(result, "state validity mask length does not match state vector at record " +
                                            std::to_string(expected_sequence));
                    mask_shape_valid = false;
                } else {
                    for (std::size_t channel = 0; channel < result->state_vector_length; ++channel) {
                        const auto& flag = record.at("valid").at(channel);
                        if (!flag.is_boolean()) {
                            add_failure(result, "state validity mask must contain only booleans at record " +
                                                    std::to_string(expected_sequence));
                            mask_shape_valid = false;
                            break;
                        }
                        validity[channel] = flag.get<bool>();
                    }
                }
            } else {
                saw_legacy_record = true;
                if (manifest_requires_masks) {
                    add_failure(result, "states.jsonl record " + std::to_string(expected_sequence) +
                                            " is missing the validity mask declared by manifest");
                }
            }

            if (vector_shape_valid && mask_shape_valid) {
                for (std::size_t channel = 0; channel < result->state_vector_length; ++channel) {
                    const auto& channel_spec = manifest.at("state_channels").at(channel);
                    if (validity[channel]) {
                        ++valid_counts[channel];
                        ++result->state_valid_values;
                        continue;
                    }
                    ++invalid_counts[channel];
                    ++result->state_invalid_values;
                    const auto name = channel_spec.value("name", "state_" + std::to_string(channel));
                    invalid_channel_names.insert(name);
                    if (channel_spec.value("required", false)) {
                        required_invalid_channel_names.insert(name);
                    }
                    double placeholder = 0.0;
                    if (!json_number_is_finite(record.at("x").at(channel), &placeholder) || placeholder != 0.0) {
                        add_failure(result, "masked state value must use the zero placeholder at record " +
                                                std::to_string(expected_sequence) + ", channel " + name);
                    }
                }
            }
            if (!vector_shape_valid) {
                add_failure(result, "状态向量在记录" + std::to_string(expected_sequence) + "处长度错误");
            } else {
                for (const auto& value : record.at("x")) {
                    double number = 0.0;
                    if (!json_number_is_finite(value, &number)) {
                        add_failure(result, "状态向量包含非有限数值");
                        break;
                    }
                }
            }
            if (!record.contains("elapsed_us") || !record.at("elapsed_us").is_number_integer()) {
                add_failure(result, "状态记录缺少有效elapsed_us");
            } else {
                const auto elapsed = record.at("elapsed_us").get<std::int64_t>();
                if (previous_elapsed >= 0) {
                    if (elapsed <= previous_elapsed) add_failure(result, "状态elapsed_us不是严格递增");
                    else deltas.push_back(static_cast<double>(elapsed - previous_elapsed) / 1000.0);
                }
                previous_elapsed = elapsed;
            }
        } catch (const std::exception&) {
            add_failure(result, "states.jsonl第" + std::to_string(expected_sequence + 1) + "行JSON无效");
        }
        ++expected_sequence;
    }
    result->state_frames = expected_sequence;
    if (saw_masked_record && saw_legacy_record) {
        add_failure(result, "states.jsonl mixes masked and legacy unmasked records");
    }
    if (saw_masked_record && !manifest_requires_masks) {
        add_failure(result, "states.jsonl uses validity masks that are not declared by manifest");
    }
    result->invalid_state_channels.assign(invalid_channel_names.begin(), invalid_channel_names.end());
    if (!invalid_channel_names.empty()) add_warning(result, "optional_state_values_masked");
    for (const auto& name : required_invalid_channel_names) {
        add_failure(result, "required state channel contains masked values: " + name);
    }

    if (manifest_requires_masks) {
        if (!summary.contains("state_valid_values") ||
            !summary.at("state_valid_values").is_number_unsigned() ||
            summary.at("state_valid_values").get<std::uint64_t>() != result->state_valid_values) {
            add_failure(result, "session summary state_valid_values does not match states.jsonl");
        }
        if (!summary.contains("state_invalid_values") ||
            !summary.at("state_invalid_values").is_number_unsigned() ||
            summary.at("state_invalid_values").get<std::uint64_t>() != result->state_invalid_values) {
            add_failure(result, "session summary state_invalid_values does not match states.jsonl");
        }
        if (!summary.contains("invalid_state_channels") ||
            !summary.at("invalid_state_channels").is_array()) {
            add_failure(result, "session summary is missing invalid_state_channels");
        } else {
            std::set<std::string> summary_names;
            bool names_valid = true;
            for (const auto& name : summary.at("invalid_state_channels")) {
                if (!name.is_string()) {
                    names_valid = false;
                    break;
                }
                summary_names.insert(name.get<std::string>());
            }
            if (!names_valid || summary_names != invalid_channel_names) {
                add_failure(result, "session summary invalid_state_channels does not match states.jsonl");
            }
        }
        if (!summary.contains("state_channel_stats") ||
            !summary.at("state_channel_stats").is_array() ||
            summary.at("state_channel_stats").size() != result->state_vector_length) {
            add_failure(result, "session summary state_channel_stats length does not match manifest");
        } else {
            for (std::size_t channel = 0; channel < result->state_vector_length; ++channel) {
                const auto& stats = summary.at("state_channel_stats").at(channel);
                const auto& channel_spec = manifest.at("state_channels").at(channel);
                if (!stats.is_object() ||
                    stats.value("index", std::numeric_limits<std::size_t>::max()) != channel ||
                    stats.value("name", std::string{}) != channel_spec.value("name", std::string{}) ||
                    !stats.contains("valid_samples") || !stats.at("valid_samples").is_number_unsigned() ||
                    !stats.contains("invalid_samples") || !stats.at("invalid_samples").is_number_unsigned() ||
                    stats.at("valid_samples").get<std::uint64_t>() != valid_counts[channel] ||
                    stats.at("invalid_samples").get<std::uint64_t>() != invalid_counts[channel]) {
                    add_failure(result, "session summary state_channel_stats does not match channel " +
                                            std::to_string(channel));
                }
            }
        }
    }
    return deltas;
}

bool has_unique_final_session_end(const std::filesystem::path& path, ValidationResult* result) {
    std::ifstream input(path, std::ios::binary);
    std::string line;
    std::size_t line_number = 0;
    std::size_t session_end_count = 0;
    std::string last_kind;
    bool saw_record = false;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty()) continue;
        try {
            const auto record = json::parse(line);
            last_kind = record.value("kind", "");
            saw_record = true;
            if (last_kind == "session_end") ++session_end_count;
        } catch (...) {
            add_failure(result, "instructor_marks.jsonl第" + std::to_string(line_number) + "行JSON无效");
        }
    }
    return saw_record && session_end_count == 1 && last_kind == "session_end";
}

}  // namespace

bool valid_identifier(const std::string& value) {
    if (value.empty() || value.size() > 96) return false;
    if (!(std::isalpha(static_cast<unsigned char>(value[0])) || value[0] == '_')) return false;
    if (value.find("unconfigured") != std::string::npos) return false;
    return std::all_of(value.begin() + 1, value.end(), [](unsigned char c) {
        return std::isalnum(c) != 0 || c == '_' || c == '-' || c == '.';
    });
}

bool verify_package(const std::filesystem::path& package_root, std::string* error) {
    try {
        verify_checksums(package_root, package_root / "SHA256SUMS.txt");
        const std::vector<std::filesystem::path> required = {
            package_root / "payload/Resources/plugins/CoPilotAdaptiveDataCollector/64/win.xpl",
            package_root / "payload/CoPilotAdaptiveDataCollector/training_catalog.json",
            package_root / "payload/CoPilotAdaptiveDataCollector/event_types.json",
            package_root / "payload/CoPilotAdaptiveDataCollector/site.example.json",
            package_root / "payload/CoPilotAdaptiveDataCollector/session_setup.example.json",
            package_root / "payload/CoPilotAdaptiveDataCollector/audio.example.json",
            package_root / "payload/CoPilotAdaptiveDataCollector/video.example.json",
            package_root / "payload/CoPilotAdaptiveDataCollector/tools/ffmpeg.exe",
            package_root / "payload/CoPilotAdaptiveDataCollector/tools/FFmpeg-LICENSE.txt",
            package_root / "payload/CoPilotAdaptiveDataCollector/tools/FFmpeg-SOURCE.txt",
        };
        const auto checksummed = checksum_names(package_root / "SHA256SUMS.txt");
        for (const auto& path : required) {
            if (!std::filesystem::is_regular_file(path)) {
                throw std::runtime_error("安装包缺少必要文件: " + path_text(path.filename()));
            }
            const auto relative = std::filesystem::relative(path, package_root).generic_u8string();
            if (checksummed.find(relative) == checksummed.end()) {
                throw std::runtime_error("安装包必要文件未包含在SHA256SUMS.txt中: " + relative);
            }
        }
        (void)adaptive::load_audio_config(
            package_root / "payload/CoPilotAdaptiveDataCollector/audio.example.json");
        (void)adaptive::load_video_config(
            package_root / "payload/CoPilotAdaptiveDataCollector/video.example.json");
        return true;
    } catch (const std::exception& caught) {
        if (error != nullptr) *error = caught.what();
        return false;
    }
}

bool xplane_is_running() {
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snapshot == INVALID_HANDLE_VALUE) return false;
    PROCESSENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    bool running = false;
    if (Process32FirstW(snapshot, &entry)) {
        do {
            if (_wcsicmp(entry.szExeFile, L"X-Plane.exe") == 0) { running = true; break; }
        } while (Process32NextW(snapshot, &entry));
    }
    CloseHandle(snapshot);
    return running;
}

std::vector<adaptive::AudioEndpoint> enumerate_audio_endpoints(std::string* error) {
    if (error != nullptr) error->clear();
    return adaptive::AudioRecorder::enumerate_input_endpoints(error);
}

AudioEndpointSelection choose_audio_endpoint(
    const std::vector<adaptive::AudioEndpoint>& endpoints,
    const std::string& preferred_endpoint_id) {
    AudioEndpointSelection selection;
    if (!preferred_endpoint_id.empty()) {
        const auto preferred = std::find_if(
            endpoints.begin(), endpoints.end(), [&](const adaptive::AudioEndpoint& endpoint) {
                return endpoint.id == preferred_endpoint_id;
            });
        if (preferred != endpoints.end()) {
            selection.index = static_cast<std::size_t>(std::distance(endpoints.begin(), preferred));
            selection.preserved_preferred = true;
            return selection;
        }
    }
    const auto default_communications = std::find_if(
        endpoints.begin(), endpoints.end(), [](const adaptive::AudioEndpoint& endpoint) {
            return endpoint.is_default_communications;
        });
    if (default_communications != endpoints.end()) {
        selection.index = static_cast<std::size_t>(
            std::distance(endpoints.begin(), default_communications));
        selection.used_default_communications = true;
    } else if (!endpoints.empty()) {
        selection.index = 0;
    }
    return selection;
}

std::optional<adaptive::AudioConfig> load_installed_audio_config(
    const std::filesystem::path& xplane_root, std::string* error) {
    if (error != nullptr) error->clear();
    const auto path = xplane_root / "CoPilotAdaptiveDataCollector/audio.json";
    if (!std::filesystem::is_regular_file(path)) return std::nullopt;
    try {
        return adaptive::load_audio_config(path);
    } catch (const std::exception& caught) {
        if (error != nullptr) *error = caught.what();
        return std::nullopt;
    }
}

AudioProbeResult test_audio_endpoint(const std::string& endpoint_id, int duration_seconds) {
    AudioProbeResult probe;
    probe.endpoint_id = endpoint_id;
    const auto temporary = std::filesystem::temp_directory_path() /
        ("copilot-audio-test-" + std::to_string(GetCurrentProcessId()) + "-" +
         std::to_string(GetTickCount64()));
    try {
        if (endpoint_id.empty()) throw std::runtime_error("No microphone is selected");
        if (duration_seconds < 1 || duration_seconds > 30) {
            throw std::runtime_error("Microphone test duration must be between 1 and 30 seconds");
        }
        std::filesystem::create_directories(temporary);
        adaptive::AudioConfig config;
        config.enabled = true;
        config.required_in_formal = true;
        config.endpoint_id = endpoint_id;
        adaptive::SessionClock clock;
        clock.start();
        adaptive::AudioRecorder recorder;
        std::string start_error;
        if (!recorder.start(config, temporary, clock, &start_error)) {
            throw std::runtime_error(start_error.empty() ? "Microphone capture could not start" : start_error);
        }
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::seconds(duration_seconds);
        while (std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (recorder.status().failed) break;
        }
        const auto capture = recorder.stop();
        probe.endpoint_id = capture.endpoint_id.empty() ? endpoint_id : capture.endpoint_id;
        probe.endpoint_name = capture.endpoint_name;
        probe.frames = capture.frames;
        probe.peak_level = capture.peak_level;
        probe.overall_rms = capture.overall_rms;
        probe.activity_window_count = capture.activity_window_count;
        probe.active_window_count = capture.active_window_count;
        probe.active_duration_ms = capture.active_duration_ms;
        probe.active_fraction = capture.active_fraction;
        probe.speech_activity_detected = capture.speech_activity_detected;
        if (!capture.valid) {
            probe.error = capture.error.empty() ? "Microphone capture was not valid" : capture.error;
        } else if (!capture.speech_activity_detected) {
            probe.error = "No sustained microphone activity was detected; speak clearly throughout the 5-second test";
        } else {
            probe.success = true;
        }
    } catch (const std::exception& caught) {
        probe.error = caught.what();
    }
    std::error_code ignored;
    std::filesystem::remove_all(temporary, ignored);
    return probe;
}

InstallResult install(const InstallRequest& request) {
    InstallResult result;
    try {
        if (request.audio_config.has_value()) {
            validate_install_audio_config(*request.audio_config);
        }
        std::string package_error;
        if (!verify_package(request.package_root, &package_error)) throw std::runtime_error(package_error);
        const auto xplane_root = std::filesystem::weakly_canonical(request.xplane_root);
        if (!std::filesystem::is_regular_file(xplane_root / "X-Plane.exe")) {
            throw std::runtime_error("所选目录中没有X-Plane.exe");
        }
        if (!valid_identifier(request.site.site_id) || !valid_identifier(request.site.station_id) ||
            !valid_identifier(request.site.hardware_profile_id)) {
            throw std::runtime_error("工作站标识必须以英文字母或下划线开头，只能包含英文、数字、_、-、.，最长96字符");
        }
        if (xplane_is_running()) throw std::runtime_error("请先完全关闭X-Plane再安装或更新");

        const auto payload = request.package_root / "payload";
        result.plugin_path = xplane_root / "Resources/plugins/CoPilotAdaptiveDataCollector/64/win.xpl";
        result.collector_root = xplane_root / "CoPilotAdaptiveDataCollector";
        const auto source_collector = payload / "CoPilotAdaptiveDataCollector";
        const auto video_example_path = source_collector / "video.example.json";
        const auto package_video_config = adaptive::load_video_config(video_example_path);
        const auto video_path = result.collector_root / "video.json";
        bool installed_video_config_valid = false;
        bool migrate_legacy_video_default = false;
        std::optional<adaptive::VideoConfig> installed_video_config;
        std::string installed_video_config_error;
        if (std::filesystem::is_regular_file(video_path)) {
            try {
                installed_video_config = adaptive::load_video_config(video_path);
                installed_video_config_valid = true;
                migrate_legacy_video_default =
                    is_legacy_v04_default_video_config(*installed_video_config);
            } catch (const std::exception& error) {
                installed_video_config_error = error.what();
            }
        }
        const auto install_manifest_path = result.collector_root / "install_manifest.json";
        const auto previous_hashes = previous_installed_hashes(install_manifest_path);
        std::map<std::string, std::string> managed_hashes = previous_hashes;

        copy_atomic(payload / "Resources/plugins/CoPilotAdaptiveDataCollector/64/win.xpl",
                    result.plugin_path, true, &result.messages);
        result.messages.push_back("插件已安装: " + path_text(result.plugin_path));

        std::vector<std::filesystem::path> managed_sources;
        for (const auto& entry : std::filesystem::directory_iterator(source_collector / "profiles")) {
            if (entry.is_regular_file() && entry.path().extension() == ".json") managed_sources.push_back(entry.path());
        }
        managed_sources.push_back(source_collector / "training_catalog.json");
        managed_sources.push_back(source_collector / "event_types.json");
        managed_sources.push_back(source_collector / "tools/ffmpeg.exe");
        managed_sources.push_back(source_collector / "tools/CoPilotVideoFinalizer.exe");
        managed_sources.push_back(source_collector / "tools/FFmpeg-LICENSE.txt");
        managed_sources.push_back(source_collector / "tools/FFmpeg-SOURCE.txt");
        for (const auto& source : managed_sources) {
            const auto relative = std::filesystem::relative(source, source_collector);
            const auto key = relative.generic_u8string();
            const auto destination = result.collector_root / relative;
            const auto source_hash = sha256_file(source);
            const bool package_owned_tool_file =
                key == "tools/ffmpeg.exe" || key == "tools/CoPilotVideoFinalizer.exe" ||
                key == "tools/FFmpeg-LICENSE.txt" ||
                key == "tools/FFmpeg-SOURCE.txt";
            if (package_owned_tool_file) {
                copy_atomic(source, destination, false, &result.messages);
                managed_hashes[key] = source_hash;
                continue;
            }
            bool replace = !std::filesystem::exists(destination);
            if (!replace) {
                const auto destination_hash = sha256_file(destination);
                replace = destination_hash == source_hash;
                const auto previous = previous_hashes.find(key);
                if (!replace && previous != previous_hashes.end() && destination_hash == previous->second) replace = true;
                if (!replace) result.warnings.push_back("保留现场修改文件: " + path_text(destination));
            }
            if (replace) {
                copy_atomic(source, destination, false, &result.messages);
                managed_hashes[key] = source_hash;
            }
        }

        if (installed_video_config_valid && !migrate_legacy_video_default) {
            result.messages.push_back("Existing video configuration preserved: " + path_text(video_path));
        } else {
            if (std::filesystem::exists(video_path)) {
                const auto backup = timestamped_backup(video_path);
                std::filesystem::copy_file(video_path, backup);
                result.messages.push_back(
                    std::string(migrate_legacy_video_default
                                    ? "Backed up legacy default video configuration: "
                                    : "Backed up invalid video configuration: ") +
                    path_text(backup));
                if (migrate_legacy_video_default) {
                    result.messages.push_back(
                        "Migrated the v0.4 default window capture to native X-Plane recording");
                } else {
                    result.warnings.push_back(
                        "Invalid video configuration was replaced with the package default: " +
                        installed_video_config_error);
                }
            }
            copy_atomic(video_example_path, video_path, false, &result.messages);
            result.messages.push_back("Video configuration installed: " + path_text(video_path));
            installed_video_config = package_video_config;
        }

        const auto audio_path = result.collector_root / "audio.json";
        if (request.audio_config.has_value()) {
            const auto& audio = *request.audio_config;
            const auto audio_text = adaptive::serialize_audio_config(audio);
            if (std::filesystem::exists(audio_path) && read_text(audio_path) == audio_text) {
                result.messages.push_back("Existing microphone configuration preserved: " + path_text(audio_path));
            } else {
                if (std::filesystem::exists(audio_path)) {
                    const auto backup = timestamped_backup(audio_path);
                    std::filesystem::copy_file(audio_path, backup);
                    result.messages.push_back("Backed up microphone configuration: " + path_text(backup));
                }
                write_text_atomic(audio_path, audio_text);
                result.messages.push_back("Microphone configuration saved: " + path_text(audio_path));
            }
        } else if (std::filesystem::exists(audio_path)) {
            std::string audio_error;
            if (load_installed_audio_config(xplane_root, &audio_error).has_value()) {
                result.messages.push_back("Existing microphone configuration preserved: " + path_text(audio_path));
            } else {
                result.warnings.push_back("Existing microphone configuration is invalid and was preserved: " +
                                          audio_error);
            }
        } else {
            write_text_atomic(audio_path, adaptive::serialize_audio_config(adaptive::AudioConfig{}));
            result.messages.push_back("Audio is initially disabled; select and test a microphone in the plugin.");
        }

        const auto setup = result.collector_root / "session_setup.json";
        if (!std::filesystem::exists(setup)) {
            copy_atomic(source_collector / "session_setup.example.json", setup, false, &result.messages);
        }

        const auto site_path = result.collector_root / "site.json";
        const json site = {{"schema_version", 1}, {"site_id", request.site.site_id},
                           {"station_id", request.site.station_id},
                           {"hardware_profile_id", request.site.hardware_profile_id}};
        const auto site_text = site.dump(2) + "\n";
        if (std::filesystem::exists(site_path) && read_text(site_path) != site_text) {
            const auto backup = timestamped_backup(site_path);
            std::filesystem::copy_file(site_path, backup);
            result.messages.push_back("已备份工作站配置: " + path_text(backup));
        }
        write_text_atomic(site_path, site_text);

        if (installed_video_config.has_value() &&
            installed_video_config->backend == adaptive::VideoBackend::XPlaneAvi) {
            const auto movie_preferences =
                configure_xplane_movie_preferences(xplane_root, result.collector_root);
            if (!movie_preferences.success) {
                throw std::runtime_error("failed to configure native X-Plane video recording: " +
                                         movie_preferences.error);
            }
            if (movie_preferences.changed) {
                result.messages.push_back(
                    "Configured native X-Plane video: 960 px, 10 fps, real-time playback");
                result.messages.push_back("Original X-Plane video preferences saved: " +
                                          path_text(movie_preferences.backup_path));
            } else {
                result.messages.push_back("Native X-Plane video preferences already configured");
            }
        }

        const json install_manifest = {
            {"schema_version", 1}, {"manager_version", adaptive::kReleaseVersion},
            {"build_id", adaptive::kBuildId},
            {"plugin_sha256", sha256_file(result.plugin_path)}, {"managed_files", managed_hashes},
        };
        write_text_atomic(install_manifest_path, install_manifest.dump(2) + "\n");
        save_last_xplane_root(xplane_root);
        result.success = true;
        result.messages.push_back("安装完成，工作站配置已保存");
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

MoviePreferencesResult restore_installed_movie_preferences(
    const std::filesystem::path& requested_xplane_root) {
    MoviePreferencesResult result;
    try {
        const auto xplane_root = std::filesystem::weakly_canonical(requested_xplane_root);
        if (!std::filesystem::is_regular_file(xplane_root / "X-Plane.exe")) {
            throw std::runtime_error("selected directory does not contain X-Plane.exe");
        }
        if (xplane_is_running()) {
            throw std::runtime_error("close X-Plane before restoring video preferences");
        }
        result = restore_xplane_movie_preferences(
            xplane_root, xplane_root / "CoPilotAdaptiveDataCollector");
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

ValidationResult validate_session(const std::filesystem::path& session_directory) {
    ValidationResult result;
    try {
        const auto session = std::filesystem::weakly_canonical(session_directory);
        if (!std::filesystem::is_directory(session)) { add_failure(&result, "Session目录不存在"); return result; }
        if (session.filename().wstring().size() >= 8 &&
            session.filename().wstring().substr(session.filename().wstring().size() - 8) == L".partial") {
            add_failure(&result, ".partial Session尚未完整结束");
        }
        const std::vector<std::string> required = {
            "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json",
            "controls.jsonl", "states.jsonl", "instructor_marks.jsonl", "session_summary.json", "checksums.sha256",
        };
        for (const auto& name : required) if (!std::filesystem::is_regular_file(session / name)) {
            add_failure(&result, "缺少必要文件: " + name);
        }
        if (!result.failures.empty()) return result;
        std::set<std::string> checksummed;
        try {
            verify_checksums(session, session / "checksums.sha256");
            checksummed = checksum_names(session / "checksums.sha256");
        }
        catch (const std::exception& error) { add_failure(&result, error.what()); }

        const auto manifest_value = read_json_checked(session / "manifest.json", "manifest.json", &result);
        const auto profile_snapshot_value =
            read_json_checked(session / "profile_snapshot.json", "profile_snapshot.json", &result);
        const auto summary_value = read_json_checked(session / "session_summary.json", "session_summary.json", &result);
        if (!manifest_value.has_value() || !profile_snapshot_value.has_value() || !summary_value.has_value()) {
            return result;
        }
        const auto& manifest = *manifest_value;
        const auto& profile_snapshot = *profile_snapshot_value;
        const auto& summary = *summary_value;

        if (manifest.value("schema_version", 0) != 1) add_failure(&result, "manifest schema_version必须为1");
        if (!manifest.value("complete", false)) add_failure(&result, "manifest未完整结束");
        if (manifest.value("control_semantics", "") != "profile_ordered_raw_inputs") {
            add_failure(&result, "control_semantics不受支持");
        }
        result.mode = manifest.value("mode", "unknown");
        if (manifest.contains("profile") && manifest.at("profile").is_object()) {
            result.profile_id = manifest.at("profile").value("profile_id", "unknown");
            const auto expected = manifest.at("profile").value("profile_sha256", "");
            if (!profile_snapshot.is_object() ||
                profile_snapshot.value("profile_id", std::string{}) != result.profile_id) {
                add_failure(&result, "profile snapshot identity does not match manifest");
            }
            if (sha256_file(session / "profile_snapshot.json") != expected) add_failure(&result, "Profile快照哈希不匹配");
        }
        if (manifest.contains("calibration") && manifest.at("calibration").is_object()) {
            const auto expected = manifest.at("calibration").value("snapshot_sha256", "");
            if (sha256_file(session / "calibration_snapshot.json") != expected) add_failure(&result, "校准快照哈希不匹配");
        } else add_failure(&result, "manifest缺少calibration信息");
        const auto audio_failures_before = result.failures.size();
        validate_audio_files(session, manifest, summary, checksummed, &result);
        const bool audio_structure_valid = result.failures.size() == audio_failures_before;
        const auto video_failures_before = result.failures.size();
        validate_video_files(session, manifest, summary, checksummed, &result);
        const bool video_structure_valid = result.failures.size() == video_failures_before;

        result.control_vector_length = manifest.value("control_vector_length", 0U);
        result.state_vector_length = manifest.value("state_vector_length", 0U);
        if (!manifest.contains("control_channels") || !manifest.at("control_channels").is_array() ||
            manifest.at("control_channels").size() != result.control_vector_length || result.control_vector_length == 0) {
            add_failure(&result, "控制向量Schema不完整");
            return result;
        }
        if (!manifest.contains("state_channels") || !manifest.at("state_channels").is_array() ||
            manifest.at("state_channels").size() != result.state_vector_length) {
            add_failure(&result, "状态向量Schema不完整");
            return result;
        }
        for (std::size_t index = 0; index < result.control_vector_length; ++index) {
            const auto& channel = manifest.at("control_channels").at(index);
            if (!channel.is_object() ||
                channel.value("index", std::numeric_limits<std::size_t>::max()) != index ||
                !channel.contains("name") || !channel.at("name").is_string() ||
                channel.at("name").get<std::string>().empty() ||
                !channel.contains("kind") || !channel.at("kind").is_string()) {
                add_failure(&result, "control channel schema is invalid at index " + std::to_string(index));
                break;
            }
        }
        const bool snapshot_has_controls =
            profile_snapshot.is_object() && profile_snapshot.contains("controls") &&
            profile_snapshot.at("controls").is_array();
        const auto control_schema_matches = [](const json& definition, const json& channel) {
            return definition.is_object() &&
                   definition.value("name", std::string{}) == channel.value("name", std::string{}) &&
                   definition.value("kind", std::string{}) == channel.value("kind", std::string{});
        };
        if (!snapshot_has_controls) {
            add_failure(&result, "profile snapshot is missing its control schema");
        } else if (result.mode == "formal" &&
                   profile_snapshot.at("controls").size() != result.control_vector_length) {
            add_failure(&result, "formal control schema must preserve the full profile vector length");
        } else {
            std::size_t snapshot_index = 0;
            for (std::size_t index = 0; index < result.control_vector_length; ++index) {
                while (snapshot_index < profile_snapshot.at("controls").size() &&
                       !control_schema_matches(profile_snapshot.at("controls").at(snapshot_index),
                                               manifest.at("control_channels").at(index))) {
                    ++snapshot_index;
                }
                if (snapshot_index == profile_snapshot.at("controls").size()) {
                    add_failure(&result, "manifest control schema is not an ordered profile subset");
                    break;
                }
                ++snapshot_index;
            }
        }

        for (std::size_t index = 0; index < result.state_vector_length; ++index) {
            const auto& channel = manifest.at("state_channels").at(index);
            if (!channel.is_object() ||
                channel.value("index", std::numeric_limits<std::size_t>::max()) != index ||
                !channel.contains("name") || !channel.at("name").is_string() ||
                channel.at("name").get<std::string>().empty() ||
                (channel.contains("required") && !channel.at("required").is_boolean())) {
                add_failure(&result, "state channel schema is invalid at index " + std::to_string(index));
                break;
            }
        }
        const bool declares_state_masks =
            manifest.value("state_semantics", std::string{}) ==
                "profile_ordered_numeric_with_validity_mask" ||
            manifest.contains("state_validity");
        const bool snapshot_has_states =
            profile_snapshot.is_object() && profile_snapshot.contains("states") &&
            profile_snapshot.at("states").is_array();
        const auto state_schema_matches = [](const json& definition, const json& channel) {
            return definition.is_object() &&
                   definition.value("name", std::string{}) == channel.value("name", std::string{}) &&
                   definition.value("required", false) == channel.value("required", false);
        };
        if (!snapshot_has_states) {
            add_failure(&result, "profile snapshot is missing its state schema");
        } else if (declares_state_masks) {
            if (profile_snapshot.at("states").size() != result.state_vector_length) {
                add_failure(&result, "masked state schema must preserve the full profile vector length");
            } else {
                for (std::size_t index = 0; index < result.state_vector_length; ++index) {
                    if (!state_schema_matches(profile_snapshot.at("states").at(index),
                                              manifest.at("state_channels").at(index))) {
                        add_failure(&result, "profile snapshot state schema does not match manifest at index " +
                                                 std::to_string(index));
                        break;
                    }
                }
            }
        } else {
            std::size_t snapshot_index = 0;
            for (std::size_t index = 0; index < result.state_vector_length; ++index) {
                while (snapshot_index < profile_snapshot.at("states").size() &&
                       !state_schema_matches(profile_snapshot.at("states").at(snapshot_index),
                                             manifest.at("state_channels").at(index))) {
                    ++snapshot_index;
                }
                if (snapshot_index == profile_snapshot.at("states").size()) {
                    add_failure(&result, "legacy manifest state schema is not an ordered profile subset");
                    break;
                }
                ++snapshot_index;
            }
        }
        if (declares_state_masks) {
            for (std::size_t index = 0; index < result.state_vector_length; ++index) {
                const auto& channel = manifest.at("state_channels").at(index);
                if (!channel.contains("required") || !channel.at("required").is_boolean()) {
                    add_failure(&result, "masked state channel must declare required at index " +
                                             std::to_string(index));
                    break;
                }
            }
            if (manifest.value("state_semantics", std::string{}) !=
                    "profile_ordered_numeric_with_validity_mask" ||
                !manifest.contains("state_validity") || !manifest.at("state_validity").is_object()) {
                add_failure(&result, "manifest state validity contract is incomplete");
            } else {
                const auto& validity = manifest.at("state_validity");
                if (validity.value("field", std::string{}) != "valid" ||
                    validity.value("scope", std::string{}) != "per_frame_per_channel" ||
                    validity.value("missing_mask", std::string{}) != "invalid_record" ||
                    !validity.contains("invalid_placeholder") ||
                    !validity.at("invalid_placeholder").is_number() ||
                    validity.at("invalid_placeholder").get<double>() != 0.0) {
                    add_failure(&result, "manifest state validity contract is unsupported");
                }
            }
        }

        const auto control_deltas = validate_control_lines(session / "controls.jsonl", manifest, &result);
        const auto state_deltas = validate_state_lines(session / "states.jsonl", manifest, summary, &result);
        if (!summary.contains("control_frames") || !summary.at("control_frames").is_number_unsigned() ||
            summary.at("control_frames").get<std::uint64_t>() != result.control_frames) {
            add_failure(&result, "session summary control_frames does not match controls.jsonl");
        }
        if (!summary.contains("state_frames") || !summary.at("state_frames").is_number_unsigned() ||
            summary.at("state_frames").get<std::uint64_t>() != result.state_frames) {
            add_failure(&result, "session summary state_frames does not match states.jsonl");
        }
        result.control_median_ms = median(control_deltas);
        result.state_median_ms = median(state_deltas);
        const auto sampling = manifest.value("sampling", json::object());
        const int control_hz = sampling.value("control_hz", 0);
        const int state_hz = sampling.value("state_hz", 0);
        if (control_hz > 0 && result.control_median_ms.has_value()) {
            const double period = 1000.0 / control_hz;
            if (*result.control_median_ms < period * 0.5 || *result.control_median_ms > period * 1.5) {
                add_failure(&result, "控制采样中位间隔与配置频率不一致");
            }
        }
        if (state_hz > 0 && result.state_median_ms.has_value() && result.state_vector_length > 0) {
            const double period = 1000.0 / state_hz;
            if (*result.state_median_ms < period * 0.5 || *result.state_median_ms > period * 1.5) {
                add_failure(&result, "状态采样中位间隔与配置频率不一致");
            }
        }

        if (!summary.value("complete", false)) add_failure(&result, "session_summary未完整结束");
        if (summary.value("writer_failed", false)) add_failure(&result, "Session writer报告写入失败");
        bool recovered_video_was_only_invalidity = false;
        if (!summary.value("collection_valid", false)) {
            std::string reasons;
            bool has_reason = false;
            bool only_video_capture_invalid = true;
            if (summary.contains("quality_reasons") && summary.at("quality_reasons").is_array()) {
                for (const auto& reason : summary.at("quality_reasons")) {
                    if (!reasons.empty()) reasons += ", ";
                    reasons += reason.is_string() ? reason.get<std::string>() : "unknown";
                    has_reason = true;
                    if (!reason.is_string() || reason.get<std::string>() != "video_capture_invalid") {
                        only_video_capture_invalid = false;
                    }
                }
            }
            recovered_video_was_only_invalidity =
                result.video_recovered && has_reason && only_video_capture_invalid;
            if (recovered_video_was_only_invalidity) {
                add_warning(&result, "session_summary_media_state_superseded");
            } else {
                add_failure(&result, "collection_valid=false: " + reasons);
            }
        }
        const std::set<std::string> telemetry_failure_reasons = {
            "writer_failed", "excessive_sampling_gaps", "no_control_frames", "no_state_frames",
            "control_read_failure", "control_value_out_of_range", "command_phase_overflow",
            "non_finite_control_value", "required_state_invalid", "state_sample_internal_error",
        };
        bool telemetry_reason_present = false;
        if (summary.contains("quality_reasons") && summary.at("quality_reasons").is_array()) {
            for (const auto& reason : summary.at("quality_reasons")) {
                if (reason.is_string() &&
                    telemetry_failure_reasons.find(reason.get<std::string>()) !=
                        telemetry_failure_reasons.end()) {
                    telemetry_reason_present = true;
                }
            }
        }
        const bool telemetry_usable = !summary.value("writer_failed", false) &&
            result.control_frames > 0 &&
            (result.state_vector_length == 0 || result.state_frames > 0) &&
            !telemetry_reason_present;
        const bool audio_usable = result.audio_present && result.audio_valid &&
            audio_structure_valid &&
            (result.audio_coverage_ratio == 0.0 || result.audio_coverage_ratio >= 0.98);
        const bool video_usable = result.video_requested && result.video_valid &&
            video_structure_valid;
        const bool multimodal_usable = telemetry_usable && audio_usable && video_usable;
        const int summary_schema_version = summary.value("schema_version", 0);
        if (summary_schema_version == 2) {
            const std::array<const char*, 4> usability_fields = {
                "telemetry_usable", "audio_usable", "video_usable", "multimodal_usable",
            };
            const bool shape_valid = std::all_of(
                usability_fields.begin(), usability_fields.end(),
                [&](const char* field) {
                    return summary.contains(field) && summary.at(field).is_boolean();
                });
            if (!shape_valid) {
                add_failure(&result, "session summary usability flags are incomplete");
            } else {
                const bool telemetry_and_audio_match =
                    summary.at("telemetry_usable").get<bool>() == telemetry_usable &&
                    summary.at("audio_usable").get<bool>() == audio_usable;
                const bool media_flags_match =
                    summary.at("video_usable").get<bool>() == video_usable &&
                    summary.at("multimodal_usable").get<bool>() == multimodal_usable;
                const bool superseded_pending_media_flags = result.video_recovered &&
                    !summary.at("video_usable").get<bool>() &&
                    !summary.at("multimodal_usable").get<bool>();
                if (!telemetry_and_audio_match ||
                    (!media_flags_match && !superseded_pending_media_flags)) {
                    add_failure(&result,
                                "session summary usability flags contradict validated files");
                }
            }
        } else if (summary_schema_version != 1) {
            add_failure(&result, "unsupported session_summary.json schema_version");
        }
        result.telemetry_usable = telemetry_usable;
        result.audio_usable = audio_usable;
        result.video_usable = video_usable;
        result.multimodal_usable = multimodal_usable;
        if (result.mode == "formal" && !summary.value("formal_training_candidate", false) &&
            !recovered_video_was_only_invalidity) {
            add_failure(&result, "Formal Session不是正式训练候选数据");
        }
        if (summary.contains("quality_warnings") && summary.at("quality_warnings").is_array()) {
            for (const auto& warning : summary.at("quality_warnings")) if (warning.is_string()) {
                add_warning(&result, warning.get<std::string>());
            }
        }
        if (!has_unique_final_session_end(session / "instructor_marks.jsonl", &result)) {
            add_failure(&result, "没有找到session_end标记");
        }
    } catch (const std::exception& error) {
        add_failure(&result, std::string("验证异常: ") + error.what());
    }
    result.passed = result.failures.empty();
    return result;
}

ValidationResult validate_session_with_video_recovery(
    const std::filesystem::path& session_directory) {
    std::string recovery_error;
    bool recovery_attempted = false;
    try {
        const auto session = std::filesystem::weakly_canonical(session_directory);
        const auto capture_path = session / "video_manifest.json";
        if (std::filesystem::is_regular_file(capture_path)) {
            const auto capture = read_json(capture_path);
            const bool resumable =
                capture.value("schema_version", 0) == 3 &&
                capture.value("requested", false) &&
                capture.value("backend", std::string{}) == "xplane_avi" &&
                !capture.value("content_valid", false) &&
                capture.contains("processing") && capture.at("processing").is_object() &&
                capture.at("processing").value("resumable", false);
            if (resumable) {
                const auto sessions_directory = session.parent_path();
                const auto collector_directory = sessions_directory.parent_path();
                if (sessions_directory.filename() != "sessions" ||
                    !std::filesystem::is_directory(collector_directory / "tools")) {
                    recovery_error =
                        "cannot derive the collector root for resumable video processing";
                } else {
                    adaptive::VideoTranscodeConfig config;
                    const auto config_path = session / "video_config_snapshot.json";
                    if (std::filesystem::is_regular_file(config_path)) {
                        config.ffmpeg_relative_path =
                            adaptive::load_video_config(config_path).ffmpeg_relative_path;
                    }
                    adaptive::VideoTranscoder transcoder;
                    recovery_attempted = true;
                    if (transcoder.start_or_resume(config, collector_directory, session,
                                                   &recovery_error)) {
                        auto status = transcoder.status();
                        while (status.running) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(100));
                            status = transcoder.poll();
                        }
                        if (status.failed && recovery_error.empty()) {
                            recovery_error = status.error;
                        }
                    }
                }
            }
        }
    } catch (const std::exception& error) {
        recovery_error = error.what();
    }

    auto result = validate_session(session_directory);
    if (!recovery_error.empty() && recovery_error != "already_processing") {
        result.video_processing_error = recovery_error;
        add_warning(&result, "video_recovery_failed");
        if (result.video_required) {
            add_failure(&result, "video recovery failed: " + recovery_error);
        }
    } else if (recovery_attempted && result.video_processing_status == "completed") {
        add_warning(&result, "video_processing_recovered");
    }
    result.passed = result.failures.empty();
    return result;
}

std::optional<SiteIdentifiers> load_site_identifiers(const std::filesystem::path& xplane_root) {
    try {
        const auto path = xplane_root / "CoPilotAdaptiveDataCollector/site.json";
        if (!std::filesystem::exists(path)) return std::nullopt;
        const auto value = read_json(path);
        SiteIdentifiers site{value.value("site_id", ""), value.value("station_id", ""),
                             value.value("hardware_profile_id", "")};
        return site;
    } catch (...) { return std::nullopt; }
}

std::optional<std::filesystem::path> load_last_xplane_root() {
    try {
        const auto path = local_settings_path();
        if (path.empty() || !std::filesystem::exists(path)) return std::nullopt;
        const auto value = read_json(path);
        if (!value.contains("xplane_root") || !value.at("xplane_root").is_string()) return std::nullopt;
        return std::filesystem::u8path(value.at("xplane_root").get<std::string>());
    } catch (...) { return std::nullopt; }
}

void save_last_xplane_root(const std::filesystem::path& xplane_root) {
    const auto path = local_settings_path();
    if (path.empty()) return;
    write_text_atomic(path, json{{"schema_version", 1}, {"xplane_root", xplane_root.u8string()}}.dump(2) + "\n");
}

}  // namespace adaptive::manager
