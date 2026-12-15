#include "VideoConfig.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace adaptive {
namespace {

using json = nlohmann::json;

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open video config: " + path.string());
    std::ostringstream text;
    text << input.rdbuf();
    if (!input.good() && !input.eof()) throw std::runtime_error("cannot read video config: " + path.string());
    return text.str();
}

VideoCaptureTarget parse_capture_target(const std::string& value) {
    if (value == "xplane_window") return VideoCaptureTarget::XPlaneWindow;
    if (value == "desktop") return VideoCaptureTarget::Desktop;
    throw std::runtime_error("video capture_target must be xplane_window or desktop");
}

VideoBackend parse_backend(const std::string& value) {
    if (value == "ffmpeg") return VideoBackend::Ffmpeg;
    if (value == "xplane_avi") return VideoBackend::XPlaneAvi;
    throw std::runtime_error("video backend must be ffmpeg or xplane_avi");
}

VideoEncoder parse_encoder(const std::string& value) {
    if (value == "libx264") return VideoEncoder::Libx264;
    if (value == "h264_mf") return VideoEncoder::MediaFoundationH264;
    throw std::runtime_error("video encoder must be libx264 or h264_mf");
}

void validate_relative_executable_path(const std::filesystem::path& path) {
    if (path.empty() || path.is_absolute() || path.has_root_name() || path.has_root_directory()) {
        throw std::runtime_error("video ffmpeg_relative_path must be a non-empty relative path");
    }
    for (const auto& component : path) {
        if (component == "..") throw std::runtime_error("video ffmpeg_relative_path must not contain '..'");
        if (component.native().find(L'\0') != std::wstring::npos) {
            throw std::runtime_error("video ffmpeg_relative_path contains a null character");
        }
    }
    if (path.filename().empty()) throw std::runtime_error("video ffmpeg_relative_path must name a file");
}

void validate_video_config_fields(const VideoConfig& config) {
    if (config.schema_version != kVideoConfigSchemaVersion) {
        throw std::runtime_error("unsupported video config schema_version");
    }
    (void)video_backend_name(config.backend);
    (void)video_capture_target_name(config.capture_target);
    (void)video_encoder_name(config.encoder);
    validate_relative_executable_path(config.ffmpeg_relative_path);
    if (config.frame_rate_hz < 1 || config.frame_rate_hz > 30) {
        throw std::runtime_error("video frame_rate_hz must be in [1,30]");
    }
    if (config.max_width_px < 320 || config.max_width_px > 3'840 || config.max_width_px % 2 != 0) {
        throw std::runtime_error("video max_width_px must be an even value in [320,3840]");
    }
    if (config.bitrate_kbps < 128 || config.bitrate_kbps > 10'000) {
        throw std::runtime_error("video bitrate_kbps must be in [128,10000]");
    }
    if (config.stop_timeout_ms < 1'000 || config.stop_timeout_ms > 30'000) {
        throw std::runtime_error("video stop_timeout_ms must be in [1000,30000]");
    }
    if (config.startup_probe_ms < 100 || config.startup_probe_ms > 5'000) {
        throw std::runtime_error("video startup_probe_ms must be in [100,5000]");
    }
    if (config.minimum_free_space_mb < 256 || config.minimum_free_space_mb > 1'048'576) {
        throw std::runtime_error("video minimum_free_space_mb must be in [256,1048576]");
    }
    if (config.backend == VideoBackend::XPlaneAvi) {
        if (config.capture_target != VideoCaptureTarget::XPlaneWindow) {
            throw std::runtime_error("video xplane_avi backend requires capture_target=xplane_window");
        }
        if (config.encoder != VideoEncoder::Libx264) {
            throw std::runtime_error("video xplane_avi backend requires encoder=libx264");
        }
        if (config.frame_rate_hz != kXPlaneAviFrameRateHz ||
            config.max_width_px != kXPlaneAviMaxWidthPx ||
            config.bitrate_kbps != kXPlaneAviTranscodeBitrateKbps) {
            throw std::runtime_error(
                "video xplane_avi backend currently supports only 10 Hz, 960 px, and 800 kbps");
        }
    }
}

std::uint32_t read_uint32(const json& raw, const char* field, std::uint32_t default_value) {
    if (!raw.contains(field)) return default_value;
    const auto& value = raw.at(field);
    std::uint64_t parsed = 0;
    if (value.is_number_unsigned()) {
        parsed = value.get<std::uint64_t>();
    } else if (value.is_number_integer()) {
        const auto signed_value = value.get<std::int64_t>();
        if (signed_value < 0) throw std::runtime_error(std::string("video ") + field + " must not be negative");
        parsed = static_cast<std::uint64_t>(signed_value);
    } else {
        throw std::runtime_error(std::string("video ") + field + " must be an integer");
    }
    if (parsed > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error(std::string("video ") + field + " is too large");
    }
    return static_cast<std::uint32_t>(parsed);
}

}  // namespace

VideoConfig load_video_config(const std::filesystem::path& path) {
    const auto raw = json::parse(read_text(path));
    if (!raw.is_object()) throw std::runtime_error("video config must be a JSON object");
    const std::set<std::string> allowed = {
        "schema_version", "enabled", "required_in_formal", "backend", "ffmpeg_relative_path", "capture_target",
        "encoder", "frame_rate_hz", "max_width_px", "bitrate_kbps", "stop_timeout_ms",
        "startup_probe_ms", "minimum_free_space_mb", "draw_mouse",
    };
    for (auto it = raw.begin(); it != raw.end(); ++it) {
        if (allowed.find(it.key()) == allowed.end()) throw std::runtime_error("unknown video config field: " + it.key());
    }

    VideoConfig config;
    config.schema_version = raw.value("schema_version", 0);
    config.enabled = raw.value("enabled", true);
    config.required_in_formal = raw.value("required_in_formal", false);
    config.backend = parse_backend(raw.value("backend", std::string("xplane_avi")));
    const auto relative_path = raw.value("ffmpeg_relative_path", std::string("tools/ffmpeg.exe"));
    if (relative_path.find('\0') != std::string::npos) {
        throw std::runtime_error("video ffmpeg_relative_path contains a null character");
    }
    config.ffmpeg_relative_path = std::filesystem::u8path(relative_path);
    config.capture_target = parse_capture_target(raw.value("capture_target", std::string("xplane_window")));
    config.encoder = parse_encoder(raw.value("encoder", std::string("libx264")));
    config.frame_rate_hz = read_uint32(raw, "frame_rate_hz", config.frame_rate_hz);
    config.max_width_px = read_uint32(raw, "max_width_px", config.max_width_px);
    config.bitrate_kbps = read_uint32(raw, "bitrate_kbps", config.bitrate_kbps);
    config.stop_timeout_ms = read_uint32(raw, "stop_timeout_ms", config.stop_timeout_ms);
    config.startup_probe_ms = read_uint32(raw, "startup_probe_ms", config.startup_probe_ms);
    config.minimum_free_space_mb = read_uint32(raw, "minimum_free_space_mb", config.minimum_free_space_mb);
    config.draw_mouse = raw.value("draw_mouse", false);
    validate_video_config_fields(config);
    return config;
}

std::string serialize_video_config(const VideoConfig& config) {
    validate_video_config_fields(config);
    return json{{"schema_version", config.schema_version},
                {"enabled", config.enabled},
                {"required_in_formal", config.required_in_formal},
                {"backend", video_backend_name(config.backend)},
                {"ffmpeg_relative_path", config.ffmpeg_relative_path.generic_u8string()},
                {"capture_target", video_capture_target_name(config.capture_target)},
                {"encoder", video_encoder_name(config.encoder)},
                {"frame_rate_hz", config.frame_rate_hz},
                {"max_width_px", config.max_width_px},
                {"bitrate_kbps", config.bitrate_kbps},
                {"stop_timeout_ms", config.stop_timeout_ms},
                {"startup_probe_ms", config.startup_probe_ms},
                {"minimum_free_space_mb", config.minimum_free_space_mb},
                {"draw_mouse", config.draw_mouse}}
        .dump(2) + "\n";
}

void validate_video_config(const VideoConfig& config) {
    validate_video_config_fields(config);
}

std::string video_capture_target_name(VideoCaptureTarget target) {
    switch (target) {
        case VideoCaptureTarget::XPlaneWindow: return "xplane_window";
        case VideoCaptureTarget::Desktop: return "desktop";
    }
    throw std::logic_error("unknown video capture target");
}

std::string video_encoder_name(VideoEncoder encoder) {
    switch (encoder) {
        case VideoEncoder::Libx264: return "libx264";
        case VideoEncoder::MediaFoundationH264: return "h264_mf";
    }
    throw std::logic_error("unknown video encoder");
}

std::string video_backend_name(VideoBackend backend) {
    switch (backend) {
        case VideoBackend::Ffmpeg: return "ffmpeg";
        case VideoBackend::XPlaneAvi: return "xplane_avi";
    }
    throw std::logic_error("unknown video backend");
}

std::uint64_t estimated_video_bytes(const VideoConfig& config, std::uint64_t duration_seconds) {
    const auto bytes_per_second = static_cast<std::uint64_t>(config.bitrate_kbps) * 1'000ULL / 8ULL;
    if (duration_seconds != 0 && bytes_per_second > std::numeric_limits<std::uint64_t>::max() / duration_seconds) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return bytes_per_second * duration_seconds;
}

}  // namespace adaptive
