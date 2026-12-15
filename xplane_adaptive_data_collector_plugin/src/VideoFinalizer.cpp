#include "Sha256.h"
#include "VideoCapture.h"
#include "VideoTranscoder.h"

#include <nlohmann/json.hpp>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using json = nlohmann::json;
namespace fs = std::filesystem;
constexpr auto kSourceCloseTimeout = std::chrono::seconds(120);
constexpr auto kPollInterval = std::chrono::milliseconds(200);
constexpr const char* kJobFilename = "video_finalize.json";

json read_json(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot read " + path.u8string());
    return json::parse(input);
}

void write_text(const fs::path& path, const std::string& text) {
    auto temporary = path;
    temporary += ".finalizer.tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        output << text;
        output.close();
        if (!output) throw std::runtime_error("Cannot write " + path.u8string());
    }
    if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        throw std::runtime_error("Cannot commit " + path.u8string());
    }
}

void write_json(const fs::path& path, const json& value) {
    write_text(path, value.dump(2) + "\n");
}

void update_metadata(const fs::path& session, const char* name, const json& value) {
    write_json(session / name, value);
    // Keep existing telemetry/audio hashes; only this small metadata file changed.
    const auto checksums = session / "checksums.sha256";
    std::ifstream input(checksums, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot read session checksums");
    std::ostringstream output;
    std::string line;
    bool found = false;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.size() > 66 && line.substr(66) == name) {
            output << adaptive::sha256_file(session / name) << "  " << name << '\n';
            found = true;
        } else {
            output << line << '\n';
        }
    }
    input.close();
    if (!found) throw std::runtime_error("Missing metadata checksum entry");
    write_text(checksums, output.str());
}

void attach_source(const fs::path& session, const json& job) {
    if (fs::is_regular_file(session / adaptive::kVideoTranscodeCheckpointFilename)) return;
    const auto source_text = job.value("source_path", std::string{});
    if (source_text.empty()) return;  // Already attached, before a transcode was started.
    const auto source = fs::u8path(source_text);
    const auto deadline = std::chrono::steady_clock::now() + kSourceCloseTimeout;
    std::string error = "Native video did not close before the finalization timeout";
    while (std::chrono::steady_clock::now() < deadline) {
        const auto probe = adaptive::probe_exclusive_read(source);
        if (probe.status == adaptive::ExclusiveFileStatus::Ready) {
            const auto container = adaptive::detect_video_container(source);
            if (container && (*container == "avi" || *container == "mov") && fs::file_size(source) > 0) {
                const auto destination = session / ("screen_recording." + *container);
                if (adaptive::move_video_file(source, destination, &error)) {
                    auto capture = read_json(session / "video_manifest.json");
                    const auto size = fs::file_size(destination);
                    capture["source_capture_valid"] = true;
                    capture["source_preserved_on_failure"] = true;
                    capture["stored_filename"] = destination.filename().u8string();
                    capture["container"] = *container;
                    capture["file_size_bytes"] = size;
                    capture["source"] = {
                        {"original_filename", source.filename().u8string()},
                        {"stored_filename", destination.filename().u8string()},
                        {"container", *container}, {"file_size_bytes", size}, {"preserved", true},
                    };
                    capture["processing"]["resumable"] = true;
                    update_metadata(session, "video_manifest.json", capture);
                    auto summary = read_json(session / "session_summary.json");
                    summary["video"]["stored_filename"] = capture.at("stored_filename");
                    summary["video"]["file_size_bytes"] = size;
                    update_metadata(session, "session_summary.json", summary);
                    return;
                }
            }
        }
        std::this_thread::sleep_for(kPollInterval);
    }
    throw std::runtime_error(error);
}

void complete_metadata(const fs::path& session, const adaptive::VideoTranscodeStatus& result) {
    auto capture = read_json(session / "video_manifest.json");
    capture["capture_valid"] = true;
    capture["content_valid"] = true;
    capture["status"] = "attached";
    capture["error"] = "";
    capture["stored_filename"] = adaptive::kVideoTranscodeFinalFilename;
    capture["container"] = "mp4";
    capture["file_size_bytes"] = fs::file_size(result.output_path);
    capture["source"]["preserved"] = false;
    capture["source_preserved_on_failure"] = false;
    capture["processing"]["status"] = "completed";
    capture["processing"]["resumable"] = false;
    capture["content_validation"] = {
        {"performed", true}, {"source_duration_us", result.source_duration_us},
        {"output_duration_us", result.output_duration_us}, {"duration_us", result.duration_us},
        {"black_duration_us", result.black_duration_us}, {"nonblack", true},
    };
    update_metadata(session, "video_manifest.json", capture);
    auto summary = read_json(session / "session_summary.json");
    for (const auto* key : {"capture_valid", "status", "error", "stored_filename",
                            "file_size_bytes", "content_validation"}) {
        summary["video"][key] = capture.at(key);
    }
    summary["video"]["processing_status"] = "completed";
    summary["video_usable"] = true;
    summary["multimodal_usable"] = summary.value("telemetry_usable", false) &&
                                   summary.value("audio_usable", false);
    for (const auto* key : {"quality_reasons", "quality_warnings"}) {
        auto& reasons = summary.at(key);
        reasons.erase(std::remove(reasons.begin(), reasons.end(), json("video_capture_invalid")),
                      reasons.end());
    }
    summary["collection_valid"] = summary.at("quality_reasons").empty() &&
                                   !summary.value("writer_failed", false);
    const auto manifest = read_json(session / "manifest.json");
    summary["formal_training_candidate"] = manifest.value("mode", std::string{}) == "formal" &&
                                           summary.at("collection_valid").get<bool>();
    update_metadata(session, "session_summary.json", summary);
}
}  // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc != 2) return 2;
    const fs::path session = fs::absolute(argv[1]);
    const auto job_path = session / kJobFilename;
    json job;
    try {
        job = read_json(job_path);
        const auto manifest = read_json(session / "manifest.json");
        if (!manifest.value("complete", false)) throw std::runtime_error("Session is not finalized");
        job["status"] = "waiting_for_source";
        write_json(job_path, job);
        attach_source(session, job);
        adaptive::VideoTranscodeConfig config;
        config.ffmpeg_relative_path = fs::u8path(job.at("ffmpeg_relative_path").get<std::string>());
        adaptive::VideoTranscoder transcoder;
        std::string error;
        if (!transcoder.start_or_resume(config, session.parent_path().parent_path(), session, &error)) {
            throw std::runtime_error(error);
        }
        job["status"] = "compressing";
        write_json(job_path, job);
        auto result = transcoder.status();
        while (!result.finished) {
            std::this_thread::sleep_for(kPollInterval);
            result = transcoder.poll();
        }
        if (result.failed) throw std::runtime_error(result.error);
        complete_metadata(session, result);
        job["status"] = "completed";
        job["error"] = "";
        write_json(job_path, job);
        return 0;
    } catch (const std::exception& error) {
        try {
            if (!job.is_object()) job = json::object();
            job["status"] = "failed";
            job["error"] = error.what();
            write_json(job_path, job);
        } catch (...) {}
        return 1;
    }
}
