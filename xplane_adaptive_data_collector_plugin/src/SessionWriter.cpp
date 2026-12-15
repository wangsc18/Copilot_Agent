#include "SessionWriter.h"

#include "Sha256.h"

#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace adaptive {
namespace {

using json = nlohmann::json;

std::string make_session_id() {
    const auto now = std::chrono::system_clock::now();
    const auto epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    const std::time_t time = std::chrono::system_clock::to_time_t(now);
    std::tm local{};
    localtime_s(&local, &time);
    std::ostringstream out;
    out << std::put_time(&local, "%Y%m%d-%H%M%S") << '-' << std::setw(3) << std::setfill('0') << (epoch_ms % 1000);
    return out.str();
}

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot create file: " + path.string());
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!output) throw std::runtime_error("cannot write file: " + path.string());
}

}  // namespace

SessionWriter::~SessionWriter() {
    if (active_) abort("writer_destroyed_while_active");
}

void SessionWriter::start(const SessionStartRequest& request) {
    if (active_) throw std::logic_error("session is already active");
    if (request.mode != "survey" && request.mode != "formal") throw std::invalid_argument("invalid session mode");
    failed_ = false;
    failure_reason_.clear();

    const auto sessions = request.collector_root / "sessions";
    std::filesystem::create_directories(sessions);
    std::string session_id = make_session_id();
    final_directory_ = sessions / session_id;
    for (int suffix = 1; std::filesystem::exists(final_directory_) ||
                         std::filesystem::exists(final_directory_.string() + ".partial"); ++suffix) {
        final_directory_ = sessions / (session_id + '-' + std::to_string(suffix));
    }
    partial_directory_ = final_directory_.string() + ".partial";
    std::filesystem::create_directory(partial_directory_);

    auto manifest = request.manifest;
    manifest["session_id"] = final_directory_.filename().string();
    manifest["mode"] = request.mode;
    manifest["complete"] = false;
    write_text(partial_directory_ / "manifest.json", manifest.dump(2) + "\n");
    write_text(partial_directory_ / "profile_snapshot.json", request.profile_snapshot);
    write_text(partial_directory_ / "calibration_snapshot.json", request.calibration_snapshot);
    write_text(partial_directory_ / "session_setup_snapshot.json", request.session_setup_snapshot.dump(2) + "\n");
    if (!request.audio_config_snapshot.empty()) {
        write_text(partial_directory_ / "audio_config_snapshot.json", request.audio_config_snapshot);
    }
    if (!request.video_config_snapshot.empty()) {
        write_text(partial_directory_ / "video_config_snapshot.json", request.video_config_snapshot);
    }

    controls_.open(partial_directory_ / "controls.jsonl", std::ios::binary | std::ios::app);
    states_.open(partial_directory_ / "states.jsonl", std::ios::binary | std::ios::app);
    marks_.open(partial_directory_ / "instructor_marks.jsonl", std::ios::binary | std::ios::app);
    if (!controls_ || !states_ || !marks_) {
        close_streams();
        throw std::runtime_error("cannot open session JSONL files");
    }
    active_ = true;
}

bool SessionWriter::write_line(std::ofstream& stream, const json& record, const char* label) {
    if (!active_ || failed_) return false;
    try {
        stream << record.dump() << '\n';
        if (!stream) throw std::runtime_error(std::string("write failed: ") + label);
        return true;
    } catch (const std::exception& error) {
        failed_ = true;
        failure_reason_ = error.what();
        return false;
    }
}

bool SessionWriter::write_controls(std::uint64_t sequence, std::int64_t epoch_ms, std::int64_t elapsed_us,
                                   const std::vector<double>& values) {
    return write_line(controls_, {{"seq", sequence}, {"t_ms", epoch_ms}, {"elapsed_us", elapsed_us}, {"u", values}},
                      "controls.jsonl");
}

bool SessionWriter::write_states(std::uint64_t sequence, std::int64_t epoch_ms, std::int64_t elapsed_us,
                                 const std::vector<double>& values) {
    return write_line(states_, {{"seq", sequence}, {"t_ms", epoch_ms}, {"elapsed_us", elapsed_us}, {"x", values}},
                      "states.jsonl");
}

bool SessionWriter::write_states(std::uint64_t sequence, std::int64_t epoch_ms, std::int64_t elapsed_us,
                                 const std::vector<double>& values, const std::vector<bool>& validity) {
    if (validity.size() != values.size()) {
        failed_ = true;
        failure_reason_ = "state validity mask length does not match state vector";
        return false;
    }
    return write_line(states_, {{"seq", sequence}, {"t_ms", epoch_ms}, {"elapsed_us", elapsed_us},
                                {"x", values}, {"valid", validity}},
                      "states.jsonl");
}

bool SessionWriter::write_mark(const json& mark) {
    return write_line(marks_, mark, "instructor_marks.jsonl");
}

bool SessionWriter::flush() {
    if (!active_ || failed_) return false;
    controls_.flush();
    states_.flush();
    marks_.flush();
    if (!controls_ || !states_ || !marks_) {
        failed_ = true;
        failure_reason_ = "failed to flush session files";
        return false;
    }
    return true;
}

void SessionWriter::close_streams() noexcept {
    if (controls_.is_open()) { controls_.flush(); controls_.close(); }
    if (states_.is_open()) { states_.flush(); states_.close(); }
    if (marks_.is_open()) { marks_.flush(); marks_.close(); }
}

void SessionWriter::write_checksums() {
    std::vector<std::string> files = {
        "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json", "controls.jsonl",
        "states.jsonl", "instructor_marks.jsonl", "session_summary.json",
    };
    static const char* optional_files[] = {
        "audio_config_snapshot.json", "audio.wav", "audio_timing.jsonl", "audio_manifest.json",
        "video_config_snapshot.json", "video_encoder.log", "video_manifest.json",
    };
    for (const char* name : optional_files) {
        if (std::filesystem::is_regular_file(partial_directory_ / name)) files.emplace_back(name);
    }
    std::ofstream output(partial_directory_ / "checksums.sha256", std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot create checksums.sha256");
    for (const auto& name : files) {
        output << sha256_file(partial_directory_ / name) << "  " << name << '\n';
    }
    if (!output) throw std::runtime_error("cannot write checksums.sha256");
}

std::filesystem::path SessionWriter::finish(const json& summary) {
    if (!active_) throw std::logic_error("no active session");
    if (!failed_) (void)flush();
    close_streams();
    const bool complete = !failed_;
    try {
        auto final_summary = summary;
        final_summary["complete"] = complete;
        final_summary["writer_failed"] = failed_;
        if (failed_) {
            final_summary["writer_failure_reason"] = failure_reason_;
            final_summary["collection_valid"] = false;
            final_summary["formal_training_candidate"] = false;
        }
        write_text(partial_directory_ / "session_summary.json", final_summary.dump(2) + "\n");

        auto manifest = json::parse([&]() {
            std::ifstream input(partial_directory_ / "manifest.json", std::ios::binary);
            std::ostringstream text;
            text << input.rdbuf();
            return text.str();
        }());
        manifest["complete"] = complete;
        write_text(partial_directory_ / "manifest.json", manifest.dump(2) + "\n");
        write_checksums();
        if (complete) std::filesystem::rename(partial_directory_, final_directory_);
        active_ = false;
        return complete ? final_directory_ : partial_directory_;
    } catch (...) {
        active_ = false;
        throw;
    }
}

void SessionWriter::abort(const std::string& reason) noexcept {
    if (!active_) return;
    close_streams();
    try {
        write_text(partial_directory_ / "ABORTED.txt", reason + "\n");
    } catch (...) {
    }
    active_ = false;
}

}  // namespace adaptive
