#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace adaptive {

struct SessionStartRequest {
    std::filesystem::path collector_root;
    std::string mode;
    nlohmann::json manifest;
    std::string profile_snapshot;
    std::string calibration_snapshot;
    nlohmann::json session_setup_snapshot;
    std::string audio_config_snapshot;
    std::string video_config_snapshot;
};

class SessionWriter {
public:
    SessionWriter() = default;
    ~SessionWriter();
    SessionWriter(const SessionWriter&) = delete;
    SessionWriter& operator=(const SessionWriter&) = delete;

    void start(const SessionStartRequest& request);
    bool write_controls(std::uint64_t sequence, std::int64_t epoch_ms, std::int64_t elapsed_us,
                        const std::vector<double>& values);
    bool write_states(std::uint64_t sequence, std::int64_t epoch_ms, std::int64_t elapsed_us,
                      const std::vector<double>& values);
    bool write_states(std::uint64_t sequence, std::int64_t epoch_ms, std::int64_t elapsed_us,
                      const std::vector<double>& values, const std::vector<bool>& validity);
    bool write_mark(const nlohmann::json& mark);
    bool flush();
    std::filesystem::path finish(const nlohmann::json& summary);
    void abort(const std::string& reason) noexcept;

    bool active() const { return active_; }
    bool failed() const { return failed_; }
    const std::string& failure_reason() const { return failure_reason_; }
    const std::filesystem::path& partial_directory() const { return partial_directory_; }
    const std::filesystem::path& final_directory() const { return final_directory_; }

private:
    bool write_line(std::ofstream& stream, const nlohmann::json& record, const char* label);
    void close_streams() noexcept;
    void write_checksums();

    bool active_ = false;
    bool failed_ = false;
    std::string failure_reason_;
    std::filesystem::path partial_directory_;
    std::filesystem::path final_directory_;
    std::ofstream controls_;
    std::ofstream states_;
    std::ofstream marks_;
};

}  // namespace adaptive
