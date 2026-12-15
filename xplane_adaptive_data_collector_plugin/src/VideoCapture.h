#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace adaptive {

struct VideoFileIdentity {
    bool valid = false;
    std::uint32_t volume_serial = 0;
    std::uint64_t file_index = 0;

    bool operator==(const VideoFileIdentity& other) const {
        return valid && other.valid && volume_serial == other.volume_serial && file_index == other.file_index;
    }
};

struct VideoFileRecord {
    std::filesystem::path path;
    VideoFileIdentity identity;
    std::uintmax_t size_bytes = 0;
    std::filesystem::file_time_type last_write_time{};
    std::string container_extension;
};

struct VideoDirectorySnapshot {
    std::vector<VideoFileRecord> files;
    std::vector<std::string> warnings;
};

enum class ExclusiveFileStatus {
    Ready,
    Busy,
    Missing,
    Error,
};

struct ExclusiveFileProbe {
    ExclusiveFileStatus status = ExclusiveFileStatus::Error;
    std::string error;
};

VideoDirectorySnapshot snapshot_video_directory(const std::filesystem::path& directory);
std::vector<VideoFileRecord> new_video_candidates(const VideoDirectorySnapshot& baseline,
                                                  const VideoDirectorySnapshot& current);
std::optional<std::string> detect_video_container(const std::filesystem::path& path);
ExclusiveFileProbe probe_exclusive_read(const std::filesystem::path& path);
bool move_video_file(const std::filesystem::path& source, const std::filesystem::path& destination,
                     std::string* error);
bool should_block_external_video_toggle(bool ffmpeg_backend, bool internal_command,
                                        bool session_video_requested,
                                        bool start_command_issued, bool session_active);

}  // namespace adaptive
