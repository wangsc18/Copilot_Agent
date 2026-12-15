#include "VideoCapture.h"

#include <windows.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cwctype>
#include <system_error>

namespace adaptive {
namespace {

bool supported_extension(const std::filesystem::path& path) {
    std::wstring extension = path.extension().wstring();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](wchar_t character) {
        return static_cast<wchar_t>(std::towlower(character));
    });
    return extension == L".avi" || extension == L".mp4" || extension == L".mov" || extension == L".m4v";
}

std::wstring normalized_path(const std::filesystem::path& path) {
    std::error_code error;
    auto normalized = std::filesystem::weakly_canonical(path, error);
    std::wstring value = (error ? path.lexically_normal() : normalized).wstring();
    std::transform(value.begin(), value.end(), value.begin(), [](wchar_t character) {
        return static_cast<wchar_t>(std::towlower(character));
    });
    return value;
}

VideoFileIdentity file_identity(const std::filesystem::path& path) {
    const HANDLE handle = CreateFileW(path.c_str(), 0,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return {};
    BY_HANDLE_FILE_INFORMATION information{};
    const bool ok = GetFileInformationByHandle(handle, &information) != FALSE;
    CloseHandle(handle);
    if (!ok) return {};
    return {
        true,
        information.dwVolumeSerialNumber,
        (static_cast<std::uint64_t>(information.nFileIndexHigh) << 32U) |
            static_cast<std::uint64_t>(information.nFileIndexLow),
    };
}

std::optional<std::array<unsigned char, 16>> read_header(const std::filesystem::path& path) {
    const HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                      nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return std::nullopt;
    std::array<unsigned char, 16> bytes{};
    DWORD copied = 0;
    const bool ok = ReadFile(handle, bytes.data(), static_cast<DWORD>(bytes.size()), &copied, nullptr) != FALSE;
    CloseHandle(handle);
    if (!ok || copied < 12) return std::nullopt;
    return bytes;
}

bool same_path(const std::filesystem::path& left, const std::filesystem::path& right) {
    return normalized_path(left) == normalized_path(right);
}

std::string windows_error_message(DWORD code) {
    LPWSTR buffer = nullptr;
    const DWORD size = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                                          FORMAT_MESSAGE_IGNORE_INSERTS,
                                      nullptr, code, 0, reinterpret_cast<LPWSTR>(&buffer), 0, nullptr);
    if (size == 0 || buffer == nullptr) return "Win32 error " + std::to_string(code);
    std::wstring wide(buffer, size);
    LocalFree(buffer);
    while (!wide.empty() && (wide.back() == L'\r' || wide.back() == L'\n' || wide.back() == L' ')) wide.pop_back();
    if (wide.empty()) return "Win32 error " + std::to_string(code);
    const int required = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()),
                                             nullptr, 0, nullptr, nullptr);
    if (required <= 0) return "Win32 error " + std::to_string(code);
    std::string result(static_cast<std::size_t>(required), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()),
                        result.data(), required, nullptr, nullptr);
    return result;
}

}  // namespace

std::optional<std::string> detect_video_container(const std::filesystem::path& path) {
    const auto header = read_header(path);
    if (!header.has_value()) return std::nullopt;
    const auto& bytes = *header;
    if (bytes[0] == 'R' && bytes[1] == 'I' && bytes[2] == 'F' && bytes[3] == 'F' &&
        bytes[8] == 'A' && bytes[9] == 'V' && bytes[10] == 'I' && bytes[11] == ' ') {
        return "avi";
    }
    if (bytes[4] == 'f' && bytes[5] == 't' && bytes[6] == 'y' && bytes[7] == 'p') {
        const std::string brand(reinterpret_cast<const char*>(bytes.data() + 8), 4);
        if (brand == "qt  ") return "mov";
        return "mp4";
    }
    return std::nullopt;
}

VideoDirectorySnapshot snapshot_video_directory(const std::filesystem::path& directory) {
    VideoDirectorySnapshot snapshot;
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error)) {
        snapshot.warnings.push_back("video output directory is unavailable: " + directory.string());
        return snapshot;
    }
    std::filesystem::directory_iterator iterator(directory, error);
    const std::filesystem::directory_iterator end;
    while (!error && iterator != end) {
        const auto path = iterator->path();
        std::error_code item_error;
        if (iterator->is_regular_file(item_error) && !item_error && supported_extension(path)) {
            VideoFileRecord record;
            record.path = path;
            record.identity = file_identity(path);
            record.size_bytes = std::filesystem::file_size(path, item_error);
            if (item_error) record.size_bytes = 0;
            item_error.clear();
            record.last_write_time = std::filesystem::last_write_time(path, item_error);
            if (const auto container = detect_video_container(path); container.has_value()) {
                record.container_extension = *container;
            }
            snapshot.files.push_back(std::move(record));
        }
        iterator.increment(error);
    }
    if (error) snapshot.warnings.push_back("video output directory scan failed: " + error.message());
    return snapshot;
}

std::vector<VideoFileRecord> new_video_candidates(const VideoDirectorySnapshot& baseline,
                                                  const VideoDirectorySnapshot& current) {
    std::vector<VideoFileRecord> result;
    for (const auto& candidate : current.files) {
        bool existed = false;
        for (const auto& original : baseline.files) {
            const bool same_identity = candidate.identity == original.identity;
            const bool fallback_same_path = same_path(candidate.path, original.path) &&
                                            (!candidate.identity.valid || !original.identity.valid);
            if (!same_identity && !fallback_same_path) continue;
            existed = candidate.size_bytes == original.size_bytes &&
                      candidate.last_write_time == original.last_write_time;
            break;
        }
        if (!existed) result.push_back(candidate);
    }
    std::sort(result.begin(), result.end(), [](const VideoFileRecord& left, const VideoFileRecord& right) {
        return normalized_path(left.path) < normalized_path(right.path);
    });
    return result;
}

ExclusiveFileProbe probe_exclusive_read(const std::filesystem::path& path) {
    const HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING,
                                      FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle != INVALID_HANDLE_VALUE) {
        CloseHandle(handle);
        return {ExclusiveFileStatus::Ready, {}};
    }
    const DWORD code = GetLastError();
    if (code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND) {
        return {ExclusiveFileStatus::Missing, windows_error_message(code)};
    }
    if (code == ERROR_SHARING_VIOLATION || code == ERROR_LOCK_VIOLATION || code == ERROR_ACCESS_DENIED) {
        return {ExclusiveFileStatus::Busy, windows_error_message(code)};
    }
    return {ExclusiveFileStatus::Error, windows_error_message(code)};
}

bool move_video_file(const std::filesystem::path& source, const std::filesystem::path& destination,
                     std::string* error) {
    std::error_code filesystem_error;
    if (std::filesystem::exists(destination, filesystem_error)) {
        if (error != nullptr) *error = "video destination already exists";
        return false;
    }
    filesystem_error.clear();
    std::filesystem::rename(source, destination, filesystem_error);
    if (!filesystem_error) return true;
    if (error != nullptr) *error = filesystem_error.message();
    return false;
}

bool should_block_external_video_toggle(bool ffmpeg_backend, bool internal_command,
                                        bool session_video_requested,
                                        bool start_command_issued, bool session_active) {
    return !ffmpeg_backend && !internal_command && session_video_requested &&
           start_command_issued && session_active;
}

}  // namespace adaptive
