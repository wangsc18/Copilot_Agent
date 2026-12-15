#include "VideoTranscoder.h"

#include <nlohmann/json.hpp>
#include <windows.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cwctype>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace adaptive {
namespace {

using json = nlohmann::json;

constexpr std::size_t kMaximumLogTailBytes = 4'096;
constexpr std::int64_t kBlackDurationToleranceUs = 1'000;
constexpr const char* kSourceProbeProgressFilename = "video_source_probe_progress.txt";
constexpr const char* kSourceProbeLogFilename = "video_source_probe.log";
constexpr const char* kTranscodeProgressFilename = "video_transcode_progress.txt";
constexpr const char* kValidationProgressFilename = "video_validation_progress.txt";
constexpr const char* kCheckpointTemporaryFilename = "video_processing.tmp";

void close_handle(HANDLE* handle) noexcept {
    if (handle != nullptr && *handle != nullptr && *handle != INVALID_HANDLE_VALUE) {
        CloseHandle(*handle);
        *handle = nullptr;
    }
}

std::string to_utf8(const std::wstring& value) {
    if (value.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(),
                                         static_cast<int>(value.size()), nullptr, 0, nullptr, nullptr);
    if (size <= 0) return {};
    std::string output(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()),
                        output.data(), size, nullptr, nullptr);
    return output;
}

std::string windows_error_message(const char* operation, DWORD code = GetLastError()) {
    LPWSTR buffer = nullptr;
    const DWORD size = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                                          FORMAT_MESSAGE_IGNORE_INSERTS,
                                      nullptr, code, 0, reinterpret_cast<LPWSTR>(&buffer), 0, nullptr);
    std::string detail;
    if (size != 0 && buffer != nullptr) {
        std::wstring wide(buffer, size);
        while (!wide.empty() &&
               (wide.back() == L'\r' || wide.back() == L'\n' || wide.back() == L' ')) {
            wide.pop_back();
        }
        detail = to_utf8(wide);
    }
    if (buffer != nullptr) LocalFree(buffer);
    std::ostringstream output;
    output << operation << " failed (Win32=" << code;
    if (!detail.empty()) output << ": " << detail;
    output << ')';
    return output.str();
}

std::wstring lower_path_component(std::wstring value) {
    std::transform(value.begin(), value.end(), value.begin(), [](wchar_t character) {
        return static_cast<wchar_t>(std::towlower(character));
    });
    return value;
}

bool path_is_within(const std::filesystem::path& root, const std::filesystem::path& candidate) {
    auto root_it = root.begin();
    auto candidate_it = candidate.begin();
    for (; root_it != root.end(); ++root_it, ++candidate_it) {
        if (candidate_it == candidate.end() ||
            lower_path_component(root_it->native()) != lower_path_component(candidate_it->native())) {
            return false;
        }
    }
    return true;
}

bool plain_filename(const std::filesystem::path& value) {
    return !value.empty() && value == value.filename() && value.filename() != L"." &&
           value.filename() != L"..";
}

std::filesystem::path resolve_ffmpeg_executable(const VideoTranscodeConfig& config,
                                                const std::filesystem::path& collector_directory) {
    if (config.ffmpeg_relative_path.empty() || config.ffmpeg_relative_path.is_absolute()) {
        throw std::runtime_error("ffmpeg_relative_path must be a non-empty relative path");
    }
    for (const auto& component : config.ffmpeg_relative_path) {
        if (component == "..") throw std::runtime_error("ffmpeg_relative_path must not contain '..'");
    }
    std::error_code error;
    const auto root = std::filesystem::weakly_canonical(collector_directory, error);
    if (error || !std::filesystem::is_directory(root)) {
        throw std::runtime_error("collector directory is unavailable");
    }
    error.clear();
    const auto executable = std::filesystem::weakly_canonical(root / config.ffmpeg_relative_path, error);
    if (error || !path_is_within(root, executable) || !std::filesystem::is_regular_file(executable)) {
        throw std::runtime_error("configured ffmpeg executable is missing or outside the collector directory");
    }
    return executable;
}

std::wstring quote_windows_argument(const std::wstring& value) {
    if (!value.empty() && value.find_first_of(L" \t\n\v\"") == std::wstring::npos) return value;
    std::wstring quoted(1, L'"');
    std::size_t backslashes = 0;
    for (const wchar_t character : value) {
        if (character == L'\\') {
            ++backslashes;
        } else if (character == L'"') {
            quoted.append(backslashes * 2 + 1, L'\\');
            quoted.push_back(L'"');
            backslashes = 0;
        } else {
            quoted.append(backslashes, L'\\');
            quoted.push_back(character);
            backslashes = 0;
        }
    }
    quoted.append(backslashes * 2, L'\\');
    quoted.push_back(L'"');
    return quoted;
}

std::wstring make_command_line(const std::filesystem::path& executable,
                               const std::vector<std::wstring>& arguments) {
    std::wstring result = quote_windows_argument(executable.native());
    for (const auto& argument : arguments) {
        result.push_back(L' ');
        result += quote_windows_argument(argument);
    }
    return result;
}

std::wstring lower_extension(const std::filesystem::path& path) {
    auto extension = path.extension().wstring();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](wchar_t character) {
        return static_cast<wchar_t>(std::towlower(character));
    });
    return extension;
}

bool source_container_matches(const std::filesystem::path& path) {
    const auto extension = lower_extension(path);
    if (extension != L".avi" && extension != L".mov") return false;
    std::ifstream input(path, std::ios::binary);
    std::array<unsigned char, 12> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (input.gcount() != static_cast<std::streamsize>(bytes.size())) return false;
    if (extension == L".avi") {
        return bytes[0] == 'R' && bytes[1] == 'I' && bytes[2] == 'F' && bytes[3] == 'F' &&
               bytes[8] == 'A' && bytes[9] == 'V' && bytes[10] == 'I' && bytes[11] == ' ';
    }
    return bytes[4] == 'f' && bytes[5] == 't' && bytes[6] == 'y' && bytes[7] == 'p';
}

struct SourceStamp {
    std::uintmax_t size_bytes = 0;
    std::int64_t write_time_ticks = 0;
};

SourceStamp source_stamp(const std::filesystem::path& path) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error) throw std::runtime_error("cannot read source video size: " + error.message());
    const auto write_time = std::filesystem::last_write_time(path, error);
    if (error) throw std::runtime_error("cannot read source video timestamp: " + error.message());
    return {size, static_cast<std::int64_t>(write_time.time_since_epoch().count())};
}

bool source_matches_stamp(const std::filesystem::path& path, const SourceStamp& expected) {
    try {
        const auto actual = source_stamp(path);
        return actual.size_bytes == expected.size_bytes &&
               actual.write_time_ticks == expected.write_time_ticks;
    } catch (...) {
        return false;
    }
}

std::vector<std::filesystem::path> source_candidates(const std::filesystem::path& session) {
    std::vector<std::filesystem::path> result;
    std::error_code error;
    std::filesystem::directory_iterator iterator(session, error);
    const std::filesystem::directory_iterator end;
    while (!error && iterator != end) {
        std::error_code item_error;
        if (iterator->is_regular_file(item_error) && !item_error) {
            const auto extension = lower_extension(iterator->path());
            if (extension == L".avi" || extension == L".mov") result.push_back(iterator->path());
        }
        iterator.increment(error);
    }
    if (error) throw std::runtime_error("cannot scan session video files: " + error.message());
    std::sort(result.begin(), result.end());
    return result;
}

void atomic_write_text(const std::filesystem::path& path,
                       const std::filesystem::path& temporary_path,
                       const std::string& value) {
    HANDLE file = CreateFileW(temporary_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(windows_error_message("CreateFile(checkpoint temporary)"));
    }
    std::size_t offset = 0;
    try {
        while (offset < value.size()) {
            const auto remaining = value.size() - offset;
            const DWORD requested = static_cast<DWORD>((std::min)(
                remaining, static_cast<std::size_t>((std::numeric_limits<DWORD>::max)())));
            DWORD written = 0;
            if (!WriteFile(file, value.data() + offset, requested, &written, nullptr) || written == 0) {
                throw std::runtime_error(windows_error_message("WriteFile(checkpoint)"));
            }
            offset += written;
        }
        if (!FlushFileBuffers(file)) {
            throw std::runtime_error(windows_error_message("FlushFileBuffers(checkpoint)"));
        }
        close_handle(&file);
        if (!MoveFileExW(temporary_path.c_str(), path.c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            throw std::runtime_error(windows_error_message("MoveFileEx(checkpoint)"));
        }
    } catch (...) {
        close_handle(&file);
        throw;
    }
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open file: " + path.filename().string());
    std::ostringstream output;
    output << input.rdbuf();
    if (!input.good() && !input.eof()) {
        throw std::runtime_error("cannot read file: " + path.filename().string());
    }
    return output.str();
}

std::string read_log_tail(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return {};
    input.seekg(0, std::ios::end);
    const auto length = static_cast<std::streamoff>(input.tellg());
    if (length <= 0) return {};
    const auto count = static_cast<std::streamoff>((std::min)(
        static_cast<std::uint64_t>(length), static_cast<std::uint64_t>(kMaximumLogTailBytes)));
    input.seekg(-count, std::ios::end);
    std::string text(static_cast<std::size_t>(count), '\0');
    input.read(text.data(), count);
    while (!text.empty() && (text.back() == '\r' || text.back() == '\n')) text.pop_back();
    return text;
}

bool parse_int64(const std::string& value, std::int64_t* output) {
    if (value.empty() || output == nullptr) return false;
    std::int64_t parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size()) return false;
    *output = parsed;
    return true;
}

struct ProgressResult {
    bool complete = false;
    std::int64_t frames = 0;
    std::int64_t duration_us = 0;
};

ProgressResult parse_progress(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return {};
    ProgressResult result;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto separator = line.find('=');
        if (separator == std::string::npos) continue;
        const auto key = line.substr(0, separator);
        const auto value = line.substr(separator + 1);
        std::int64_t parsed = 0;
        if (key == "frame" && parse_int64(value, &parsed)) result.frames = parsed;
        else if (key == "out_time_us" && parse_int64(value, &parsed)) result.duration_us = parsed;
        else if (key == "progress" && value == "end") result.complete = true;
    }
    return result;
}

std::int64_t parse_black_duration_us(const std::filesystem::path& path) {
    const auto text = read_text(path);
    constexpr const char* marker = "black_duration:";
    std::size_t cursor = 0;
    long double seconds = 0.0L;
    while ((cursor = text.find(marker, cursor)) != std::string::npos) {
        cursor += std::char_traits<char>::length(marker);
        std::size_t end = cursor;
        while (end < text.size() &&
               ((text[end] >= '0' && text[end] <= '9') || text[end] == '.' || text[end] == '-')) {
            ++end;
        }
        if (end == cursor) continue;
        try {
            const long double value = std::stold(text.substr(cursor, end - cursor));
            if (std::isfinite(value) && value > 0.0L) seconds += value;
        } catch (...) {
        }
        cursor = end;
    }
    const long double microseconds = seconds * 1'000'000.0L;
    if (microseconds >= static_cast<long double>((std::numeric_limits<std::int64_t>::max)())) {
        return (std::numeric_limits<std::int64_t>::max)();
    }
    return static_cast<std::int64_t>(std::llround(microseconds));
}

std::int64_t duration_tolerance_us(std::int64_t source_duration_us) {
    if (source_duration_us <= 0) return kVideoDurationAbsoluteToleranceUs;
    const long double relative =
        std::ceil(static_cast<long double>(source_duration_us) *
                  static_cast<long double>(kVideoDurationRelativeTolerance));
    if (relative >= static_cast<long double>((std::numeric_limits<std::int64_t>::max)())) {
        return (std::numeric_limits<std::int64_t>::max)();
    }
    return (std::max)(kVideoDurationAbsoluteToleranceUs,
                      static_cast<std::int64_t>(relative));
}

bool video_durations_match(std::int64_t source_duration_us,
                           std::int64_t output_duration_us) {
    if (source_duration_us <= 0 || output_duration_us <= 0) return false;
    const auto difference = source_duration_us >= output_duration_us
                                ? source_duration_us - output_duration_us
                                : output_duration_us - source_duration_us;
    return difference <= duration_tolerance_us(source_duration_us);
}

VideoTranscodePhase phase_from_name(const std::string& value) {
    if (value == "probing_source") return VideoTranscodePhase::ProbingSource;
    if (value == "transcoding") return VideoTranscodePhase::Transcoding;
    if (value == "validating") return VideoTranscodePhase::Validating;
    if (value == "ready_to_commit") return VideoTranscodePhase::ReadyToCommit;
    if (value == "output_committed") return VideoTranscodePhase::OutputCommitted;
    if (value == "completed") return VideoTranscodePhase::Completed;
    if (value == "failed") return VideoTranscodePhase::Failed;
    throw std::runtime_error("checkpoint contains an unknown state");
}

}  // namespace

const char* video_transcode_phase_name(VideoTranscodePhase phase) noexcept {
    switch (phase) {
        case VideoTranscodePhase::Idle: return "idle";
        case VideoTranscodePhase::ProbingSource: return "probing_source";
        case VideoTranscodePhase::Transcoding: return "transcoding";
        case VideoTranscodePhase::Validating: return "validating";
        case VideoTranscodePhase::ReadyToCommit: return "ready_to_commit";
        case VideoTranscodePhase::OutputCommitted: return "output_committed";
        case VideoTranscodePhase::Completed: return "completed";
        case VideoTranscodePhase::Failed: return "failed";
    }
    return "unknown";
}

struct VideoTranscoder::Impl {
    enum class ChildStage { None, ProbeSource, Transcode, Validate };

    mutable std::mutex mutex;
    VideoTranscodeConfig config;
    VideoTranscodeStatus current;
    SourceStamp stamp;
    SourceStamp validated_output_stamp;
    std::filesystem::path collector;
    std::filesystem::path session;
    std::filesystem::path ffmpeg;
    std::filesystem::path source_probe_log;
    std::filesystem::path source_probe_progress;
    std::filesystem::path transcode_log;
    std::filesystem::path transcode_progress;
    std::filesystem::path validation_log;
    std::filesystem::path validation_progress;
    std::filesystem::path checkpoint_temporary;
    std::filesystem::path lock_path;
    HANDLE session_lock = nullptr;
    HANDLE process = nullptr;
    HANDLE job = nullptr;
    ChildStage child_stage = ChildStage::None;
    int loaded_checkpoint_schema_version = kVideoTranscodeCheckpointSchemaVersion;
    bool validated_output_stamp_present = false;
    bool enforce_previous_output_stamp = false;
    std::filesystem::path validation_target;
    bool initialized = false;

    ~Impl() { interrupt_locked(); }

    void close_process_locked() noexcept {
        close_handle(&process);
        close_handle(&job);
        child_stage = ChildStage::None;
        current.process_id = 0;
    }

    void acquire_session_lock_locked() {
        session_lock = CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                   OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (session_lock != INVALID_HANDLE_VALUE) return;
        session_lock = nullptr;
        const DWORD code = GetLastError();
        if (code == ERROR_SHARING_VIOLATION || code == ERROR_LOCK_VIOLATION) {
            throw std::runtime_error("already_processing");
        }
        throw std::runtime_error(windows_error_message("CreateFile(video transcode lock)", code));
    }

    void release_session_lock_locked(bool remove_file) noexcept {
        close_handle(&session_lock);
        if (remove_file && !lock_path.empty()) (void)DeleteFileW(lock_path.c_str());
    }

    void interrupt_locked() noexcept {
        if (process != nullptr && WaitForSingleObject(process, 0) == WAIT_TIMEOUT) {
            if (job != nullptr) TerminateJobObject(job, ERROR_OPERATION_ABORTED);
            else TerminateProcess(process, ERROR_OPERATION_ABORTED);
            (void)WaitForSingleObject(process, 2'000);
        }
        close_process_locked();
        current.running = false;
        release_session_lock_locked(false);
    }

    json checkpoint_json() const {
        return {
            {"schema_version", kVideoTranscodeCheckpointSchemaVersion},
            {"state", video_transcode_phase_name(current.phase)},
            {"source_filename", current.source_path.filename().u8string()},
            {"source_size_bytes", stamp.size_bytes},
            {"source_write_time_ticks", stamp.write_time_ticks},
            {"partial_filename", kVideoTranscodePartialFilename},
            {"output_filename", kVideoTranscodeFinalFilename},
            {"profile", {{"encoder", "libx264"},
                         {"max_width_px", kVideoTranscodeMaxWidthPx},
                         {"frame_rate_hz", kVideoTranscodeFrameRateHz},
                         {"bitrate_kbps", kVideoTranscodeBitrateKbps},
                         {"pixel_format", "yuv420p"}}},
            {"source_duration_us", current.source_duration_us},
            {"output_duration_us", current.output_duration_us},
            {"duration_us", current.duration_us},
            {"validated_output_size_bytes",
             validated_output_stamp_present ? validated_output_stamp.size_bytes : 0},
            {"validated_output_write_time_ticks",
             validated_output_stamp_present ? validated_output_stamp.write_time_ticks : 0},
            {"black_duration_us", current.black_duration_us},
            {"source_deleted", current.source_deleted},
            {"error", current.error},
        };
    }

    void persist_locked(VideoTranscodePhase phase) {
        current.phase = phase;
        atomic_write_text(current.checkpoint_path, checkpoint_temporary,
                          checkpoint_json().dump(2) + "\n");
    }

    void fail_locked(std::string message, bool durable = true) {
        const auto tail_path = current.phase == VideoTranscodePhase::ProbingSource
                                   ? source_probe_log
                               : current.phase == VideoTranscodePhase::Validating
                                   ? validation_log
                                   : transcode_log;
        const auto tail = read_log_tail(tail_path);
        if (!tail.empty()) message += "; ffmpeg log: " + tail;
        current.running = false;
        current.finished = true;
        current.failed = true;
        current.error = std::move(message);
        close_process_locked();
        if (durable) {
            try {
                persist_locked(VideoTranscodePhase::Failed);
            } catch (const std::exception& error) {
                current.error += "; cannot persist failure: " + std::string(error.what());
            }
        }
        release_session_lock_locked(false);
    }

    std::vector<std::wstring> source_probe_arguments() const {
        return {
            L"-hide_banner", L"-loglevel", L"warning", L"-nostdin", L"-nostats", L"-xerror",
            L"-i", current.source_path.native(), L"-map", L"0:v:0", L"-an",
            L"-progress", L"pipe:1", L"-f", L"null", L"NUL",
        };
    }

    std::vector<std::wstring> transcode_arguments() const {
        const auto bitrate = std::to_wstring(kVideoTranscodeBitrateKbps) + L"k";
        const auto buffer = std::to_wstring(kVideoTranscodeBitrateKbps * 2U) + L"k";
        const std::wstring filter =
            L"scale=w='trunc(min(iw," + std::to_wstring(kVideoTranscodeMaxWidthPx) +
            L")/2)*2':h=-2:flags=bicubic,fps=" + std::to_wstring(kVideoTranscodeFrameRateHz);
        return {
            L"-hide_banner", L"-loglevel", L"warning", L"-nostdin", L"-nostats", L"-xerror",
            L"-n", L"-i", current.source_path.native(), L"-map", L"0:v:0", L"-an",
            L"-vf", filter, L"-c:v", L"libx264", L"-preset", L"veryfast",
            L"-pix_fmt", L"yuv420p", L"-b:v", bitrate, L"-maxrate", bitrate,
            L"-bufsize", buffer, L"-fps_mode", L"cfr", L"-g",
            std::to_wstring(kVideoTranscodeFrameRateHz * 2U), L"-movflags", L"+faststart",
            L"-progress", L"pipe:1", L"-f", L"mp4", current.partial_path.native(),
        };
    }

    std::vector<std::wstring> validation_arguments(const std::filesystem::path& target) const {
        return {
            L"-hide_banner", L"-loglevel", L"info", L"-nostdin", L"-nostats", L"-xerror",
            L"-i", target.native(), L"-map", L"0:v:0", L"-an", L"-vf",
            L"blackdetect=d=0:pix_th=0.10:pic_th=0.98", L"-progress", L"pipe:1",
            L"-f", L"null", L"NUL",
        };
    }

    bool launch_child_locked(ChildStage stage, const std::vector<std::wstring>& arguments,
                             const std::filesystem::path& stdout_path,
                             const std::filesystem::path& stderr_path, std::string* error) {
        SECURITY_ATTRIBUTES security{};
        security.nLength = sizeof(security);
        security.bInheritHandle = TRUE;
        HANDLE standard_input = nullptr;
        HANDLE standard_output = nullptr;
        HANDLE standard_error = nullptr;
        HANDLE thread = nullptr;
        LPPROC_THREAD_ATTRIBUTE_LIST attributes = nullptr;
        std::vector<unsigned char> attribute_storage;
        auto cleanup = [&]() noexcept {
            if (attributes != nullptr) {
                DeleteProcThreadAttributeList(attributes);
                attributes = nullptr;
            }
            close_handle(&standard_input);
            close_handle(&standard_output);
            close_handle(&standard_error);
            close_handle(&thread);
        };

        try {
            standard_input = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                         &security, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (standard_input == INVALID_HANDLE_VALUE) {
                standard_input = nullptr;
                throw std::runtime_error(windows_error_message("CreateFile(NUL input)"));
            }
            standard_output = CreateFileW(stdout_path.c_str(), GENERIC_WRITE,
                                          FILE_SHARE_READ | FILE_SHARE_DELETE, &security,
                                          CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (standard_output == INVALID_HANDLE_VALUE) {
                standard_output = nullptr;
                throw std::runtime_error(windows_error_message("CreateFile(progress)"));
            }
            standard_error = CreateFileW(stderr_path.c_str(), GENERIC_WRITE,
                                         FILE_SHARE_READ | FILE_SHARE_DELETE, &security,
                                         CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (standard_error == INVALID_HANDLE_VALUE) {
                standard_error = nullptr;
                throw std::runtime_error(windows_error_message("CreateFile(video log)"));
            }
            job = CreateJobObjectW(nullptr, nullptr);
            if (job == nullptr) throw std::runtime_error(windows_error_message("CreateJobObject"));
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
                throw std::runtime_error(windows_error_message("SetInformationJobObject"));
            }

            SIZE_T attribute_bytes = 0;
            InitializeProcThreadAttributeList(nullptr, 1, 0, &attribute_bytes);
            if (attribute_bytes == 0) {
                throw std::runtime_error(windows_error_message("InitializeProcThreadAttributeList(size)"));
            }
            attribute_storage.resize(attribute_bytes);
            attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attribute_storage.data());
            if (!InitializeProcThreadAttributeList(attributes, 1, 0, &attribute_bytes)) {
                throw std::runtime_error(windows_error_message("InitializeProcThreadAttributeList"));
            }
            std::array<HANDLE, 3> inherited = {standard_input, standard_output, standard_error};
            if (!UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                           inherited.data(), sizeof(inherited), nullptr, nullptr)) {
                throw std::runtime_error(windows_error_message("UpdateProcThreadAttribute"));
            }

            STARTUPINFOEXW startup{};
            startup.StartupInfo.cb = sizeof(startup);
            startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            startup.StartupInfo.hStdInput = standard_input;
            startup.StartupInfo.hStdOutput = standard_output;
            startup.StartupInfo.hStdError = standard_error;
            startup.lpAttributeList = attributes;
            PROCESS_INFORMATION information{};
            auto command_line = make_command_line(ffmpeg, arguments);
            const DWORD flags = CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT;
            const auto working_directory = ffmpeg.parent_path().native();
            if (!CreateProcessW(ffmpeg.c_str(), command_line.data(), nullptr, nullptr, TRUE, flags,
                                nullptr, working_directory.c_str(), &startup.StartupInfo, &information)) {
                throw std::runtime_error(windows_error_message("CreateProcess(ffmpeg)"));
            }
            process = information.hProcess;
            thread = information.hThread;
            current.process_id = information.dwProcessId;
            if (!AssignProcessToJobObject(job, process)) {
                const DWORD code = GetLastError();
                TerminateProcess(process, ERROR_OPERATION_ABORTED);
                throw std::runtime_error(windows_error_message("AssignProcessToJobObject", code));
            }
            if (ResumeThread(thread) == (std::numeric_limits<DWORD>::max)()) {
                const DWORD code = GetLastError();
                TerminateJobObject(job, ERROR_OPERATION_ABORTED);
                throw std::runtime_error(windows_error_message("ResumeThread", code));
            }
            cleanup();
            child_stage = stage;
            current.running = true;
            current.finished = false;
            current.failed = false;
            current.exit_code.reset();
            current.error.clear();
            if (error != nullptr) error->clear();
            return true;
        } catch (const std::exception& caught) {
            cleanup();
            if (process != nullptr && WaitForSingleObject(process, 0) == WAIT_TIMEOUT) {
                if (job != nullptr) TerminateJobObject(job, ERROR_OPERATION_ABORTED);
                else TerminateProcess(process, ERROR_OPERATION_ABORTED);
            }
            close_process_locked();
            if (error != nullptr) *error = caught.what();
            return false;
        }
    }

    bool launch_source_probe_locked(std::string* error) {
        std::error_code filesystem_error;
        std::filesystem::remove(source_probe_progress, filesystem_error);
        return launch_child_locked(ChildStage::ProbeSource, source_probe_arguments(),
                                   source_probe_progress, source_probe_log, error);
    }

    bool launch_transcode_locked(std::string* error) {
        std::error_code filesystem_error;
        std::filesystem::remove(current.partial_path, filesystem_error);
        filesystem_error.clear();
        std::filesystem::remove(transcode_progress, filesystem_error);
        return launch_child_locked(ChildStage::Transcode, transcode_arguments(),
                                   transcode_progress, transcode_log, error);
    }

    bool launch_validation_locked(const std::filesystem::path& target,
                                  std::string* error,
                                  bool compare_previous_stamp = false) {
        std::error_code filesystem_error;
        std::filesystem::remove(validation_progress, filesystem_error);
        const bool launched = launch_child_locked(
            ChildStage::Validate, validation_arguments(target), validation_progress,
            validation_log, error);
        if (launched) {
            validation_target = target;
            enforce_previous_output_stamp =
                compare_previous_stamp && validated_output_stamp_present;
        }
        return launched;
    }

    bool restart_validation_locked(const std::filesystem::path& target,
                                   std::string* error) {
        current.output_duration_us = 0;
        current.duration_us = 0;
        current.black_duration_us = 0;
        persist_locked(VideoTranscodePhase::Validating);
        return launch_validation_locked(target, error, true);
    }

    bool enforce_duration_contract_locked() {
        if (video_durations_match(current.source_duration_us,
                                  current.output_duration_us)) {
            return true;
        }
        const auto difference = current.source_duration_us >= current.output_duration_us
                                    ? current.source_duration_us - current.output_duration_us
                                    : current.output_duration_us - current.source_duration_us;
        fail_locked("transcoded MP4 duration mismatch: source_duration_us=" +
                    std::to_string(current.source_duration_us) +
                    ", output_duration_us=" + std::to_string(current.output_duration_us) +
                    ", difference_us=" + std::to_string(difference) +
                    ", tolerance_us=" +
                    std::to_string(duration_tolerance_us(current.source_duration_us)) +
                    "; source was preserved");
        return false;
    }

    bool enforce_validated_output_stamp_locked(
        const std::filesystem::path& target) {
        if (validated_output_stamp_present &&
            source_matches_stamp(target, validated_output_stamp)) {
            return true;
        }
        fail_locked("validated MP4 changed or disappeared after validation; source was preserved");
        return false;
    }

    bool delete_verified_source_locked() {
        if (!enforce_duration_contract_locked()) return false;
        if (!enforce_validated_output_stamp_locked(current.output_path)) return false;
        if (std::filesystem::exists(current.source_path)) {
            if (!source_matches_stamp(current.source_path, stamp)) {
                fail_locked("source video changed after transcoding; source was preserved");
                return false;
            }
            std::error_code error;
            if (!std::filesystem::remove(current.source_path, error) || error) {
                fail_locked("validated output was committed but source could not be deleted: " +
                            error.message());
                return false;
            }
        }
        current.source_deleted = true;
        current.error.clear();
        current.failed = false;
        current.finished = true;
        persist_locked(VideoTranscodePhase::Completed);
        release_session_lock_locked(true);
        return true;
    }

    bool commit_and_cleanup_locked() {
        if (!enforce_duration_contract_locked()) return false;
        const bool partial_exists = std::filesystem::is_regular_file(current.partial_path);
        const bool final_exists = std::filesystem::is_regular_file(current.output_path);
        if (partial_exists && final_exists) {
            fail_locked("both partial and final transcoded videos exist; source was preserved");
            return false;
        }
        if (!partial_exists && !final_exists) {
            fail_locked("validated transcoded video disappeared before commit; source was preserved");
            return false;
        }
        if (!enforce_validated_output_stamp_locked(
                partial_exists ? current.partial_path : current.output_path)) {
            return false;
        }
        if (partial_exists) {
            if (!MoveFileExW(current.partial_path.c_str(), current.output_path.c_str(),
                             MOVEFILE_WRITE_THROUGH)) {
                fail_locked(windows_error_message("MoveFileEx(video commit)") +
                            "; source was preserved");
                return false;
            }
        }
        current.error.clear();
        current.failed = false;
        current.finished = false;
        persist_locked(VideoTranscodePhase::OutputCommitted);
        return delete_verified_source_locked();
    }

    void process_child_exit_locked() {
        DWORD code = (std::numeric_limits<DWORD>::max)();
        if (!GetExitCodeProcess(process, &code) || code == STILL_ACTIVE) {
            fail_locked(windows_error_message("GetExitCodeProcess"));
            return;
        }
        current.exit_code = code;
        current.running = false;
        const auto completed_stage = child_stage;
        close_process_locked();
        if (code != 0) {
            fail_locked("ffmpeg exited with code " + std::to_string(code));
            return;
        }

        if (completed_stage == ChildStage::ProbeSource) {
            const auto progress = parse_progress(source_probe_progress);
            if (!progress.complete || progress.frames <= 0 || progress.duration_us <= 0) {
                fail_locked("source video could not be completely decoded or has no duration");
                return;
            }
            if (!source_matches_stamp(current.source_path, stamp)) {
                fail_locked("source video changed while its duration was being measured; source was preserved");
                return;
            }
            current.source_duration_us = progress.duration_us;
            current.output_duration_us = 0;
            current.duration_us = 0;
            current.black_duration_us = 0;
            validated_output_stamp = {};
            validated_output_stamp_present = false;
            enforce_previous_output_stamp = false;
            try {
                persist_locked(VideoTranscodePhase::Transcoding);
            } catch (const std::exception& caught) {
                fail_locked(caught.what(), false);
                return;
            }
            std::string launch_error;
            if (!launch_transcode_locked(&launch_error)) fail_locked(launch_error);
            return;
        }

        if (completed_stage == ChildStage::Transcode) {
            const auto progress = parse_progress(transcode_progress);
            std::error_code error;
            const auto size = std::filesystem::file_size(current.partial_path, error);
            if (!progress.complete || progress.frames <= 0 || progress.duration_us <= 0 ||
                error || size == 0) {
                fail_locked("ffmpeg transcode completed without a non-empty, timed video");
                return;
            }
            try {
                persist_locked(VideoTranscodePhase::Validating);
            } catch (const std::exception& caught) {
                fail_locked(caught.what(), false);
                return;
            }
            std::string launch_error;
            if (!launch_validation_locked(current.partial_path, &launch_error)) {
                fail_locked(launch_error);
            }
            return;
        }

        if (completed_stage == ChildStage::Validate) {
            const auto progress = parse_progress(validation_progress);
            if (!progress.complete || progress.frames <= 0 || progress.duration_us <= 0) {
                fail_locked("transcoded MP4 could not be completely decoded or has no duration");
                return;
            }
            current.output_duration_us = progress.duration_us;
            current.duration_us = current.output_duration_us;
            SourceStamp observed_output_stamp;
            try {
                observed_output_stamp = source_stamp(validation_target);
            } catch (const std::exception& caught) {
                fail_locked(std::string("cannot stamp validated MP4: ") + caught.what());
                return;
            }
            if (enforce_previous_output_stamp &&
                (observed_output_stamp.size_bytes != validated_output_stamp.size_bytes ||
                 observed_output_stamp.write_time_ticks !=
                     validated_output_stamp.write_time_ticks)) {
                fail_locked(
                    "MP4 changed after its previous validation; source was preserved");
                return;
            }
            validated_output_stamp = observed_output_stamp;
            validated_output_stamp_present = true;
            enforce_previous_output_stamp = false;
            try {
                current.black_duration_us = parse_black_duration_us(validation_log);
            } catch (const std::exception& caught) {
                fail_locked(std::string("cannot inspect black-frame validation: ") + caught.what());
                return;
            }
            if (!enforce_duration_contract_locked()) return;
            if (current.black_duration_us + kBlackDurationToleranceUs >=
                current.output_duration_us) {
                fail_locked("transcoded MP4 is entirely black; source was preserved");
                return;
            }
            try {
                persist_locked(VideoTranscodePhase::ReadyToCommit);
                (void)commit_and_cleanup_locked();
            } catch (const std::exception& caught) {
                fail_locked(std::string("cannot commit validated MP4: ") + caught.what(), false);
            }
            return;
        }

        fail_locked("video transcoder reached an invalid child-process state");
    }

    void poll_locked() {
        if (!current.running || process == nullptr) return;
        const DWORD wait = WaitForSingleObject(process, 0);
        if (wait == WAIT_TIMEOUT) return;
        if (wait == WAIT_FAILED) {
            fail_locked(windows_error_message("WaitForSingleObject"));
            return;
        }
        process_child_exit_locked();
    }

    void load_checkpoint_locked() {
        const auto checkpoint = json::parse(read_text(current.checkpoint_path));
        if (!checkpoint.is_object()) {
            throw std::runtime_error("unsupported video transcode checkpoint schema");
        }
        loaded_checkpoint_schema_version = checkpoint.at("schema_version").get<int>();
        if (loaded_checkpoint_schema_version != 1 &&
            loaded_checkpoint_schema_version != kVideoTranscodeCheckpointSchemaVersion) {
            throw std::runtime_error("unsupported video transcode checkpoint schema");
        }
        const auto profile = checkpoint.at("profile");
        if (profile.at("encoder").get<std::string>() != "libx264" ||
            profile.at("max_width_px").get<std::uint32_t>() != kVideoTranscodeMaxWidthPx ||
            profile.at("frame_rate_hz").get<std::uint32_t>() != kVideoTranscodeFrameRateHz ||
            profile.at("bitrate_kbps").get<std::uint32_t>() != kVideoTranscodeBitrateKbps ||
            profile.at("pixel_format").get<std::string>() != "yuv420p") {
            throw std::runtime_error("checkpoint transcode profile does not match this build");
        }
        const auto source_filename = std::filesystem::u8path(
            checkpoint.at("source_filename").get<std::string>());
        if (!plain_filename(source_filename)) throw std::runtime_error("checkpoint source filename is unsafe");
        if (checkpoint.at("partial_filename").get<std::string>() != kVideoTranscodePartialFilename ||
            checkpoint.at("output_filename").get<std::string>() != kVideoTranscodeFinalFilename) {
            throw std::runtime_error("checkpoint output filenames do not match this build");
        }
        current.source_path = session / source_filename;
        stamp.size_bytes = checkpoint.at("source_size_bytes").get<std::uintmax_t>();
        stamp.write_time_ticks = checkpoint.at("source_write_time_ticks").get<std::int64_t>();
        current.phase = phase_from_name(checkpoint.at("state").get<std::string>());
        if (loaded_checkpoint_schema_version >= 2) {
            current.source_duration_us = checkpoint.at("source_duration_us").get<std::int64_t>();
            current.output_duration_us = checkpoint.at("output_duration_us").get<std::int64_t>();
            if (current.source_duration_us < 0 || current.output_duration_us < 0) {
                throw std::runtime_error("checkpoint contains a negative video duration");
            }
            validated_output_stamp.size_bytes = checkpoint.value(
                "validated_output_size_bytes", std::uintmax_t{0});
            validated_output_stamp.write_time_ticks = checkpoint.value(
                "validated_output_write_time_ticks", std::int64_t{0});
            validated_output_stamp_present = validated_output_stamp.size_bytes > 0;
            if (!validated_output_stamp_present &&
                validated_output_stamp.write_time_ticks != 0) {
                throw std::runtime_error("checkpoint contains an invalid output stamp");
            }
        } else {
            current.source_duration_us = 0;
            current.output_duration_us = checkpoint.value("duration_us", std::int64_t{0});
            validated_output_stamp = {};
            validated_output_stamp_present = false;
        }
        current.duration_us = current.output_duration_us;
        current.black_duration_us = checkpoint.value("black_duration_us", std::int64_t{0});
        current.source_deleted = checkpoint.value("source_deleted", false);
        current.error = checkpoint.value("error", std::string{});
    }

    bool initialize_locked(const VideoTranscodeConfig& requested_config,
                           const std::filesystem::path& collector_directory,
                           const std::filesystem::path& session_directory,
                           const std::optional<std::filesystem::path>& requested_source,
                           std::string* error) {
        if (initialized || current.running) {
            if (error != nullptr) *error = "video transcoder is already initialized";
            return false;
        }
        try {
            config = requested_config;
            collector = std::filesystem::weakly_canonical(collector_directory);
            session = std::filesystem::weakly_canonical(session_directory);
            if (!std::filesystem::is_directory(session) ||
                !path_is_within(collector / "sessions", session)) {
                throw std::runtime_error("session directory is unavailable or outside collector sessions");
            }
            current = {};
            current.attempted = true;
            current.partial_path = session / kVideoTranscodePartialFilename;
            current.output_path = session / kVideoTranscodeFinalFilename;
            current.checkpoint_path = session / kVideoTranscodeCheckpointFilename;
            source_probe_log = session / kSourceProbeLogFilename;
            source_probe_progress = session / kSourceProbeProgressFilename;
            transcode_log = session / kVideoTranscodeLogFilename;
            transcode_progress = session / kTranscodeProgressFilename;
            validation_log = session / kVideoValidationLogFilename;
            validation_progress = session / kValidationProgressFilename;
            checkpoint_temporary = session / kCheckpointTemporaryFilename;
            lock_path = session / kVideoTranscodeLockFilename;
            acquire_session_lock_locked();
            ffmpeg = resolve_ffmpeg_executable(config, collector);
            initialized = true;

            if (std::filesystem::is_regular_file(current.checkpoint_path)) {
                current.resumed = true;
                load_checkpoint_locked();
                if (requested_source.has_value()) {
                    const auto requested = std::filesystem::weakly_canonical(
                        requested_source->is_absolute() ? *requested_source : session / *requested_source);
                    if (requested != std::filesystem::weakly_canonical(current.source_path)) {
                        throw std::runtime_error("requested source does not match durable checkpoint");
                    }
                }
                if (current.phase != VideoTranscodePhase::Completed &&
                    current.phase != VideoTranscodePhase::OutputCommitted &&
                    !std::filesystem::is_regular_file(current.source_path)) {
                    throw std::runtime_error("checkpoint source video is missing");
                }
                if (std::filesystem::is_regular_file(current.source_path) &&
                    (!source_container_matches(current.source_path) ||
                     !source_matches_stamp(current.source_path, stamp))) {
                    throw std::runtime_error("checkpoint source video changed or has an invalid container");
                }

                const bool terminal_checkpoint =
                    current.phase == VideoTranscodePhase::Completed ||
                    current.phase == VideoTranscodePhase::Failed;
                if (loaded_checkpoint_schema_version == 1 && !terminal_checkpoint) {
                    if (!std::filesystem::is_regular_file(current.source_path)) {
                        throw std::runtime_error(
                            "incomplete schema-1 checkpoint cannot be upgraded because its source is missing");
                    }
                    std::error_code remove_error;
                    std::filesystem::remove(current.partial_path, remove_error);
                    if (remove_error) {
                        throw std::runtime_error("cannot remove legacy partial MP4: " +
                                                 remove_error.message());
                    }
                    remove_error.clear();
                    std::filesystem::remove(current.output_path, remove_error);
                    if (remove_error) {
                        throw std::runtime_error("cannot remove legacy final MP4: " +
                                                 remove_error.message());
                    }
                    current.source_duration_us = 0;
                    current.output_duration_us = 0;
                    current.duration_us = 0;
                    current.black_duration_us = 0;
                    validated_output_stamp = {};
                    validated_output_stamp_present = false;
                    enforce_previous_output_stamp = false;
                    current.source_deleted = false;
                    current.finished = false;
                    current.failed = false;
                    current.error.clear();
                    loaded_checkpoint_schema_version = kVideoTranscodeCheckpointSchemaVersion;
                    persist_locked(VideoTranscodePhase::ProbingSource);
                    std::string launch_error;
                    if (!launch_source_probe_locked(&launch_error)) {
                        throw std::runtime_error(launch_error);
                    }
                    if (error != nullptr) error->clear();
                    return true;
                }

                if (loaded_checkpoint_schema_version >= 2 &&
                    current.phase != VideoTranscodePhase::ProbingSource &&
                    current.phase != VideoTranscodePhase::Failed &&
                    current.source_duration_us <= 0) {
                    throw std::runtime_error("checkpoint is missing the measured source duration");
                }
                if (loaded_checkpoint_schema_version >= 2 &&
                    (current.phase == VideoTranscodePhase::ReadyToCommit ||
                     current.phase == VideoTranscodePhase::OutputCommitted ||
                     current.phase == VideoTranscodePhase::Completed) &&
                    !video_durations_match(current.source_duration_us,
                                           current.output_duration_us)) {
                    throw std::runtime_error("checkpoint video durations violate the acceptance tolerance");
                }

                if (current.phase == VideoTranscodePhase::Completed) {
                    if (!std::filesystem::is_regular_file(current.output_path) ||
                        std::filesystem::exists(current.source_path)) {
                        throw std::runtime_error("completed checkpoint does not match session files");
                    }
                    current.finished = true;
                    current.source_deleted = true;
                    release_session_lock_locked(true);
                } else if (current.phase == VideoTranscodePhase::Failed) {
                    current.finished = true;
                    current.failed = true;
                    release_session_lock_locked(false);
                } else if (current.phase == VideoTranscodePhase::OutputCommitted) {
                    if (!std::filesystem::is_regular_file(current.output_path) ||
                        std::filesystem::exists(current.partial_path)) {
                        throw std::runtime_error(
                            "committed checkpoint does not have exactly one final MP4");
                    }
                    std::string launch_error;
                    if (!restart_validation_locked(current.output_path, &launch_error)) {
                        throw std::runtime_error(launch_error);
                    }
                } else if (current.phase == VideoTranscodePhase::ReadyToCommit) {
                    const bool partial_exists =
                        std::filesystem::is_regular_file(current.partial_path);
                    const bool final_exists =
                        std::filesystem::is_regular_file(current.output_path);
                    if (partial_exists == final_exists) {
                        throw std::runtime_error(
                            "ready checkpoint does not have exactly one MP4 to revalidate");
                    }
                    std::string launch_error;
                    if (!restart_validation_locked(
                            partial_exists ? current.partial_path : current.output_path,
                            &launch_error)) {
                        throw std::runtime_error(launch_error);
                    }
                } else if (current.phase == VideoTranscodePhase::Validating) {
                    std::filesystem::path target;
                    if (std::filesystem::is_regular_file(current.partial_path)) target = current.partial_path;
                    else if (std::filesystem::is_regular_file(current.output_path)) target = current.output_path;
                    else throw std::runtime_error("checkpoint has no transcoded video to validate");
                    std::string launch_error;
                    if (!launch_validation_locked(target, &launch_error,
                                                  validated_output_stamp_present)) {
                        throw std::runtime_error(launch_error);
                    }
                } else if (current.phase == VideoTranscodePhase::Transcoding) {
                    if (std::filesystem::is_regular_file(current.output_path)) {
                        throw std::runtime_error("unexpected final MP4 exists during transcode resume");
                    }
                    std::string launch_error;
                    if (!launch_transcode_locked(&launch_error)) throw std::runtime_error(launch_error);
                } else if (current.phase == VideoTranscodePhase::ProbingSource) {
                    std::string launch_error;
                    if (!launch_source_probe_locked(&launch_error)) {
                        throw std::runtime_error(launch_error);
                    }
                } else {
                    throw std::runtime_error("checkpoint is not resumable");
                }
                if (error != nullptr) error->clear();
                return true;
            }

            if (std::filesystem::exists(current.partial_path) ||
                std::filesystem::exists(current.output_path) ||
                std::filesystem::exists(checkpoint_temporary)) {
                throw std::runtime_error("transcode output exists without an authoritative checkpoint");
            }
            std::filesystem::path source;
            if (requested_source.has_value()) {
                source = std::filesystem::weakly_canonical(
                    requested_source->is_absolute() ? *requested_source : session / *requested_source);
                if (!path_is_within(session, source)) {
                    throw std::runtime_error("source video is outside the session directory");
                }
            } else {
                const auto candidates = source_candidates(session);
                if (candidates.size() != 1) {
                    throw std::runtime_error("session must contain exactly one AVI or MOV source video");
                }
                source = std::filesystem::weakly_canonical(candidates.front());
            }
            if (!std::filesystem::is_regular_file(source) || !source_container_matches(source)) {
                throw std::runtime_error("source video is not a valid AVI or MOV container");
            }
            current.source_path = source;
            stamp = source_stamp(source);
            persist_locked(VideoTranscodePhase::ProbingSource);
            std::string launch_error;
            if (!launch_source_probe_locked(&launch_error)) {
                fail_locked(launch_error);
                if (error != nullptr) *error = current.error;
                return false;
            }
            if (error != nullptr) error->clear();
            return true;
        } catch (const std::exception& caught) {
            release_session_lock_locked(false);
            initialized = false;
            current.running = false;
            current.finished = true;
            current.failed = true;
            current.error = caught.what();
            if (error != nullptr) *error = current.error;
            return false;
        }
    }
};

VideoTranscoder::VideoTranscoder() : impl_(std::make_unique<Impl>()) {}

VideoTranscoder::~VideoTranscoder() = default;

bool VideoTranscoder::start_or_resume(const VideoTranscodeConfig& config,
                                      const std::filesystem::path& collector_directory,
                                      const std::filesystem::path& session_directory,
                                      std::string* error) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->initialize_locked(config, collector_directory, session_directory, std::nullopt, error);
}

bool VideoTranscoder::start_or_resume(const VideoTranscodeConfig& config,
                                      const std::filesystem::path& collector_directory,
                                      const std::filesystem::path& session_directory,
                                      const std::filesystem::path& source_path,
                                      std::string* error) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->initialize_locked(config, collector_directory, session_directory, source_path, error);
}

VideoTranscodeStatus VideoTranscoder::poll() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->poll_locked();
    return impl_->current;
}

VideoTranscodeStatus VideoTranscoder::status() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->current;
}

void VideoTranscoder::interrupt() noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->interrupt_locked();
}

}  // namespace adaptive
