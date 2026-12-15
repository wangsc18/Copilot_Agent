#include "FfmpegRecorder.h"

#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cwctype>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace adaptive {
namespace {

constexpr auto kForcedTerminationObservation = std::chrono::seconds(1);
constexpr std::size_t kMaximumLogTailBytes = 4'096;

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
        while (!wide.empty() && (wide.back() == L'\r' || wide.back() == L'\n' || wide.back() == L' ')) {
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

std::filesystem::path resolve_ffmpeg_executable(const VideoConfig& config,
                                                const std::filesystem::path& collector_directory) {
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
            continue;
        }
        if (character == L'"') {
            quoted.append(backslashes * 2 + 1, L'\\');
            quoted.push_back(L'"');
        } else {
            quoted.append(backslashes, L'\\');
            quoted.push_back(character);
        }
        backslashes = 0;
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

std::wstring ascii_to_wide(const std::string& value) {
    return std::wstring(value.begin(), value.end());
}

std::vector<std::wstring> ffmpeg_arguments(const VideoConfig& config,
                                           const std::filesystem::path& output,
                                           std::uintptr_t target_window) {
    std::vector<std::wstring> arguments = {
        L"-hide_banner", L"-loglevel", L"warning", L"-nostats", L"-n",
        L"-f", L"gdigrab", L"-draw_mouse", config.draw_mouse ? L"1" : L"0",
        L"-framerate", std::to_wstring(config.frame_rate_hz), L"-i",
    };
    if (config.capture_target == VideoCaptureTarget::XPlaneWindow) {
        std::wostringstream input;
        input << L"hwnd=0x" << std::hex << target_window;
        arguments.push_back(input.str());
    } else {
        arguments.push_back(L"desktop");
    }
    arguments.insert(arguments.end(), {L"-an", L"-vf"});
    arguments.push_back(L"scale=w='trunc(min(iw," + std::to_wstring(config.max_width_px) +
                        L")/2)*2':h=-2:flags=bicubic");
    arguments.insert(arguments.end(), {L"-c:v", ascii_to_wide(video_encoder_name(config.encoder))});
    if (config.encoder == VideoEncoder::Libx264) {
        arguments.insert(arguments.end(), {L"-preset", L"veryfast", L"-pix_fmt", L"yuv420p"});
    } else {
        arguments.insert(arguments.end(), {L"-rate_control", L"cbr", L"-scenario", L"archive",
                                           L"-pix_fmt", L"nv12"});
    }
    const auto bitrate = std::to_wstring(config.bitrate_kbps) + L"k";
    const auto buffer = std::to_wstring(static_cast<std::uint64_t>(config.bitrate_kbps) * 2ULL) + L"k";
    arguments.insert(arguments.end(), {L"-b:v", bitrate, L"-maxrate", bitrate, L"-bufsize", buffer,
                                       L"-fps_mode", L"cfr", L"-g",
                                       std::to_wstring(config.frame_rate_hz * 2U),
                                       L"-movflags", L"+frag_keyframe+empty_moov+default_base_moof",
                                       L"-f", L"mp4", output.native()});
    return arguments;
}

std::string read_log_tail(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return {};
    input.seekg(0, std::ios::end);
    const auto length = static_cast<std::streamoff>(input.tellg());
    if (length <= 0) return {};
    const auto count = static_cast<std::streamoff>(std::min<std::uint64_t>(
        static_cast<std::uint64_t>(length), static_cast<std::uint64_t>(kMaximumLogTailBytes)));
    input.seekg(-count, std::ios::end);
    std::string text(static_cast<std::size_t>(count), '\0');
    input.read(text.data(), count);
    while (!text.empty() && (text.back() == '\r' || text.back() == '\n')) text.pop_back();
    return text;
}

std::string with_log_tail(std::string error, const std::filesystem::path& log_path) {
    const auto tail = read_log_tail(log_path);
    if (!tail.empty()) error += "; ffmpeg log: " + tail;
    return error;
}

}  // namespace

struct FfmpegRecorder::Impl {
    mutable std::mutex mutex;
    VideoConfig config;
    FfmpegRecorderStatus current;
    FfmpegRecorderResult result;
    bool has_result = false;
    bool exited_before_stop = false;
    bool process_was_running_at_stop = false;
    bool stop_signal_sent = false;
    bool forced_termination = false;
    HANDLE process = nullptr;
    HANDLE stdin_write = nullptr;
    HANDLE job = nullptr;
    std::filesystem::path final_path;
    std::filesystem::path log_path;
    std::chrono::steady_clock::time_point started_at{};
    std::chrono::steady_clock::time_point stop_requested_at{};
    std::chrono::steady_clock::time_point force_requested_at{};

    ~Impl() {
        if (process != nullptr && WaitForSingleObject(process, 0) == WAIT_TIMEOUT) {
            if (job != nullptr) TerminateJobObject(job, ERROR_OPERATION_ABORTED);
            else TerminateProcess(process, ERROR_OPERATION_ABORTED);
        }
        close_handle(&stdin_write);
        close_handle(&process);
        close_handle(&job);
    }

    void refresh_status_locked() {
        if (process == nullptr || has_result) return;
        const DWORD wait = WaitForSingleObject(process, 0);
        if (wait == WAIT_TIMEOUT) {
            current.running = true;
            if (!current.stop_requested && !current.startup_confirmed &&
                std::chrono::steady_clock::now() - started_at >=
                    std::chrono::milliseconds(config.startup_probe_ms)) {
                current.starting = false;
                current.startup_confirmed = true;
            }
            return;
        }
        current.running = false;
        current.starting = false;
        DWORD code = std::numeric_limits<DWORD>::max();
        if (wait == WAIT_OBJECT_0 && GetExitCodeProcess(process, &code)) current.exit_code = code;
        if (!current.stop_requested) {
            exited_before_stop = true;
            current.failed = true;
            current.error = with_log_tail(
                wait == WAIT_OBJECT_0
                    ? (current.startup_confirmed ? "ffmpeg exited before video stop was requested"
                                                 : "ffmpeg exited during startup")
                    : windows_error_message("WaitForSingleObject"),
                log_path);
        } else if (wait == WAIT_FAILED) {
            current.failed = true;
            current.error = windows_error_message("WaitForSingleObject");
        }
    }

    FfmpegRecorderResult finalize_locked() {
        if (has_result) return result;
        static_cast<FfmpegRecorderStatus&>(result) = current;
        result.stop_signal_sent = stop_signal_sent;
        result.forced_termination = forced_termination;
        result.nominal_bytes_per_hour = estimated_video_bytes(config, 3'600);
        result.running = false;
        result.starting = false;
        result.finished = true;

        if (process != nullptr && !result.exit_code.has_value()) {
            DWORD code = std::numeric_limits<DWORD>::max();
            if (GetExitCodeProcess(process, &code) && code != STILL_ACTIVE) result.exit_code = code;
        }
        close_handle(&stdin_write);
        close_handle(&process);
        close_handle(&job);

        std::error_code filesystem_error;
        if (std::filesystem::is_regular_file(result.partial_path, filesystem_error)) {
            result.file_size_bytes = std::filesystem::file_size(result.partial_path, filesystem_error);
        }
        const bool exited_successfully = result.exit_code.has_value() && *result.exit_code == 0;
        result.graceful_stop = process_was_running_at_stop && !exited_before_stop &&
                               !forced_termination && exited_successfully;
        if (result.graceful_stop && !filesystem_error && result.file_size_bytes > 0) {
            std::filesystem::rename(result.partial_path, final_path, filesystem_error);
            if (!filesystem_error) {
                result.valid = true;
                result.output_path = final_path;
                result.failed = false;
                result.error.clear();
            }
        }

        if (!result.valid) {
            result.failed = true;
            if (result.error.empty()) {
                if (exited_before_stop) result.error = "ffmpeg exited before video stop was requested";
                else if (forced_termination) result.error = "ffmpeg did not stop within the configured timeout";
                else if (!result.exit_code.has_value()) result.error = "ffmpeg exit code is unavailable";
                else if (*result.exit_code != 0) {
                    result.error = "ffmpeg exited with code " + std::to_string(*result.exit_code);
                } else if (filesystem_error) {
                    result.error = "cannot finalize video file: " + filesystem_error.message();
                } else {
                    result.error = "ffmpeg produced an empty video file";
                }
            }
            result.error = with_log_tail(result.error, log_path);
        }
        current = static_cast<const FfmpegRecorderStatus&>(result);
        has_result = true;
        return result;
    }
};

FfmpegRecorder::FfmpegRecorder() : impl_(std::make_unique<Impl>()) {}

FfmpegRecorder::~FfmpegRecorder() {
    if (!impl_) return;
    try {
        if (status().running) (void)terminate_now("video recorder destroyed while active");
    } catch (...) {
    }
}

bool FfmpegRecorder::start(const VideoConfig& config,
                           const std::filesystem::path& collector_directory,
                           const std::filesystem::path& session_directory,
                           std::uintptr_t target_window,
                           std::string* error) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto fail = [&](std::string message) {
        impl_->current.running = false;
        impl_->current.failed = true;
        impl_->current.error = std::move(message);
        if (error != nullptr) *error = impl_->current.error;
        return false;
    };

    if (impl_->process != nullptr || impl_->current.running) return fail("video recorder is already active");
    impl_->config = config;
    impl_->current = {};
    impl_->result = {};
    impl_->has_result = false;
    impl_->exited_before_stop = false;
    impl_->process_was_running_at_stop = false;
    impl_->stop_signal_sent = false;
    impl_->forced_termination = false;
    impl_->current.attempted = true;
    if (!config.enabled) return fail("video capture is disabled by video.json");
    if (config.backend != VideoBackend::Ffmpeg) {
        return fail("FfmpegRecorder requires the ffmpeg video backend");
    }
    try {
        validate_video_config(config);
    } catch (const std::exception& caught) {
        return fail(caught.what());
    }
    if (config.capture_target == VideoCaptureTarget::XPlaneWindow) {
        if (target_window == 0 || !IsWindow(reinterpret_cast<HWND>(target_window))) {
            return fail("video capture target is not a valid window");
        }
    }

    HANDLE stdin_read = nullptr;
    HANDLE log = nullptr;
    HANDLE thread = nullptr;
    LPPROC_THREAD_ATTRIBUTE_LIST attributes = nullptr;
    std::vector<unsigned char> attribute_storage;
    auto cleanup_locals = [&]() {
        if (attributes != nullptr) {
            DeleteProcThreadAttributeList(attributes);
            attributes = nullptr;
        }
        close_handle(&stdin_read);
        close_handle(&log);
        close_handle(&thread);
    };

    try {
        const auto executable = resolve_ffmpeg_executable(config, collector_directory);
        std::error_code filesystem_error;
        const auto session = std::filesystem::weakly_canonical(session_directory, filesystem_error);
        if (filesystem_error || !std::filesystem::is_directory(session)) {
            throw std::runtime_error("session partial directory is unavailable");
        }
        const auto sessions_root = std::filesystem::weakly_canonical(
            std::filesystem::weakly_canonical(collector_directory) / "sessions", filesystem_error);
        if (filesystem_error || !path_is_within(sessions_root, session)) {
            throw std::runtime_error("session partial directory is outside the collector sessions directory");
        }
        impl_->current.partial_path = session / kVideoPartialFilename;
        impl_->final_path = session / kVideoFilename;
        impl_->log_path = session / kVideoEncoderLogFilename;
        if (std::filesystem::exists(impl_->current.partial_path) || std::filesystem::exists(impl_->final_path) ||
            std::filesystem::exists(impl_->log_path)) {
            throw std::runtime_error("video output or encoder log already exists in the session directory");
        }
        const auto free_space = std::filesystem::space(session, filesystem_error);
        const auto required = static_cast<std::uint64_t>(config.minimum_free_space_mb) * 1'024ULL * 1'024ULL;
        if (filesystem_error || free_space.available < required) {
            throw std::runtime_error("insufficient free space for video capture");
        }

        SECURITY_ATTRIBUTES security{};
        security.nLength = sizeof(security);
        security.bInheritHandle = TRUE;
        if (!CreatePipe(&stdin_read, &impl_->stdin_write, &security, 0)) {
            throw std::runtime_error(windows_error_message("CreatePipe"));
        }
        if (!SetHandleInformation(impl_->stdin_write, HANDLE_FLAG_INHERIT, 0)) {
            throw std::runtime_error(windows_error_message("SetHandleInformation"));
        }
        log = CreateFileW(impl_->log_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_DELETE,
                          &security, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (log == INVALID_HANDLE_VALUE) {
            log = nullptr;
            throw std::runtime_error(windows_error_message("CreateFile(video_encoder.log)"));
        }

        impl_->job = CreateJobObjectW(nullptr, nullptr);
        if (impl_->job == nullptr) throw std::runtime_error(windows_error_message("CreateJobObject"));
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION job_limits{};
        job_limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(impl_->job, JobObjectExtendedLimitInformation,
                                     &job_limits, sizeof(job_limits))) {
            throw std::runtime_error(windows_error_message("SetInformationJobObject"));
        }

        SIZE_T attribute_bytes = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &attribute_bytes);
        if (attribute_bytes == 0) throw std::runtime_error(windows_error_message("InitializeProcThreadAttributeList"));
        attribute_storage.resize(attribute_bytes);
        attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attribute_storage.data());
        if (!InitializeProcThreadAttributeList(attributes, 1, 0, &attribute_bytes)) {
            throw std::runtime_error(windows_error_message("InitializeProcThreadAttributeList"));
        }
        std::array<HANDLE, 2> inherited_handles = {stdin_read, log};
        if (!UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                       inherited_handles.data(),
                                       sizeof(inherited_handles), nullptr, nullptr)) {
            throw std::runtime_error(windows_error_message("UpdateProcThreadAttribute"));
        }

        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = stdin_read;
        startup.StartupInfo.hStdOutput = log;
        startup.StartupInfo.hStdError = log;
        startup.lpAttributeList = attributes;
        PROCESS_INFORMATION process_info{};
        auto command_line = make_command_line(
            executable, ffmpeg_arguments(config, impl_->current.partial_path, target_window));
        const DWORD flags = CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT;
        const auto working_directory = executable.parent_path().native();
        if (!CreateProcessW(executable.c_str(), command_line.data(), nullptr, nullptr, TRUE, flags,
                            nullptr, working_directory.c_str(), &startup.StartupInfo, &process_info)) {
            throw std::runtime_error(windows_error_message("CreateProcess(ffmpeg)"));
        }
        impl_->process = process_info.hProcess;
        thread = process_info.hThread;
        impl_->current.process_id = process_info.dwProcessId;
        if (!AssignProcessToJobObject(impl_->job, impl_->process)) {
            const DWORD assignment_error = GetLastError();
            TerminateProcess(impl_->process, ERROR_OPERATION_ABORTED);
            throw std::runtime_error(windows_error_message("AssignProcessToJobObject", assignment_error));
        }
        if (ResumeThread(thread) == std::numeric_limits<DWORD>::max()) {
            const DWORD resume_error = GetLastError();
            TerminateJobObject(impl_->job, ERROR_OPERATION_ABORTED);
            throw std::runtime_error(windows_error_message("ResumeThread", resume_error));
        }
        cleanup_locals();
        impl_->started_at = std::chrono::steady_clock::now();
        impl_->current.starting = config.startup_probe_ms > 0;
        impl_->current.startup_confirmed = config.startup_probe_ms == 0;
        impl_->current.running = true;
        impl_->current.failed = false;
        if (error != nullptr) error->clear();
        return true;
    } catch (const std::exception& caught) {
        cleanup_locals();
        if (impl_->process != nullptr && WaitForSingleObject(impl_->process, 0) == WAIT_TIMEOUT) {
            if (impl_->job != nullptr) TerminateJobObject(impl_->job, ERROR_OPERATION_ABORTED);
            else TerminateProcess(impl_->process, ERROR_OPERATION_ABORTED);
        }
        close_handle(&impl_->stdin_write);
        close_handle(&impl_->process);
        close_handle(&impl_->job);
        return fail(caught.what());
    }
}

bool FfmpegRecorder::request_stop(std::string* error) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->has_result || impl_->current.stop_requested) {
        if (error != nullptr) error->clear();
        return true;
    }
    if (!impl_->current.attempted) {
        if (error != nullptr) *error = "video recorder was not started";
        return false;
    }
    impl_->refresh_status_locked();
    impl_->current.stop_requested = true;
    impl_->current.starting = false;
    impl_->stop_requested_at = std::chrono::steady_clock::now();
    impl_->process_was_running_at_stop = impl_->current.running;
    if (impl_->current.running) {
        static constexpr char kQuit[] = "q\n";
        DWORD written = 0;
        impl_->stop_signal_sent = impl_->stdin_write != nullptr &&
                                  WriteFile(impl_->stdin_write, kQuit, 2, &written, nullptr) != FALSE && written == 2;
    }
    close_handle(&impl_->stdin_write);
    if (error != nullptr) error->clear();
    return true;
}

std::optional<FfmpegRecorderResult> FfmpegRecorder::poll_stop() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->has_result) return impl_->result;
    if (!impl_->current.stop_requested) return std::nullopt;

    impl_->refresh_status_locked();
    const auto now = std::chrono::steady_clock::now();
    if (impl_->current.running && !impl_->forced_termination &&
        now - impl_->stop_requested_at >= std::chrono::milliseconds(impl_->config.stop_timeout_ms)) {
        impl_->forced_termination = true;
        impl_->force_requested_at = now;
        if (impl_->job != nullptr) TerminateJobObject(impl_->job, ERROR_TIMEOUT);
        else if (impl_->process != nullptr) TerminateProcess(impl_->process, ERROR_TIMEOUT);
        impl_->current.error = "ffmpeg did not stop within the configured timeout";
        impl_->refresh_status_locked();
    }
    if (impl_->current.running && impl_->forced_termination &&
        now - impl_->force_requested_at >= kForcedTerminationObservation) {
        impl_->current.running = false;
        impl_->current.failed = true;
        if (impl_->current.error.empty()) {
            impl_->current.error = "ffmpeg termination could not be observed";
        }
    }
    if (impl_->current.running) return std::nullopt;
    return impl_->finalize_locked();
}

FfmpegRecorderResult FfmpegRecorder::terminate_now(const std::string& reason) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->has_result) return impl_->result;
    impl_->refresh_status_locked();
    impl_->current.stop_requested = true;
    impl_->current.starting = false;
    impl_->process_was_running_at_stop = impl_->current.running;
    if (impl_->current.running) {
        impl_->forced_termination = true;
        if (impl_->job != nullptr) TerminateJobObject(impl_->job, ERROR_OPERATION_ABORTED);
        else if (impl_->process != nullptr) TerminateProcess(impl_->process, ERROR_OPERATION_ABORTED);
    }
    impl_->current.running = false;
    impl_->current.failed = true;
    impl_->current.error = reason.empty() ? "video recording terminated immediately" : reason;
    return impl_->finalize_locked();
}

FfmpegRecorderStatus FfmpegRecorder::status() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->refresh_status_locked();
    return impl_->current;
}

bool FfmpegRecorder::running() const {
    return status().running;
}

}  // namespace adaptive
