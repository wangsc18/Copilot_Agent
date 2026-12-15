#include "ManagerCore.h"

#include <windows.h>
#include <commctrl.h>
#include <shobjidl.h>

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#pragma comment(linker, "\"/manifestdependency:type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")

namespace {

constexpr wchar_t kWindowClass[] = L"CoPilotCollectorManagerWindow";
constexpr wchar_t kWindowTitle[] = L"Co-Pilot 数据采集管理器";
constexpr UINT kWorkerComplete = WM_APP + 1;

enum ControlId {
    IdInstallPage = 100,
    IdVerifyPage,
    IdXPlanePath,
    IdBrowseXPlane,
    IdSiteId,
    IdStationId,
    IdHardwareId,
    IdAudioEnabled,
    IdAudioEndpoint,
    IdRefreshAudio,
    IdTestAudio,
    IdAudioStatus,
    IdInstall,
    IdRestoreVideoPreferences,
    IdInstallStatus,
    IdInstallLog,
    IdSessionPath,
    IdBrowseSession,
    IdLatestSession,
    IdVerify,
    IdVerifyStatus,
    IdVerifyLog,
};

struct WorkerResult {
    enum class Kind { Install, RestoreVideoPreferences, Verify, AudioProbe } kind;
    adaptive::manager::InstallResult install;
    adaptive::manager::MoviePreferencesResult movie_preferences;
    adaptive::manager::ValidationResult validation;
    adaptive::manager::AudioProbeResult audio_probe;
};

struct AppState {
    HWND window = nullptr;
    HFONT font = nullptr;
    bool install_page = true;
    bool busy = false;
    std::filesystem::path package_root;
    std::wstring audio_configuration_root;
    std::vector<adaptive::AudioEndpoint> audio_endpoints;
    std::string tested_audio_endpoint_id;
    std::vector<int> install_controls;
    std::vector<int> verify_controls;
};

std::wstring from_utf8(const std::string& value) {
    if (value.empty()) return {};
    const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(),
                                            static_cast<int>(value.size()), nullptr, 0);
    if (length <= 0) return L"[无法显示UTF-8文本]";
    std::wstring output(static_cast<std::size_t>(length), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()),
                        output.data(), length);
    return output;
}

std::string to_utf8(const std::wstring& value) {
    if (value.empty()) return {};
    const int length = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(),
                                           static_cast<int>(value.size()), nullptr, 0, nullptr, nullptr);
    if (length <= 0) return {};
    std::string output(static_cast<std::size_t>(length), '\0');
    WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()),
                        output.data(), length, nullptr, nullptr);
    return output;
}

std::wstring control_text(HWND window, int id) {
    const int length = GetWindowTextLengthW(GetDlgItem(window, id));
    std::wstring value(static_cast<std::size_t>(length) + 1U, L'\0');
    GetDlgItemTextW(window, id, value.data(), length + 1);
    value.resize(static_cast<std::size_t>(length));
    return value;
}

void set_text(HWND window, int id, const std::wstring& value) {
    SetWindowTextW(GetDlgItem(window, id), value.c_str());
}

HWND add_control(AppState* state, const wchar_t* class_name, const wchar_t* text, DWORD style,
                 int x, int y, int width, int height, int id, DWORD extended = 0) {
    HWND control = CreateWindowExW(extended, class_name, text, WS_CHILD | style, x, y, width, height,
                                   state->window, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                                   GetModuleHandleW(nullptr), nullptr);
    SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(state->font), TRUE);
    return control;
}

std::optional<std::filesystem::path> browse_folder(HWND owner, const wchar_t* title) {
    IFileDialog* dialog = nullptr;
    if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER,
                                IID_PPV_ARGS(&dialog)))) return std::nullopt;
    DWORD options = 0;
    dialog->GetOptions(&options);
    dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
    dialog->SetTitle(title);
    std::optional<std::filesystem::path> selected;
    if (SUCCEEDED(dialog->Show(owner))) {
        IShellItem* item = nullptr;
        if (SUCCEEDED(dialog->GetResult(&item))) {
            PWSTR path = nullptr;
            if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path))) {
                selected = std::filesystem::path(path);
                CoTaskMemFree(path);
            }
            item->Release();
        }
    }
    dialog->Release();
    return selected;
}

std::filesystem::path executable_directory() {
    std::wstring buffer(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size()) return {};
    buffer.resize(length);
    return std::filesystem::path(buffer).parent_path();
}

std::wstring sanitized_computer_name() {
    wchar_t buffer[MAX_COMPUTERNAME_LENGTH + 1]{};
    DWORD size = static_cast<DWORD>(std::size(buffer));
    if (!GetComputerNameW(buffer, &size)) return L"station_01";
    std::wstring result(buffer, size);
    for (auto& character : result) {
        if (!((character >= L'a' && character <= L'z') || (character >= L'A' && character <= L'Z') ||
              (character >= L'0' && character <= L'9') || character == L'_' || character == L'-' || character == L'.')) {
            character = L'_';
        }
    }
    if (result.empty() || !((result[0] >= L'a' && result[0] <= L'z') ||
                            (result[0] >= L'A' && result[0] <= L'Z') || result[0] == L'_')) {
        result.insert(result.begin(), L'_');
    }
    return result;
}

void populate_site_fields(AppState* state) {
    const auto root = std::filesystem::path(control_text(state->window, IdXPlanePath));
    const auto site = adaptive::manager::load_site_identifiers(root);
    if (site.has_value()) {
        set_text(state->window, IdSiteId, from_utf8(site->site_id));
        set_text(state->window, IdStationId, from_utf8(site->station_id));
        set_text(state->window, IdHardwareId, from_utf8(site->hardware_profile_id));
    } else if (control_text(state->window, IdStationId).empty()) {
        set_text(state->window, IdStationId, sanitized_computer_name());
    }
}

bool audio_enabled(const AppState* state) {
    return IsDlgButtonChecked(state->window, IdAudioEnabled) == BST_CHECKED;
}

std::optional<adaptive::AudioEndpoint> selected_audio_endpoint(const AppState* state) {
    const LRESULT selected = SendMessageW(GetDlgItem(state->window, IdAudioEndpoint),
                                          CB_GETCURSEL, 0, 0);
    if (selected == CB_ERR || selected < 0 ||
        static_cast<std::size_t>(selected) >= state->audio_endpoints.size()) {
        return std::nullopt;
    }
    return state->audio_endpoints[static_cast<std::size_t>(selected)];
}

void update_audio_control_state(AppState* state) {
    const bool enabled = audio_enabled(state);
    EnableWindow(GetDlgItem(state->window, IdAudioEndpoint), !state->busy && enabled);
    EnableWindow(GetDlgItem(state->window, IdRefreshAudio), !state->busy);
    EnableWindow(GetDlgItem(state->window, IdTestAudio), !state->busy && enabled &&
                 selected_audio_endpoint(state).has_value());
}

void invalidate_audio_test(AppState* state, const wchar_t* status) {
    state->tested_audio_endpoint_id.clear();
    if (status != nullptr) set_text(state->window, IdAudioStatus, status);
}

void refresh_audio_endpoints(AppState* state, bool load_installed_config) {
    std::string preferred_endpoint_id;
    bool configured_enabled = audio_enabled(state);
    bool had_installed_config = false;
    std::string config_error;
    if (load_installed_config) {
        state->audio_configuration_root = control_text(state->window, IdXPlanePath);
        const auto xplane = std::filesystem::path(state->audio_configuration_root);
        const auto installed = adaptive::manager::load_installed_audio_config(xplane, &config_error);
        if (installed.has_value()) {
            had_installed_config = true;
            configured_enabled = installed->enabled;
            preferred_endpoint_id = installed->endpoint_id;
        }
    } else if (const auto selected = selected_audio_endpoint(state); selected.has_value()) {
        preferred_endpoint_id = selected->id;
    }

    std::string enumeration_error;
    auto endpoints = adaptive::manager::enumerate_audio_endpoints(&enumeration_error);
    const auto selection = adaptive::manager::choose_audio_endpoint(endpoints, preferred_endpoint_id);
    state->audio_endpoints = std::move(endpoints);
    HWND combo = GetDlgItem(state->window, IdAudioEndpoint);
    SendMessageW(combo, CB_RESETCONTENT, 0, 0);
    for (const auto& endpoint : state->audio_endpoints) {
        std::wstring label = from_utf8(endpoint.name);
        if (endpoint.is_default_communications) label += L" [Windows 默认通信设备]";
        SendMessageW(combo, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str()));
    }
    if (selection.index.has_value()) {
        SendMessageW(combo, CB_SETCURSEL, static_cast<WPARAM>(*selection.index), 0);
    }
    CheckDlgButton(state->window, IdAudioEnabled,
                   configured_enabled ? BST_CHECKED : BST_UNCHECKED);
    invalidate_audio_test(state, nullptr);

    if (!enumeration_error.empty()) {
        set_text(state->window, IdAudioStatus,
                 L"麦克风枚举失败：" + from_utf8(enumeration_error));
    } else if (!selection.index.has_value()) {
        set_text(state->window, IdAudioStatus, L"没有找到可用的 Windows 录音设备。请连接麦克风后刷新。");
    } else if (!config_error.empty()) {
        set_text(state->window, IdAudioStatus,
                 L"现有 audio.json 无效，已选择可用设备；安装前请测试麦克风。");
    } else if (selection.preserved_preferred && had_installed_config) {
        set_text(state->window, IdAudioStatus, configured_enabled
                     ? L"已保留现有麦克风配置；安装前请进行 5 秒试录。"
                     : L"已保留现有麦克风配置；同步录音当前关闭。");
    } else if (!preferred_endpoint_id.empty()) {
        set_text(state->window, IdAudioStatus,
                 L"原麦克风当前不可用，已回退到可用设备；安装前请测试。");
    } else if (selection.used_default_communications) {
        set_text(state->window, IdAudioStatus,
                 L"已选择 Windows 默认通信设备；请说话并进行 5 秒试录。");
    } else {
        set_text(state->window, IdAudioStatus,
                 L"未设置默认通信设备，已选择第一个可用麦克风；请测试。");
    }
    update_audio_control_state(state);
}

void show_page(AppState* state, bool install_page) {
    state->install_page = install_page;
    for (const int id : state->install_controls) ShowWindow(GetDlgItem(state->window, id), install_page ? SW_SHOW : SW_HIDE);
    for (const int id : state->verify_controls) ShowWindow(GetDlgItem(state->window, id), install_page ? SW_HIDE : SW_SHOW);
    EnableWindow(GetDlgItem(state->window, IdInstallPage), !install_page);
    EnableWindow(GetDlgItem(state->window, IdVerifyPage), install_page);
}

void set_busy(AppState* state, bool busy) {
    state->busy = busy;
    EnableWindow(GetDlgItem(state->window, IdInstall), !busy);
    EnableWindow(GetDlgItem(state->window, IdRestoreVideoPreferences), !busy);
    EnableWindow(GetDlgItem(state->window, IdVerify), !busy);
    EnableWindow(GetDlgItem(state->window, IdBrowseXPlane), !busy);
    EnableWindow(GetDlgItem(state->window, IdBrowseSession), !busy);
    EnableWindow(GetDlgItem(state->window, IdLatestSession), !busy);
    EnableWindow(GetDlgItem(state->window, IdAudioEnabled), !busy);
    update_audio_control_state(state);
}

std::wstring install_log(const adaptive::manager::InstallResult& result) {
    std::wostringstream output;
    for (const auto& message : result.messages) output << L"[信息] " << from_utf8(message) << L"\r\n";
    for (const auto& warning : result.warnings) output << L"[警告] " << from_utf8(warning) << L"\r\n";
    if (!result.error.empty()) output << L"[失败] " << from_utf8(result.error) << L"\r\n";
    return output.str();
}

std::wstring validation_log(const adaptive::manager::ValidationResult& result) {
    std::wostringstream output;
    output << L"Mode: " << from_utf8(result.mode) << L"\r\nProfile: " << from_utf8(result.profile_id) << L"\r\n";
    output << L"Usability: telemetry=" << (result.telemetry_usable ? L"YES" : L"NO")
           << L", audio=" << (result.audio_usable ? L"YES" : L"NO")
           << L", video=" << (result.video_usable ? L"YES" : L"NO")
           << L", multimodal=" << (result.multimodal_usable ? L"YES" : L"NO")
           << L"\r\n";
    output << L"Controls: " << result.control_frames << L", vector=" << result.control_vector_length;
    if (result.control_median_ms.has_value()) output << L", median=" << std::fixed << std::setprecision(3) << *result.control_median_ms << L" ms";
    output << L"\r\nStates: " << result.state_frames << L", vector=" << result.state_vector_length;
    if (result.state_median_ms.has_value()) output << L", median=" << std::fixed << std::setprecision(3) << *result.state_median_ms << L" ms";
    if (result.state_validity_mask_present) {
        output << L"\r\nState values: valid=" << result.state_valid_values
               << L", masked=" << result.state_invalid_values;
        if (!result.invalid_state_channels.empty()) {
            output << L"\r\nMasked state channels: ";
            for (std::size_t index = 0; index < result.invalid_state_channels.size(); ++index) {
                if (index > 0) output << L", ";
                output << from_utf8(result.invalid_state_channels[index]);
            }
        }
    } else if (result.state_frames > 0) {
        output << L"\r\nState validity: legacy file without masks (all values treated as valid)";
    }
    output << L"\r\nAudio: ";
    if (!result.audio_present) {
        output << L"not declared (legacy session)";
    } else {
        output << (result.audio_required ? L"required" : L"optional")
               << L", " << (result.audio_valid ? L"valid" : L"not valid")
               << L", frames=" << result.audio_frames;
        if (result.audio_sample_rate_hz > 0) {
            output << L", " << result.audio_sample_rate_hz << L" Hz/" << result.audio_channels << L" ch";
        }
        if (result.audio_duration_s.has_value()) {
            output << L", duration=" << std::fixed << std::setprecision(3) << *result.audio_duration_s << L" s";
        }
        if (result.audio_header_finalized) {
            output << L"\r\nAudio coverage: device=" << std::fixed << std::setprecision(1)
                   << result.audio_coverage_ratio * 100.0 << L"%, timeline="
                   << result.audio_timeline_coverage_ratio * 100.0 << L"%, captured="
                   << result.audio_captured_frames << L", filled gap=" << result.audio_gap_frames;
            output << L"\r\nAudio reconnect: attempts=" << result.audio_reconnect_attempts
                   << L", successes=" << result.audio_reconnect_successes
                   << L", failures=" << result.audio_reconnect_failures
                   << L", gaps=" << result.audio_reconnect_gap_count;
        }
        if (!result.audio_endpoint_name.empty()) {
            output << L"\r\nAudio input: " << from_utf8(result.audio_endpoint_name);
        }
        if (result.audio_activity_metrics_present) {
            output << L"\r\nAudio activity: "
                   << (result.audio_speech_activity_detected ? L"sustained signal activity detected"
                                                             : L"no sustained signal activity")
                   << L", active=" << result.audio_active_duration_ms << L" ms ("
                   << std::fixed << std::setprecision(1)
                   << result.audio_active_fraction * 100.0 << L"%), RMS="
                   << std::setprecision(4) << result.audio_overall_rms;
        }
        if (!result.audio_terminal_error.empty()) {
            output << L"\r\nAudio terminal error: " << from_utf8(result.audio_terminal_error);
        } else if (!result.audio_last_reconnect_error.empty()) {
            output << L"\r\nLast audio reconnect error: "
                   << from_utf8(result.audio_last_reconnect_error);
        }
    }
    output << L"\r\nVideo: ";
    if (result.video_status.empty()) {
        output << L"not declared (legacy session)";
    } else {
        output << (result.video_requested ? L"requested" : L"not requested")
               << L", " << (result.video_valid ? L"valid" : L"not valid")
               << L", status=" << from_utf8(result.video_status);
        if (result.video_present) {
            output << L", bytes=" << result.video_size_bytes
                   << L"\r\nVideo file: " << from_utf8(result.video_filename);
        }
        if (!result.video_processing_status.empty()) {
            output << L"\r\nVideo processing: " << from_utf8(result.video_processing_status)
                   << L", content checked="
                   << (result.video_content_validated ? L"YES" : L"NO");
            if (result.video_source_duration_us > 0 || result.video_output_duration_us > 0) {
                output << L", source/output=" << std::fixed << std::setprecision(3)
                       << static_cast<double>(result.video_source_duration_us) / 1'000'000.0
                       << L"/"
                       << static_cast<double>(result.video_output_duration_us) / 1'000'000.0
                       << L" s";
            }
            if (result.video_recovered) output << L" (recovered)";
        }
        if (!result.video_processing_error.empty()) {
            output << L"\r\nVideo processing error: "
                   << from_utf8(result.video_processing_error);
        }
    }
    output << L"\r\n\r\n";
    for (const auto& warning : result.warnings) output << L"[警告] " << from_utf8(warning) << L"\r\n";
    for (const auto& failure : result.failures) output << L"[失败] " << from_utf8(failure) << L"\r\n";
    return output.str();
}

void start_install(AppState* state) {
    adaptive::manager::InstallRequest request;
    request.package_root = state->package_root;
    request.xplane_root = std::filesystem::path(control_text(state->window, IdXPlanePath));
    request.site = {to_utf8(control_text(state->window, IdSiteId)),
                    to_utf8(control_text(state->window, IdStationId)),
                    to_utf8(control_text(state->window, IdHardwareId))};
    set_text(state->window, IdInstallStatus, L"正在校验安装包并安装，请稍候...");
    set_text(state->window, IdInstallLog, L"");
    set_busy(state, true);
    const HWND window = state->window;
    std::thread([window, request = std::move(request)]() mutable {
        auto completed = std::make_unique<WorkerResult>();
        completed->kind = WorkerResult::Kind::Install;
        completed->install = adaptive::manager::install(request);
        PostMessageW(window, kWorkerComplete, 0, reinterpret_cast<LPARAM>(completed.release()));
    }).detach();
}

void start_restore_video_preferences(AppState* state) {
    const auto xplane = std::filesystem::path(control_text(state->window, IdXPlanePath));
    set_text(state->window, IdInstallStatus, L"正在恢复 X-Plane 原始录屏设置...");
    set_busy(state, true);
    const HWND window = state->window;
    std::thread([window, xplane]() {
        auto completed = std::make_unique<WorkerResult>();
        completed->kind = WorkerResult::Kind::RestoreVideoPreferences;
        completed->movie_preferences =
            adaptive::manager::restore_installed_movie_preferences(xplane);
        PostMessageW(window, kWorkerComplete, 0, reinterpret_cast<LPARAM>(completed.release()));
    }).detach();
}

void start_audio_test(AppState* state) {
    const auto endpoint = selected_audio_endpoint(state);
    if (!endpoint.has_value()) {
        set_text(state->window, IdAudioStatus, L"没有可测试的麦克风，请刷新设备列表。");
        return;
    }
    invalidate_audio_test(state, L"正在试录 5 秒，请持续对着麦克风清晰说话，不要只发出短促声音...");
    set_busy(state, true);
    const HWND window = state->window;
    const std::string endpoint_id = endpoint->id;
    std::thread([window, endpoint_id]() {
        auto completed = std::make_unique<WorkerResult>();
        completed->kind = WorkerResult::Kind::AudioProbe;
        completed->audio_probe = adaptive::manager::test_audio_endpoint(endpoint_id, 5);
        PostMessageW(window, kWorkerComplete, 0, reinterpret_cast<LPARAM>(completed.release()));
    }).detach();
}

void start_verify(AppState* state) {
    const auto session = std::filesystem::path(control_text(state->window, IdSessionPath));
    set_text(state->window, IdVerifyStatus, L"正在验证Session，请稍候...");
    set_text(state->window, IdVerifyLog, L"");
    set_busy(state, true);
    const HWND window = state->window;
    std::thread([window, session]() {
        auto completed = std::make_unique<WorkerResult>();
        completed->kind = WorkerResult::Kind::Verify;
        completed->validation = adaptive::manager::validate_session_with_video_recovery(session);
        PostMessageW(window, kWorkerComplete, 0, reinterpret_cast<LPARAM>(completed.release()));
    }).detach();
}

void choose_latest_session(AppState* state) {
    const auto xplane = std::filesystem::path(control_text(state->window, IdXPlanePath));
    const auto sessions = xplane / "CoPilotAdaptiveDataCollector" / "sessions";
    std::optional<std::filesystem::directory_entry> latest;
    std::error_code error;
    if (std::filesystem::is_directory(sessions, error)) {
        for (const auto& entry : std::filesystem::directory_iterator(sessions, error)) {
            if (!entry.is_directory()) continue;
            const auto name = entry.path().filename().wstring();
            if (name.size() >= 8 && name.substr(name.size() - 8) == L".partial") continue;
            if (!latest.has_value() || entry.last_write_time() > latest->last_write_time()) latest = entry;
        }
    }
    if (latest.has_value()) set_text(state->window, IdSessionPath, latest->path().wstring());
    else MessageBoxW(state->window, L"没有在当前X-Plane目录下找到已完成的Session。", kWindowTitle, MB_OK | MB_ICONINFORMATION);
}

void create_ui(AppState* state) {
    state->font = CreateFontW(-18, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                              OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                              DEFAULT_PITCH | FF_DONTCARE, L"Microsoft YaHei UI");
    add_control(state, L"BUTTON", L"安装 / 更新插件", WS_VISIBLE | BS_PUSHBUTTON, 24, 18, 170, 40, IdInstallPage);
    add_control(state, L"BUTTON", L"验证数据", WS_VISIBLE | BS_PUSHBUTTON, 204, 18, 170, 40, IdVerifyPage);

    const auto install = [&](const wchar_t* cls, const wchar_t* text, DWORD style, int x, int y, int w, int h, int id, DWORD ex = 0) {
        add_control(state, cls, text, WS_VISIBLE | style, x, y, w, h, id, ex);
        state->install_controls.push_back(id);
    };
    install(L"STATIC", L"X-Plane 11 安装目录", SS_LEFT, 24, 82, 220, 28, -1001);
    install(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL, 24, 112, 680, 32, IdXPlanePath, WS_EX_CLIENTEDGE);
    install(L"BUTTON", L"浏览...", BS_PUSHBUTTON, 716, 112, 110, 32, IdBrowseXPlane);
    install(L"STATIC", L"首次安装请填写稳定的英文标识；更新时会自动读取现有配置。", SS_LEFT, 24, 158, 720, 28, -1002);
    install(L"STATIC", L"学校标识 site_id", SS_LEFT, 24, 194, 210, 26, -1003);
    install(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL, 250, 190, 310, 32, IdSiteId, WS_EX_CLIENTEDGE);
    install(L"STATIC", L"电脑标识 station_id", SS_LEFT, 24, 236, 210, 26, -1004);
    install(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL, 250, 232, 310, 32, IdStationId, WS_EX_CLIENTEDGE);
    install(L"STATIC", L"硬件标识 hardware_profile_id", SS_LEFT, 24, 278, 220, 26, -1005);
    install(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL, 250, 274, 310, 32, IdHardwareId, WS_EX_CLIENTEDGE);
    install(L"BUTTON", L"恢复原始录屏设置", BS_PUSHBUTTON, 24, 320, 220, 48,
            IdRestoreVideoPreferences);
    install(L"BUTTON", L"安装 / 更新", BS_DEFPUSHBUTTON, 620, 320, 206, 48, IdInstall);
    install(L"STATIC", L"请选择X-Plane目录。", SS_LEFT, 24, 376, 802, 28, IdInstallStatus);
    install(L"EDIT", L"", WS_BORDER | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY | WS_VSCROLL,
            24, 408, 802, 282, IdInstallLog, WS_EX_CLIENTEDGE);

    const auto verify = [&](const wchar_t* cls, const wchar_t* text, DWORD style, int x, int y, int w, int h, int id, DWORD ex = 0) {
        add_control(state, cls, text, style, x, y, w, h, id, ex);
        state->verify_controls.push_back(id);
    };
    verify(L"STATIC", L"选择需要验证的Session目录", SS_LEFT, 24, 82, 300, 28, -2001);
    verify(L"EDIT", L"", WS_BORDER | ES_AUTOHSCROLL, 24, 112, 580, 32, IdSessionPath, WS_EX_CLIENTEDGE);
    verify(L"BUTTON", L"浏览...", BS_PUSHBUTTON, 616, 112, 100, 32, IdBrowseSession);
    verify(L"BUTTON", L"最新 Session", BS_PUSHBUTTON, 726, 112, 100, 32, IdLatestSession);
    verify(L"BUTTON", L"开始验证", BS_DEFPUSHBUTTON, 620, 170, 206, 48, IdVerify);
    verify(L"STATIC", L"验证过程只读，不会修改Session文件。", SS_LEFT, 24, 184, 540, 28, IdVerifyStatus);
    verify(L"EDIT", L"", WS_BORDER | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY | WS_VSCROLL,
           24, 232, 802, 336, IdVerifyLog, WS_EX_CLIENTEDGE);

    if (const auto last = adaptive::manager::load_last_xplane_root(); last.has_value()) {
        set_text(state->window, IdXPlanePath, last->wstring());
        populate_site_fields(state);
    } else set_text(state->window, IdStationId, sanitized_computer_name());
    show_page(state, true);
}

LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
    auto* state = reinterpret_cast<AppState*>(GetWindowLongPtrW(window, GWLP_USERDATA));
    if (message == WM_NCCREATE) {
        const auto* create = reinterpret_cast<CREATESTRUCTW*>(lparam);
        state = static_cast<AppState*>(create->lpCreateParams);
        state->window = window;
        SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(state));
    }
    if (state == nullptr) return DefWindowProcW(window, message, wparam, lparam);
    switch (message) {
        case WM_CREATE: create_ui(state); return 0;
        case WM_COMMAND: {
            switch (LOWORD(wparam)) {
                case IdInstallPage: show_page(state, true); return 0;
                case IdVerifyPage: show_page(state, false); return 0;
                case IdBrowseXPlane: {
                    if (const auto selected = browse_folder(window, L"选择X-Plane 11安装目录"); selected.has_value()) {
                        set_text(window, IdXPlanePath, selected->wstring());
                        populate_site_fields(state);
                    }
                    return 0;
                }
                case IdAudioEnabled:
                    if (HIWORD(wparam) == BN_CLICKED) {
                        invalidate_audio_test(
                            state, audio_enabled(state)
                                       ? L"同步录音已启用；请选择麦克风并进行 5 秒试录。"
                                       : L"同步录音已关闭；正式采集将无法开始。");
                        update_audio_control_state(state);
                    }
                    return 0;
                case IdAudioEndpoint:
                    if (HIWORD(wparam) == CBN_SELCHANGE) {
                        invalidate_audio_test(state, L"麦克风已更改，请重新进行 5 秒试录。");
                    }
                    return 0;
                case IdRefreshAudio: refresh_audio_endpoints(state, false); return 0;
                case IdTestAudio: start_audio_test(state); return 0;
                case IdBrowseSession: {
                    if (const auto selected = browse_folder(window, L"选择Session目录"); selected.has_value()) {
                        set_text(window, IdSessionPath, selected->wstring());
                    }
                    return 0;
                }
                case IdLatestSession: choose_latest_session(state); return 0;
                case IdInstall: start_install(state); return 0;
                case IdRestoreVideoPreferences: start_restore_video_preferences(state); return 0;
                case IdVerify: start_verify(state); return 0;
                default: break;
            }
            break;
        }
        case kWorkerComplete: {
            std::unique_ptr<WorkerResult> completed(reinterpret_cast<WorkerResult*>(lparam));
            set_busy(state, false);
            if (completed->kind == WorkerResult::Kind::Install) {
                set_text(window, IdInstallStatus, completed->install.success ? L"安装成功" : L"安装失败");
                set_text(window, IdInstallLog, install_log(completed->install));
            } else if (completed->kind == WorkerResult::Kind::RestoreVideoPreferences) {
                const auto& result = completed->movie_preferences;
                set_text(window, IdInstallStatus,
                         result.success ? L"已恢复 X-Plane 原始录屏设置" : L"恢复录屏设置失败");
                set_text(window, IdInstallLog,
                         result.success
                             ? (result.changed ? L"已从安装时备份恢复 X-Plane.prf。"
                                               : L"X-Plane.prf 已经与安装时备份一致。")
                             : from_utf8(result.error));
                if (!result.warning.empty()) {
                    set_text(window, IdInstallLog,
                             control_text(window, IdInstallLog) + L"\r\n[Warning] " +
                                 from_utf8(result.warning));
                }
            } else if (completed->kind == WorkerResult::Kind::Verify) {
                const auto& result = completed->validation;
                const wchar_t* status = !result.passed ? L"验证失败" :
                                        result.multimodal_usable ? L"验证通过（多模态可用）" :
                                        result.telemetry_usable ? L"验证通过（遥测可用，部分模态不可用）" :
                                        result.warnings.empty() ? L"验证通过" : L"验证通过（有警告）";
                set_text(window, IdVerifyStatus, status);
                set_text(window, IdVerifyLog, validation_log(result));
            } else {
                const auto& result = completed->audio_probe;
                const auto selected = selected_audio_endpoint(state);
                std::wostringstream status;
                if (result.success && selected.has_value() && selected->id == result.endpoint_id) {
                    state->tested_audio_endpoint_id = result.endpoint_id;
                    status << L"试录通过：" << from_utf8(result.endpoint_name)
                           << L"，持续声音 " << result.active_duration_ms << L" ms（"
                           << std::fixed << std::setprecision(1) << result.active_fraction * 100.0
                           << L"%），RMS " << std::setprecision(4) << result.overall_rms
                           << L"。可以安装。";
                } else if (result.success) {
                    status << L"试录完成，但麦克风选择已经变化，请重新测试。";
                } else {
                    state->tested_audio_endpoint_id.clear();
                    status << L"试录失败：" << from_utf8(result.error)
                           << L"。请在整个 5 秒试录中持续说话，并检查设备、静音状态和 Windows 麦克风权限。";
                }
                set_text(window, IdAudioStatus, status.str());
            }
            return 0;
        }
        case WM_CLOSE:
            if (state->busy) {
                MessageBoxW(window, L"当前任务尚未完成，请稍候。", kWindowTitle, MB_OK | MB_ICONINFORMATION);
                return 0;
            }
            DestroyWindow(window);
            return 0;
        case WM_DESTROY:
            if (state->font != nullptr) DeleteObject(state->font);
            PostQuitMessage(0);
            return 0;
        default: break;
    }
    return DefWindowProcW(window, message, wparam, lparam);
}

}  // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show_command) {
    SetProcessDPIAware();
    const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    INITCOMMONCONTROLSEX controls{sizeof(controls), ICC_STANDARD_CLASSES | ICC_PROGRESS_CLASS};
    InitCommonControlsEx(&controls);

    WNDCLASSEXW window_class{};
    window_class.cbSize = sizeof(window_class);
    window_class.lpfnWndProc = window_proc;
    window_class.hInstance = instance;
    window_class.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    window_class.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    window_class.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    window_class.lpszClassName = kWindowClass;
    if (!RegisterClassExW(&window_class)) return 1;

    AppState state;
    state.package_root = executable_directory();
    const HWND window = CreateWindowExW(0, kWindowClass, kWindowTitle,
                                         WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
                                         CW_USEDEFAULT, CW_USEDEFAULT, 870, 770, nullptr, nullptr, instance, &state);
    if (window == nullptr) return 2;
    ShowWindow(window, show_command);
    UpdateWindow(window);
    MSG message{};
    while (GetMessageW(&message, nullptr, 0, 0) > 0) {
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    if (SUCCEEDED(com)) CoUninitialize();
    return static_cast<int>(message.wParam);
}
