#include "MicrophonePanel.h"

#include <windows.h>
#include <commctrl.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <utility>

namespace adaptive {
namespace {
constexpr wchar_t kWindowClass[] = L"CoPilotPluginMicrophonePanel";
constexpr UINT_PTR kMeterTimer = 1;
constexpr UINT kMeterRefreshMs = 50;
constexpr ULONGLONG kTestDurationMs = 5'000;
constexpr ULONGLONG kMeterStaleMs = 250;
constexpr double kMeterFloorDb = -60.0;
enum ControlId { Device = 100, Refresh, Save, Test, Meter, Level, Status };

std::wstring wide(const std::string& text) {
    if (text.empty()) return {};
    const int count = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring result(count, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), result.data(), count);
    return result;
}
}  // namespace

struct MicrophonePanel::Impl {
    HWND window = nullptr;
    HFONT font = nullptr;
    bool registered = false;
    AudioConfig config;
    SaveEndpoint save;
    RecordingStatus recording_status;
    std::vector<AudioEndpoint> endpoints;
    AudioRecorder probe;
    SessionClock clock;
    std::filesystem::path probe_directory;
    ULONGLONG deadline = 0;
    bool monitor_recording = false;
    double test_peak = 0.0;

    void text(int id, const std::wstring& value) {
        SetDlgItemTextW(window, id, value.c_str());
    }

    void control(const wchar_t* type, const wchar_t* label, DWORD style,
                 int x, int y, int width, int height, int id) {
        HWND child = CreateWindowExW(0, type, label, WS_CHILD | WS_VISIBLE | style,
                                      x, y, width, height, window,
                                      reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                                      GetModuleHandleW(nullptr), nullptr);
        SendMessageW(child, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
    }

    const AudioEndpoint* selected() const {
        const auto index = SendDlgItemMessageW(window, Device, CB_GETCURSEL, 0, 0);
        return index >= 0 && static_cast<std::size_t>(index) < endpoints.size()
                   ? &endpoints[static_cast<std::size_t>(index)] : nullptr;
    }

    void refresh() {
        stop_test();
        std::string error;
        endpoints = AudioRecorder::enumerate_input_endpoints(&error);
        SendDlgItemMessageW(window, Device, CB_RESETCONTENT, 0, 0);
        int selection = -1;
        for (std::size_t index = 0; index < endpoints.size(); ++index) {
            auto label = wide(endpoints[index].name);
            if (endpoints[index].is_default_communications) label += L" [Default]";
            SendDlgItemMessageW(window, Device, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str()));
            if (endpoints[index].id == config.endpoint_id ||
                (config.endpoint_id.empty() && endpoints[index].is_default_communications)) {
                selection = static_cast<int>(index);
            }
        }
        if (selection < 0 && config.endpoint_id.empty() && !endpoints.empty()) selection = 0;
        SendDlgItemMessageW(window, Device, CB_SETCURSEL, selection, 0);
        text(Status, !error.empty() ? wide(error) : endpoints.empty() ? L"No microphone detected."
                         : selection < 0 ? L"Saved microphone is unavailable. Select an input."
                                         : L"Ready");
    }

    void stop_test() {
        if (deadline == 0) return;
        if (!monitor_recording) (void)probe.stop();
        deadline = 0;
        monitor_recording = false;
        if (!probe_directory.empty()) {
            std::error_code ignored;
            for (const auto* name : {"audio.wav", "audio_timing.jsonl", "audio_manifest.json"}) {
                std::filesystem::remove(probe_directory / name, ignored);
            }
            std::filesystem::remove(probe_directory, ignored);
            probe_directory.clear();
        }
        if (window) {
            text(Test, L"Test microphone (5 s)");
            SendDlgItemMessageW(window, Meter, PBM_SETPOS, 0, 0);
            text(Level, L"-60 dBFS");
        }
    }

    void start_test() {
        if (deadline != 0) { stop_test(); text(Status, L"Test stopped"); return; }
        const auto* endpoint = selected();
        if (!endpoint) { text(Status, L"Select a microphone first."); return; }
        const auto live = recording_status();
        monitor_recording = live.running && live.actual_endpoint_id == endpoint->id;
        deadline = GetTickCount64() + kTestDurationMs;
        test_peak = 0.0;
        if (!monitor_recording) {
            auto test_config = config;
            test_config.enabled = true;
            test_config.endpoint_id = endpoint->id;
            probe_directory = std::filesystem::temp_directory_path() /
                ("copilot-plugin-mic-test-" + std::to_string(GetCurrentProcessId()) + "-" +
                 std::to_string(GetTickCount64()));
            clock.start();
            std::string error;
            if (!probe.start(test_config, probe_directory, clock, &error)) {
                stop_test();
                text(Status, wide(error));
                return;
            }
        }
        deadline = GetTickCount64() + kTestDurationMs;
        text(Test, L"Stop test");
        text(Status, L"Testing...");
    }

    void tick() {
        if (deadline == 0) return;
        const auto now = GetTickCount64();
        const auto status = monitor_recording ? recording_status() : probe.status();
        const double peak = status.running && now - status.level_updated_tick_ms <= kMeterStaleMs
                                ? status.recent_peak_level : 0.0;
        test_peak = std::max(test_peak, peak);
        const double db = peak > 0 ? std::clamp(20.0 * std::log10(peak), kMeterFloorDb, 0.0)
                                   : kMeterFloorDb;
        SendDlgItemMessageW(window, Meter, PBM_SETPOS,
                           static_cast<WPARAM>(100.0 * (db - kMeterFloorDb) / -kMeterFloorDb), 0);
        std::wostringstream level;
        level << std::fixed << std::setprecision(1) << db << L" dBFS";
        text(Level, level.str());
        if (status.failed || now >= deadline) {
            const auto message = status.failed ? wide(status.error)
                : audio_signal_detected(test_peak) ? L"Test complete: audio signal detected."
                                                   : L"Test complete: no audio signal detected.";
            stop_test();
            text(Status, message);
        }
    }

    void create_controls() {
        font = CreateFontW(-17, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                          OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                          DEFAULT_PITCH, L"Microsoft YaHei UI");
        control(L"STATIC", L"Microphone", 0, 16, 12, 470, 24, -1);
        control(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, 16, 40, 470, 260, Device);
        SendDlgItemMessageW(window, Device, CB_SETDROPPEDWIDTH, 680, 0);
        control(L"BUTTON", L"Refresh", BS_PUSHBUTTON | WS_TABSTOP, 16, 82, 90, 32, Refresh);
        control(L"BUTTON", L"Save selection", BS_PUSHBUTTON | WS_TABSTOP, 116, 82, 150, 32, Save);
        control(L"BUTTON", L"Test microphone (5 s)", BS_PUSHBUTTON | WS_TABSTOP, 276, 82, 210, 32, Test);
        control(PROGRESS_CLASSW, L"", PBS_SMOOTH, 16, 136, 470, 24, Meter);
        SendDlgItemMessageW(window, Meter, PBM_SETRANGE32, 0, 100);
        control(L"STATIC", L"-60 dBFS", 0, 16, 166, 470, 24, Level);
        control(L"STATIC", L"", 0, 16, 202, 470, 46, Status);
        refresh();
        SetTimer(window, kMeterTimer, kMeterRefreshMs, nullptr);
    }

    static LRESULT CALLBACK procedure(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
        auto* self = reinterpret_cast<Impl*>(GetWindowLongPtrW(window, GWLP_USERDATA));
        if (message == WM_NCCREATE) {
            self = static_cast<Impl*>(reinterpret_cast<CREATESTRUCTW*>(lparam)->lpCreateParams);
            self->window = window;
            SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        }
        if (!self) return DefWindowProcW(window, message, wparam, lparam);
        try {
            if (message == WM_CREATE) { self->create_controls(); return 0; }
            if (message == WM_TIMER) { self->tick(); return 0; }
            if (message == WM_COMMAND) {
                switch (LOWORD(wparam)) {
                    case Refresh: self->refresh(); break;
                    case Test: self->start_test(); break;
                    case Device:
                        if (HIWORD(wparam) == CBN_SELCHANGE) {
                            self->stop_test();
                            self->text(Status, L"Selection changed; not saved yet.");
                        }
                        break;
                    case Save:
                        if (const auto* endpoint = self->selected()) {
                            std::string error;
                            if (self->save(endpoint->id, &error)) {
                                self->config.endpoint_id = endpoint->id;
                                self->text(Status, L"Saved for the next audio recording.");
                            } else self->text(Status, wide(error));
                        }
                        break;
                }
                return 0;
            }
            if (message == WM_CLOSE) { DestroyWindow(window); return 0; }
            if (message == WM_DESTROY) {
                self->stop_test();
                KillTimer(window, kMeterTimer);
                if (self->font) DeleteObject(self->font);
                self->font = nullptr;
                self->window = nullptr;
                return 0;
            }
        } catch (const std::exception& error) {
            self->stop_test();
            self->text(Status, wide(error.what()));
            return 0;
        }
        return DefWindowProcW(window, message, wparam, lparam);
    }
};

MicrophonePanel::MicrophonePanel() : impl_(std::make_unique<Impl>()) {}
MicrophonePanel::~MicrophonePanel() { close(); }

void MicrophonePanel::open(const AudioConfig& config, SaveEndpoint save, RecordingStatus status) {
    if (impl_->window) { ShowWindow(impl_->window, SW_RESTORE); SetForegroundWindow(impl_->window); return; }
    impl_->config = config;
    impl_->save = std::move(save);
    impl_->recording_status = std::move(status);
    INITCOMMONCONTROLSEX controls{sizeof(controls), ICC_PROGRESS_CLASS};
    InitCommonControlsEx(&controls);
    if (!impl_->registered) {
        WNDCLASSW cls{};
        cls.lpfnWndProc = Impl::procedure;
        cls.hInstance = GetModuleHandleW(nullptr);
        cls.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
        cls.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_BTNFACE + 1);
        cls.lpszClassName = kWindowClass;
        if (!RegisterClassW(&cls)) return;
        impl_->registered = true;
    }
    constexpr DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT bounds{0, 0, 502, 264};
    AdjustWindowRect(&bounds, style, FALSE);
    HWND window = CreateWindowExW(WS_EX_APPWINDOW, kWindowClass, L"Co-Pilot Microphone", style,
                                  CW_USEDEFAULT, CW_USEDEFAULT, bounds.right - bounds.left,
                                  bounds.bottom - bounds.top, nullptr, nullptr,
                                  GetModuleHandleW(nullptr), impl_.get());
    if (window) { ShowWindow(window, SW_SHOW); SetForegroundWindow(window); }
}

void MicrophonePanel::stop_test() { impl_->stop_test(); }

void MicrophonePanel::close() {
    if (impl_->window) DestroyWindow(impl_->window);
    if (impl_->registered) {
        UnregisterClassW(kWindowClass, GetModuleHandleW(nullptr));
        impl_->registered = false;
    }
}

void MicrophonePanel::pump() {
    MSG message{};
    while (impl_->window && PeekMessageW(&message, impl_->window, 0, 0, PM_REMOVE)) {
        if (!IsDialogMessageW(impl_->window, &message)) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}
}  // namespace adaptive
