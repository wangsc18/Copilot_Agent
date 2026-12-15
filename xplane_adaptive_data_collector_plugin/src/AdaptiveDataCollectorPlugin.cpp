#include "AdaptiveTypes.h"
#include "AudioCapture.h"
#include "AutoCapture.h"
#include "BuildInfo.h"
#include "CommandPhase.h"
#include "FfmpegRecorder.h"
#include "MicrophonePanel.h"
#include "Profile.h"
#include "SamplingClock.h"
#include "SessionClock.h"
#include "SessionWriter.h"
#include "Sha256.h"
#include "VideoCapture.h"
#include "VideoConfig.h"
#include "VideoTranscoder.h"
#include "XPlaneVersion.h"

#include <nlohmann/json.hpp>

#include <windows.h>

#include "XPLMDataAccess.h"
#include "XPLMDisplay.h"
#include "XPLMGraphics.h"
#include "XPLMMenus.h"
#include "XPLMPlanes.h"
#include "XPLMPlugin.h"
#include "XPLMProcessing.h"
#include "XPLMUtilities.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using adaptive::AircraftIdentity;
using adaptive::AudioCaptureResult;
using adaptive::AudioConfig;
using adaptive::AudioRecorder;
using adaptive::ChannelKind;
using adaptive::CommandInputPhase;
using adaptive::CommandPhaseTracker;
using adaptive::ControlDefinition;
using adaptive::Profile;
using adaptive::SessionStartRequest;
using adaptive::SessionWriter;
using adaptive::SiteConfig;
using json = nlohmann::json;
using SteadyClock = std::chrono::steady_clock;

constexpr const char* kPluginVersion = adaptive::kReleaseVersion;
constexpr const char* kCollectorDirectory = "CoPilotAdaptiveDataCollector";
constexpr const char* kOldPluginSignature = "co.copilot.datacollector";
constexpr double kMinimumFormalDurationSeconds = 5.0;
constexpr double kRangeEpsilon = 1e-6;
constexpr std::int64_t kMaximumToleratedSingleGapUs = 1'000'000;
constexpr double kMaximumToleratedGapFraction = 0.01;
constexpr std::uint64_t kMinimumExcessiveGapCount = 3;
constexpr double kMinimumUsableAudioCoverage = 0.98;
constexpr const char* kVideoToggleCommand = "sim/operation/video_record_toggle";
constexpr std::int64_t kVideoPollIntervalUs = 200'000;
constexpr std::int64_t kVideoFinalizeTimeoutUs = 30'000'000;
constexpr std::int64_t kSyncMarkerVisibleUs = 1'000'000;
constexpr std::int64_t kSyncMarkerDrawTimeoutUs = 3'000'000;

std::int64_t epoch_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

std::int64_t steady_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               SteadyClock::now().time_since_epoch()).count();
}

struct CaptureWindowSearch {
    DWORD process_id = 0;
    HWND best_window = nullptr;
    std::uint64_t best_area = 0;
};

BOOL CALLBACK capture_window_callback(HWND window, LPARAM parameter) {
    auto* search = reinterpret_cast<CaptureWindowSearch*>(parameter);
    DWORD process_id = 0;
    GetWindowThreadProcessId(window, &process_id);
    if (process_id != search->process_id || !IsWindowVisible(window) || IsIconic(window) ||
        GetWindow(window, GW_OWNER) != nullptr) {
        return TRUE;
    }
    RECT rectangle{};
    if (!GetClientRect(window, &rectangle)) return TRUE;
    const auto width = std::max<LONG>(0, rectangle.right - rectangle.left);
    const auto height = std::max<LONG>(0, rectangle.bottom - rectangle.top);
    const auto area = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
    if (area > search->best_area) {
        search->best_area = area;
        search->best_window = window;
    }
    return TRUE;
}

std::uintptr_t find_xplane_capture_window() {
    CaptureWindowSearch search;
    search.process_id = GetCurrentProcessId();
    EnumWindows(capture_window_callback, reinterpret_cast<LPARAM>(&search));
    return reinterpret_cast<std::uintptr_t>(search.best_window);
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open " + path.string());
    std::ostringstream output;
    output << input.rdbuf();
    if (!input.good() && !input.eof()) throw std::runtime_error("cannot read " + path.string());
    return output.str();
}

void write_json_file(const std::filesystem::path& path, const json& value) {
    std::filesystem::create_directories(path.parent_path());
    const auto temporary = path.string() + ".tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("cannot create " + temporary);
        output << value.dump(2) << '\n';
        if (!output) throw std::runtime_error("cannot write " + temporary);
    }
    if (std::filesystem::exists(path)) std::filesystem::remove(path);
    std::filesystem::rename(temporary, path);
}

std::string normalize_path(std::string value) {
    std::replace(value.begin(), value.end(), '\\', '/');
    std::transform(value.begin(), value.end(), value.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    return value;
}

std::string read_string_dataref(const char* name) {
    const XPLMDataRef ref = XPLMFindDataRef(name);
    if (ref == nullptr || (XPLMGetDataRefTypes(ref) & xplmType_Data) == 0) return {};
    const int size = XPLMGetDatab(ref, nullptr, 0, 0);
    if (size <= 0 || size > 4096) return {};
    std::vector<char> data(static_cast<std::size_t>(size) + 1U, '\0');
    const int copied = XPLMGetDatab(ref, data.data(), 0, size);
    if (copied <= 0) return {};
    std::string value(data.data(), static_cast<std::size_t>(copied));
    const auto null_position = value.find('\0');
    if (null_position != std::string::npos) value.resize(null_position);
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back())) != 0) value.pop_back();
    return value;
}

struct DataRefBinding {
    XPLMDataRef ref = nullptr;
    XPLMDataTypeID types = xplmType_Unknown;
    int array_index = -1;
    std::string selected_path;
};

struct ResolvedControl {
    const ControlDefinition* definition = nullptr;
    DataRefBinding dataref;
    XPLMCommandRef command = nullptr;
    std::string selected_path;
    CommandPhaseTracker command_tracker;
};

struct ResolvedState {
    const adaptive::StateDefinition* definition = nullptr;
    DataRefBinding dataref;
};

std::optional<DataRefBinding> resolve_dataref(const std::vector<adaptive::SourceCandidate>& candidates) {
    for (const auto& candidate : candidates) {
        const XPLMDataRef ref = XPLMFindDataRef(candidate.path.c_str());
        if (ref == nullptr) continue;
        const XPLMDataTypeID types = XPLMGetDataRefTypes(ref);
        const bool scalar = (types & xplmType_Int) != 0 || (types & xplmType_Float) != 0 ||
                            (types & xplmType_Double) != 0;
        const bool array = (types & xplmType_FloatArray) != 0 || (types & xplmType_IntArray) != 0;
        if (candidate.array_index >= 0 && !array) continue;
        if (candidate.array_index < 0 && !scalar) continue;
        return DataRefBinding{ref, types, candidate.array_index, candidate.path};
    }
    return std::nullopt;
}

std::optional<double> read_scalar(const DataRefBinding& binding) {
    if (binding.ref == nullptr) return std::nullopt;
    if (binding.array_index >= 0) {
        if ((binding.types & xplmType_FloatArray) != 0) {
            float value = 0.0f;
            if (XPLMGetDatavf(binding.ref, &value, binding.array_index, 1) != 1) return std::nullopt;
            return static_cast<double>(value);
        }
        if ((binding.types & xplmType_IntArray) != 0) {
            int value = 0;
            if (XPLMGetDatavi(binding.ref, &value, binding.array_index, 1) != 1) return std::nullopt;
            return static_cast<double>(value);
        }
        return std::nullopt;
    }
    if ((binding.types & xplmType_Double) != 0) return XPLMGetDatad(binding.ref);
    if ((binding.types & xplmType_Float) != 0) return static_cast<double>(XPLMGetDataf(binding.ref));
    if ((binding.types & xplmType_Int) != 0) return static_cast<double>(XPLMGetDatai(binding.ref));
    return std::nullopt;
}

struct ChannelStats {
    bool seen = false;
    double minimum = 0.0;
    double maximum = 0.0;
    double last = 0.0;
    std::uint64_t changes = 0;

    void observe(double value, double deadband) {
        if (!seen) {
            seen = true;
            minimum = maximum = last = value;
            return;
        }
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
        if (std::abs(value - last) > deadband) ++changes;
        last = value;
    }
};

struct StateChannelStats {
    ChannelStats values;
    std::uint64_t valid_samples = 0;
    std::uint64_t invalid_samples = 0;
    std::uint64_t read_failures = 0;
    std::uint64_t non_finite_values = 0;
};

enum class StateSampleStatus {
    Valid,
    ReadFailure,
    NonFinite,
};

struct CalibrationResult {
    std::string channel;
    bool passed = false;
    std::string reason;
    std::optional<double> low;
    std::optional<double> high;
    double observed_span = 0.0;
    bool short_press_observed = false;
    bool hold_observed = false;
    bool end_observed = false;
    std::vector<std::string> crosstalk_channels;
};

enum class CalibrationStage {
    Idle,
    Baseline,
    CaptureLow,
    CaptureHigh,
    CommandShort,
    CommandHold,
    Complete,
};

enum class CollectorMode {
    Survey,
    Formal,
};

enum class SessionState {
    Idle,
    StartingVideo,
    Recording,
    FinalizingVideo,
};

struct SyncMarker {
    std::string marker_id;
    std::string trigger_kind;
    std::string event_instance_id;
    std::int64_t trigger_elapsed_us = 0;
    std::int64_t requested_elapsed_us = 0;
    std::int64_t first_draw_attempt_elapsed_us = -1;
    std::int64_t last_draw_attempt_elapsed_us = -1;
    std::uint64_t draw_attempt_count = 0;
};

std::string mode_name(CollectorMode mode) {
    return mode == CollectorMode::Formal ? "formal" : "survey";
}

struct Button {
    int x;
    int y;
    int width;
    int height;
    int action;
    int value;
    std::string label;
};

enum Action {
    ActionToggleMode = 1,
    ActionProfilePrevious,
    ActionProfileNext,
    ActionConfirmProfile,
    ActionReload,
    ActionStartCalibration,
    ActionAdvanceCalibration,
    ActionCancelCalibration,
    ActionSubjectPrevious,
    ActionSubjectNext,
    ActionStartSession,
    ActionStopSession,
    ActionEventPrevious,
    ActionEventNext,
    ActionEventStart,
    ActionEventEnd,
    ActionScore,
    ActionToggleVideo,
    ActionToggleAutoCapture,
    ActionToggleAudio,
    ActionMicrophoneSettings,
};

class PluginApp {
public:
    bool initialize();
    void shutdown();
    void enable();
    void disable();
    void on_aircraft_loaded();
    void on_aircraft_unloaded();
    void on_airport_loaded();
    float on_flight_loop();
    void on_command(ResolvedControl& control, XPLMCommandPhase phase);
    int on_video_command(XPLMCommandPhase phase);

    void draw(XPLMWindowID window);
    void draw_sync_overlay(XPLMWindowID window);
    int mouse(XPLMWindowID window, int x, int y, XPLMMouseStatus status);
    void toggle_window();

private:
    void reload_configuration();
    bool save_capture_preferences(bool auto_collect, bool record_audio, bool record_video);
    bool save_audio_endpoint(const std::string& endpoint_id, std::string* error);
    void open_microphone_settings();
    AircraftIdentity detect_aircraft() const;
    void auto_select_profile();
    void select_profile(std::size_t index);
    void clear_bindings();
    void resolve_selected_profile();
    bool sample_control_vector(std::vector<double>* values, int* overflows);
    bool sample_state_vector(std::vector<double>* values, std::vector<bool>* validity,
                             std::vector<StateSampleStatus>* statuses,
                             bool* required_state_invalid);

    bool formal_ready(std::string* reason) const;
    bool calibration_receipt_valid() const;
    std::filesystem::path calibration_receipt_path() const;
    void start_calibration();
    void advance_calibration();
    void cancel_calibration();
    void begin_calibration_channel();
    void update_calibration(const std::vector<double>& values, SteadyClock::time_point now);
    void finish_calibration_channel();
    void write_calibration_receipt();
    std::string calibration_prompt() const;

    void start_session(bool automatic = false);
    void start_video_during_session();
    void start_audio_during_session();
    bool begin_recording();
    void abort_pending_session_start(const std::string& reason);
    void stop_session(const std::string& forced_reason = {}, bool immediate = false);
    void finish_session();
    json build_manifest() const;
    json build_setup_snapshot() const;
    json build_summary(const std::vector<std::string>& reasons, double duration_seconds) const;
    void poll_video_capture(bool immediate);
    bool start_native_video_transcode(const std::filesystem::path& source_path);
    void poll_native_video_transcode(bool immediate);
    void handoff_native_video_finalization();
    void refresh_video_candidate();
    void write_video_manifest();
    bool invoke_video_toggle();
    bool uses_ffmpeg_video() const;
    bool video_ready_for_sync_marker() const;
    void consume_ffmpeg_result(const adaptive::FfmpegRecorderResult& result);
    void enqueue_sync_marker(const std::string& trigger_kind,
                             const std::string& event_instance_id,
                             const adaptive::SessionTimestamp& timestamp);
    void advance_sync_markers();
    void finish_sync_markers(const std::string& status);
    void finish_front_sync_marker(const std::string& status);
    void update_sync_overlay_visibility();
    void add_quality_reason(const std::string& reason);
    void add_quality_warning(const std::string& warning);
    void start_event();
    void end_event(bool incomplete = false);
    void write_mark(json mark);
    void write_mark_at(json mark, const adaptive::SessionTimestamp& timestamp);

    void handle_action(int action, int value);
    void create_window();
    void destroy_window();
    void create_sync_overlay();
    void destroy_sync_overlay();
    void setup_menu();
    void teardown_menu();
    void build_buttons();
    void set_status(std::string message) { status_message_ = std::move(message); }

    std::filesystem::path collector_root_;
    std::vector<Profile> profiles_;
    std::vector<std::string> configuration_errors_;
    SiteConfig site_;
    adaptive::Catalogs catalogs_;
    AircraftIdentity aircraft_;
    std::size_t selected_profile_ = std::numeric_limits<std::size_t>::max();
    bool profile_confirmed_ = false;
    CollectorMode mode_ = CollectorMode::Survey;
    std::size_t selected_subject_ = 0;
    std::size_t selected_event_ = 0;

    std::vector<std::unique_ptr<ResolvedControl>> controls_;
    std::vector<ResolvedState> states_;
    std::vector<std::string> unresolved_controls_;
    std::vector<std::string> unresolved_required_states_;
    std::vector<std::string> unresolved_optional_states_;

    CalibrationStage calibration_stage_ = CalibrationStage::Idle;
    std::size_t calibration_channel_ = 0;
    SteadyClock::time_point calibration_stage_started_{};
    std::vector<CalibrationResult> calibration_results_;
    std::vector<double> calibration_minima_;
    std::vector<double> calibration_maxima_;
    std::vector<bool> calibration_seen_;
    std::optional<double> calibration_low_;
    bool calibration_short_ = false;
    bool calibration_hold_ = false;
    bool calibration_end_ = false;

    SessionWriter writer_;
    adaptive::SessionClock session_clock_;
    AudioConfig audio_config_;
    AudioConfig configured_audio_;
    adaptive::MicrophonePanel microphone_panel_;
    std::string audio_config_snapshot_;
    std::string audio_config_error_;
    AudioRecorder audio_recorder_;
    AudioCaptureResult audio_result_;
    bool audio_attempted_ = false;
    bool audio_reconnect_event_open_ = false;
    bool audio_terminal_event_written_ = false;
    adaptive::VideoConfig video_config_;
    std::string video_config_snapshot_;
    std::string video_config_error_;
    adaptive::FfmpegRecorder ffmpeg_recorder_;
    adaptive::FfmpegRecorderResult ffmpeg_result_;
    std::unique_ptr<adaptive::VideoTranscoder> video_transcoder_;
    adaptive::VideoTranscodeStatus video_transcode_result_;
    bool video_stopped_early_ = false;
    bool cancel_pending_session_start_ = false;
    SteadyClock::time_point last_control_tick_{};
    SteadyClock::time_point last_flush_{};
    std::int64_t next_state_elapsed_us_ = 0;
    std::uint64_t control_sequence_ = 0;
    std::uint64_t state_frames_ = 0;
    std::uint64_t sampling_gaps_ = 0;
    std::uint64_t command_overflows_ = 0;
    std::uint64_t out_of_range_values_ = 0;
    std::uint64_t non_finite_values_ = 0;
    std::uint64_t read_failures_ = 0;
    std::int64_t maximum_gap_us_ = 0;
    std::int64_t maximum_callback_us_ = 0;
    std::vector<ChannelStats> channel_stats_;
    std::vector<StateChannelStats> state_channel_stats_;
    std::vector<std::string> quality_reasons_;
    std::vector<std::string> quality_warnings_;
    std::string active_event_;
    std::string active_event_instance_id_;
    std::uint64_t event_instance_counter_ = 0;
    std::uint64_t sync_marker_counter_ = 0;
    int pending_score_ = 0;
    std::string last_session_path_;

    SessionState session_state_ = SessionState::Idle;
    bool record_video_next_session_ = false;
    bool record_audio_next_session_ = false;
    adaptive::AutoCapture auto_capture_;
    bool automatic_session_start_ = false;
    XPLMDataRef flight_time_ref_ = nullptr;
    XPLMDataRef replay_ref_ = nullptr;
    double last_flight_time_s_ = -1.0;
    bool session_video_requested_ = false;
    bool video_internal_command_ = false;
    bool video_start_command_issued_ = false;
    bool video_start_during_session_ = false;
    bool video_stop_command_issued_ = false;
    XPLMCommandRef video_toggle_command_ = nullptr;
    std::filesystem::path xplane_root_;
    std::filesystem::path video_output_directory_;
    adaptive::VideoDirectorySnapshot video_baseline_;
    std::vector<adaptive::VideoFileRecord> video_candidates_;
    std::optional<adaptive::VideoFileRecord> video_candidate_;
    std::int64_t next_video_poll_elapsed_us_ = 0;
    std::int64_t video_finalize_deadline_elapsed_us_ = 0;
    std::int64_t video_start_request_elapsed_us_ = -1;
    std::int64_t video_stop_request_elapsed_us_ = -1;
    double stopped_duration_seconds_ = 0.0;
    adaptive::SessionTimestamp sampling_stopped_timestamp_{};
    bool sampling_stopped_ = false;
    std::string session_stop_reason_;
    std::string video_status_ = "not_requested";
    std::string video_error_;
    std::string video_original_filename_;
    std::string video_source_stored_filename_;
    std::uintmax_t video_source_size_bytes_ = 0;
    std::string video_stored_filename_;
    std::uintmax_t video_size_bytes_ = 0;
    std::deque<SyncMarker> sync_markers_;

    std::string status_message_;
    XPLMWindowID window_ = nullptr;
    XPLMWindowID sync_overlay_window_ = nullptr;
    XPLMMenuID menu_ = nullptr;
    bool popout_requested_ = false;
    std::vector<Button> buttons_;
    std::int64_t next_control_due_us_ = 0;
};

PluginApp* g_app = nullptr;
float flight_loop_callback(float, float, int, void*);

int command_callback(XPLMCommandRef, XPLMCommandPhase phase, void* refcon) {
    if (g_app != nullptr && refcon != nullptr) g_app->on_command(*static_cast<ResolvedControl*>(refcon), phase);
    return 1;
}

int video_command_callback(XPLMCommandRef, XPLMCommandPhase phase, void*) {
    return g_app != nullptr ? g_app->on_video_command(phase) : 1;
}

bool PluginApp::initialize() {
    try {
        char system_path[2048]{};
        XPLMGetSystemPath(system_path);
        xplane_root_ = std::filesystem::u8path(system_path);
        collector_root_ = xplane_root_ / kCollectorDirectory;
        video_output_directory_ = xplane_root_ / "Output";
        std::filesystem::create_directories(collector_root_ / "profiles");
        std::filesystem::create_directories(collector_root_ / "calibrations");
        video_toggle_command_ = XPLMFindCommand(kVideoToggleCommand);
        flight_time_ref_ = XPLMFindDataRef("sim/time/total_flight_time_sec");
        replay_ref_ = XPLMFindDataRef("sim/time/is_in_replay");
        if (video_toggle_command_ != nullptr) {
            XPLMRegisterCommandHandler(video_toggle_command_, video_command_callback, 1, nullptr);
        }
        reload_configuration();
        setup_menu();
        return true;
    } catch (const std::exception& error) {
        set_status(std::string("Initialization failed: ") + error.what());
        XPLMDebugString(("[AdaptiveCollector] " + status_message_ + "\n").c_str());
        return false;
    }
}

void PluginApp::shutdown() {
    microphone_panel_.close();
    if (session_state_ != SessionState::Idle) stop_session("plugin_stopped_before_user_stop", true);
    cancel_calibration();
    clear_bindings();
    destroy_sync_overlay();
    destroy_window();
    teardown_menu();
    if (video_toggle_command_ != nullptr) {
        XPLMUnregisterCommandHandler(video_toggle_command_, video_command_callback, 1, nullptr);
        video_toggle_command_ = nullptr;
    }
}

void PluginApp::enable() {
    if (controls_.empty() && selected_profile_ < profiles_.size()) resolve_selected_profile();
    create_window();
    create_sync_overlay();
    next_control_due_us_ = steady_us();
    if (!aircraft_.acf_filename.empty()) auto_capture_.flight_loaded(next_control_due_us_);
    XPLMRegisterFlightLoopCallback(flight_loop_callback, -1.0f, nullptr);
}

void PluginApp::disable() {
    microphone_panel_.close();
    auto_capture_.flight_unloaded();
    last_flight_time_s_ = -1.0;
    if (session_state_ != SessionState::Idle) stop_session("plugin_disabled_before_user_stop", true);
    cancel_calibration();
    XPLMUnregisterFlightLoopCallback(flight_loop_callback, nullptr);
    next_control_due_us_ = 0;
    clear_bindings();
    destroy_sync_overlay();
    destroy_window();
}

AircraftIdentity PluginApp::detect_aircraft() const {
    AircraftIdentity out;
    int xplane_version = 0;
    int xplm = 0;
    int host_id = 0;
    XPLMGetVersions(&xplane_version, &xplm, &host_id);
    (void)xplm;
    (void)host_id;
    const auto version = adaptive::decode_xplane_version(xplane_version);
    out.xplane_major = version.major;
    out.xplane_minor = version.minor;
    char filename[512]{};
    char path[2048]{};
    XPLMGetNthAircraftModel(0, filename, path);
    out.acf_filename = filename;
    std::string raw_path = path;
    char system_path[2048]{};
    XPLMGetSystemPath(system_path);
    const auto normalized_system = normalize_path(system_path);
    const auto normalized_aircraft = normalize_path(raw_path);
    if (normalized_aircraft.rfind(normalized_system, 0) == 0) {
        out.acf_relative_path = raw_path.substr(std::strlen(system_path));
    } else {
        out.acf_relative_path = raw_path;
    }
    out.icao = read_string_dataref("sim/aircraft/view/acf_ICAO");
    out.description = read_string_dataref("sim/aircraft/view/acf_descrip");
    out.fingerprint = adaptive::sha256_text(std::to_string(out.xplane_major) + "|" +
                                            normalize_path(out.acf_relative_path) + "|" + out.icao);
    return out;
}

void PluginApp::reload_configuration() {
    if (session_state_ != SessionState::Idle) {
        set_status("Stop the active session before reloading configuration.");
        return;
    }
    microphone_panel_.close();
    cancel_calibration();
    clear_bindings();
    configuration_errors_.clear();
    profiles_ = adaptive::load_profiles(collector_root_ / "profiles", &configuration_errors_);
    try {
        site_ = adaptive::load_site_config(collector_root_ / "site.json");
    } catch (const std::exception& error) {
        site_ = {};
        configuration_errors_.push_back(std::string("site.json: ") + error.what());
    }
    audio_config_ = {};
    audio_config_snapshot_ = adaptive::serialize_audio_config(audio_config_);
    audio_config_error_.clear();
    try {
        const auto audio_path = collector_root_ / "audio.json";
        if (std::filesystem::is_regular_file(audio_path)) {
            audio_config_ = adaptive::load_audio_config(audio_path);
            audio_config_snapshot_ = read_text_file(audio_path);
        }
    } catch (const std::exception& error) {
        audio_config_ = {};
        audio_config_snapshot_ = adaptive::serialize_audio_config(audio_config_);
        audio_config_error_ = error.what();
        XPLMDebugString(("[AdaptiveCollector] audio: " + audio_config_error_ + "\n").c_str());
    }
    video_config_ = {};
    video_config_snapshot_ = adaptive::serialize_video_config(video_config_);
    video_config_error_.clear();
    try {
        const auto video_path = collector_root_ / "video.json";
        if (!std::filesystem::is_regular_file(video_path)) {
            throw std::runtime_error("video.json is missing");
        }
        video_config_ = adaptive::load_video_config(video_path);
        video_config_snapshot_ = read_text_file(video_path);
    } catch (const std::exception& error) {
        video_config_ = {};
        video_config_.enabled = false;
        record_video_next_session_ = false;
        video_config_snapshot_ = adaptive::serialize_video_config(video_config_);
        video_config_error_ = error.what();
        XPLMDebugString(("[AdaptiveCollector] video: " + video_config_error_ +
                         "; video capture disabled (fail-closed)\n").c_str());
    }
    try {
        catalogs_ = adaptive::load_catalogs(collector_root_ / "training_catalog.json",
                                            collector_root_ / "event_types.json");
    } catch (const std::exception& error) {
        catalogs_ = {};
        configuration_errors_.push_back(std::string("catalog: ") + error.what());
    }
    selected_subject_ = 0;
    selected_event_ = 0;
    configured_audio_ = audio_config_;
    record_audio_next_session_ = audio_config_.enabled;
    try {
        const auto path = collector_root_ / "capture_preferences.json";
        const auto preferences = std::filesystem::is_regular_file(path)
                                     ? adaptive::CapturePreferences::parse(json::parse(read_text_file(path)), audio_config_.enabled)
                                     : adaptive::CapturePreferences{false, audio_config_.enabled, false};
        auto_capture_.set_enabled(preferences.auto_collect, steady_us(), false);
        record_video_next_session_ = preferences.record_video;
        record_audio_next_session_ = preferences.record_audio;
    } catch (const std::exception& error) {
        configuration_errors_.push_back(std::string("capture_preferences.json: ") + error.what());
    }
    audio_config_.enabled = record_audio_next_session_;
    audio_config_snapshot_ = adaptive::serialize_audio_config(audio_config_);
    aircraft_ = detect_aircraft();
    auto_select_profile();
    if (profiles_.empty()) set_status("No valid profiles were loaded.");
    else if (!configuration_errors_.empty()) set_status("Configuration loaded with errors; see Log.txt.");
    for (const auto& error : configuration_errors_) {
        XPLMDebugString(("[AdaptiveCollector] config: " + error + "\n").c_str());
    }
}

bool PluginApp::save_capture_preferences(bool auto_collect, bool record_audio, bool record_video) {
    try {
        write_json_file(collector_root_ / "capture_preferences.json",
                        adaptive::CapturePreferences{auto_collect, record_audio, record_video}.to_json());
        return true;
    } catch (const std::exception& error) {
        set_status(std::string("Could not save capture preferences: ") + error.what());
        return false;
    }
}

bool PluginApp::save_audio_endpoint(const std::string& endpoint_id, std::string* error) {
    try {
        auto config = configured_audio_;
        config.endpoint_id = endpoint_id;
        config.enabled = record_audio_next_session_;
        write_json_file(collector_root_ / "audio.json", json::parse(adaptive::serialize_audio_config(config)));
        configured_audio_ = config;
        audio_config_error_.clear();
        if (session_state_ == SessionState::Idle) {
            audio_config_ = config;
            audio_config_snapshot_ = adaptive::serialize_audio_config(config);
        }
        set_status("Microphone selection saved for the next audio recording.");
        return true;
    } catch (const std::exception& caught) {
        if (error) *error = caught.what();
        return false;
    }
}

void PluginApp::open_microphone_settings() {
    microphone_panel_.open(configured_audio_,
        [this](const std::string& endpoint, std::string* error) { return save_audio_endpoint(endpoint, error); },
        [this] { return audio_recorder_.status(); });
}

void PluginApp::auto_select_profile() {
    profile_confirmed_ = false;
    const auto matches = adaptive::matching_approved_profiles(profiles_, aircraft_);
    const auto selection = adaptive::automatic_profile_index(profiles_, aircraft_);
    if (selection.has_value()) select_profile(*selection);
    else {
        selected_profile_ = std::numeric_limits<std::size_t>::max();
        clear_bindings();
    }
    if (matches.size() == 1) {
        set_status("Unique approved Profile matched. Confirm it before formal recording.");
    } else {
        if (!selection.has_value()) {
            set_status("Generic survey Profile is missing; recording is unavailable.");
        } else if (matches.empty()) {
            set_status("No approved Profile match; Generic Survey selected.");
        } else {
            set_status("Multiple approved Profiles match; Generic Survey selected.");
        }
    }
}

void PluginApp::select_profile(std::size_t index) {
    cancel_calibration();
    if (profiles_.empty()) {
        selected_profile_ = std::numeric_limits<std::size_t>::max();
        clear_bindings();
        return;
    }
    selected_profile_ = index % profiles_.size();
    profile_confirmed_ = false;
    resolve_selected_profile();
    next_control_due_us_ = steady_us();
}

void PluginApp::clear_bindings() {
    for (const auto& control : controls_) {
        if (control->command != nullptr) {
            XPLMUnregisterCommandHandler(control->command, command_callback, 0, control.get());
        }
    }
    controls_.clear();
    states_.clear();
    unresolved_controls_.clear();
    unresolved_required_states_.clear();
    unresolved_optional_states_.clear();
}

void PluginApp::resolve_selected_profile() {
    clear_bindings();
    if (selected_profile_ >= profiles_.size()) return;
    const auto& profile = profiles_[selected_profile_];
    for (const auto& definition : profile.controls) {
        auto resolved = std::make_unique<ResolvedControl>();
        resolved->definition = &definition;
        if (definition.kind == ChannelKind::CommandPhase) {
            for (const auto& candidate : definition.sources) {
                const auto command = XPLMFindCommand(candidate.path.c_str());
                if (command != nullptr) {
                    resolved->command = command;
                    resolved->selected_path = candidate.path;
                    break;
                }
            }
            if (resolved->command == nullptr) {
                unresolved_controls_.push_back(definition.name);
                continue;
            }
        } else {
            const auto binding = resolve_dataref(definition.sources);
            if (!binding.has_value()) {
                unresolved_controls_.push_back(definition.name);
                continue;
            }
            resolved->dataref = *binding;
            resolved->selected_path = binding->selected_path;
        }
        controls_.push_back(std::move(resolved));
    }
    for (const auto& definition : profile.states) {
        const auto binding = resolve_dataref(definition.sources);
        if (!binding.has_value()) {
            (definition.required ? unresolved_required_states_ : unresolved_optional_states_).push_back(definition.name);
            states_.push_back(ResolvedState{&definition, {}});
            continue;
        }
        states_.push_back(ResolvedState{&definition, *binding});
    }
    for (const auto& control : controls_) {
        if (control->command != nullptr) {
            XPLMRegisterCommandHandler(control->command, command_callback, 0, control.get());
        }
    }
}

void PluginApp::on_command(ResolvedControl& control, XPLMCommandPhase phase) {
    if (phase == xplm_CommandBegin) control.command_tracker.observe(CommandInputPhase::Begin);
    else if (phase == xplm_CommandContinue) control.command_tracker.observe(CommandInputPhase::Continue);
    else if (phase == xplm_CommandEnd) control.command_tracker.observe(CommandInputPhase::End);
}

int PluginApp::on_video_command(XPLMCommandPhase phase) {
    const bool should_block = adaptive::should_block_external_video_toggle(
        uses_ffmpeg_video(), video_internal_command_, session_video_requested_,
        video_start_command_issued_, session_state_ != SessionState::Idle);
    if (!should_block) return 1;
    if (phase == xplm_CommandBegin) {
        write_mark({{"kind", "video_external_toggle_blocked"}, {"command", kVideoToggleCommand}});
        set_status("X-Plane video toggle blocked while this session owns recording.");
    }
    return 0;
}

bool PluginApp::invoke_video_toggle() {
    if (video_toggle_command_ == nullptr) return false;
    video_internal_command_ = true;
    XPLMCommandOnce(video_toggle_command_);
    video_internal_command_ = false;
    return true;
}

bool PluginApp::uses_ffmpeg_video() const {
    return video_config_.backend == adaptive::VideoBackend::Ffmpeg;
}

bool PluginApp::video_ready_for_sync_marker() const {
    if (!uses_ffmpeg_video()) return video_candidate_.has_value();
    const auto status = ffmpeg_recorder_.status();
    return status.running && status.startup_confirmed && !status.stop_requested;
}

void PluginApp::consume_ffmpeg_result(const adaptive::FfmpegRecorderResult& result) {
    ffmpeg_result_ = result;
    if (result.valid) {
        video_stored_filename_ = result.output_path.filename().u8string();
        video_size_bytes_ = result.file_size_bytes;
        if (video_stopped_early_) {
            video_status_ = "stopped_low_disk";
            video_error_ = "compressed video stopped early to preserve disk space";
        } else {
            video_status_ = "attached";
            video_error_.clear();
        }
        return;
    }
    video_status_ = "encoder_failed";
    video_error_ = result.error.empty() ? "FFmpeg did not produce a valid MP4 file" : result.error;
    video_stored_filename_.clear();
    video_size_bytes_ = 0;
    add_quality_warning("video_capture_invalid");
}

void PluginApp::on_aircraft_loaded() {
    if (session_state_ != SessionState::Idle) stop_session("aircraft_changed", true);
    cancel_calibration();
    aircraft_ = detect_aircraft();
    auto_select_profile();
    last_flight_time_s_ = -1.0;
    auto_capture_.flight_loaded(steady_us());
}

void PluginApp::on_aircraft_unloaded() {
    auto_capture_.flight_unloaded();
    last_flight_time_s_ = -1.0;
    if (session_state_ != SessionState::Idle) stop_session("aircraft_unloaded", true);
    cancel_calibration();
    clear_bindings();
    aircraft_ = {};
}

void PluginApp::on_airport_loaded() {
    if (session_state_ != SessionState::Idle) stop_session("flight_repositioned");
    last_flight_time_s_ = -1.0;
    auto_capture_.flight_loaded(steady_us());
}

bool PluginApp::sample_control_vector(std::vector<double>* values, int* overflows) {
    values->clear();
    values->reserve(controls_.size());
    *overflows = 0;
    for (const auto& control : controls_) {
        if (control->definition->kind == ChannelKind::CommandPhase) {
            const auto tick = control->command_tracker.consume_tick();
            values->push_back(static_cast<double>(tick.code));
            *overflows += tick.overflow_count;
        } else {
            const auto value = read_scalar(control->dataref);
            if (!value.has_value()) return false;
            values->push_back(*value);
        }
    }
    return values->size() == controls_.size();
}

bool PluginApp::sample_state_vector(std::vector<double>* values, std::vector<bool>* validity,
                                    std::vector<StateSampleStatus>* statuses,
                                    bool* required_state_invalid) {
    values->clear();
    validity->clear();
    statuses->clear();
    values->reserve(states_.size());
    validity->reserve(states_.size());
    statuses->reserve(states_.size());
    *required_state_invalid = false;
    for (std::size_t index = 0; index < states_.size(); ++index) {
        const auto& state = states_[index];
        const auto value = read_scalar(state.dataref);
        const bool is_valid = value.has_value() && std::isfinite(*value);
        values->push_back(is_valid ? *value : 0.0);
        validity->push_back(is_valid);
        if (is_valid) {
            statuses->push_back(StateSampleStatus::Valid);
            continue;
        }
        statuses->push_back(value.has_value() ? StateSampleStatus::NonFinite
                                              : StateSampleStatus::ReadFailure);
        if (state.definition->required) *required_state_invalid = true;
    }
    return values->size() == states_.size() && validity->size() == states_.size() &&
           statuses->size() == states_.size();
}

std::filesystem::path PluginApp::calibration_receipt_path() const {
    if (selected_profile_ >= profiles_.size()) return {};
    const auto station = site_.station_id + "--" + site_.hardware_profile_id;
    return collector_root_ / "calibrations" / station /
           (profiles_[selected_profile_].profile_id + "--" + profiles_[selected_profile_].sha256 + ".json");
}

bool PluginApp::calibration_receipt_valid() const {
    if (!site_.configured() || selected_profile_ >= profiles_.size()) return false;
    const auto path = calibration_receipt_path();
    if (!std::filesystem::exists(path)) return false;
    try {
        const auto receipt = json::parse(read_text_file(path));
        return receipt.value("passed", false) &&
               receipt.value("profile_id", std::string()) == profiles_[selected_profile_].profile_id &&
               receipt.value("profile_sha256", std::string()) == profiles_[selected_profile_].sha256 &&
               receipt.value("aircraft_fingerprint", std::string()) == aircraft_.fingerprint &&
               receipt.value("site_id", std::string()) == site_.site_id &&
               receipt.value("station_id", std::string()) == site_.station_id &&
               receipt.value("hardware_profile_id", std::string()) == site_.hardware_profile_id;
    } catch (...) {
        return false;
    }
}

bool PluginApp::formal_ready(std::string* reason) const {
    if (selected_profile_ >= profiles_.size()) { *reason = "no_profile_selected"; return false; }
    const auto& profile = profiles_[selected_profile_];
    if (!profile.approved()) { *reason = "profile_not_approved"; return false; }
    const auto matches = adaptive::matching_approved_profiles(profiles_, aircraft_);
    if (matches.size() != 1 || matches.front() != selected_profile_) { *reason = "profile_match_not_unique"; return false; }
    if (!profile_confirmed_) { *reason = "profile_not_confirmed"; return false; }
    if (!site_.configured()) { *reason = "site_config_not_configured"; return false; }
    if (!unresolved_controls_.empty()) { *reason = "unresolved_control_channels"; return false; }
    if (!unresolved_required_states_.empty()) { *reason = "unresolved_required_states"; return false; }
    if (controls_.size() != profile.controls.size()) { *reason = "control_vector_incomplete"; return false; }
    if (!calibration_receipt_valid()) { *reason = "calibration_required"; return false; }
    if (!audio_config_error_.empty() || !audio_config_.enabled || !audio_config_.required_in_formal) {
        *reason = "formal_audio_not_configured";
        return false;
    }
    if (audio_config_.endpoint_id.empty()) {
        *reason = "formal_audio_endpoint_not_selected";
        return false;
    }
    if (video_config_.required_in_formal && !video_config_.enabled) {
        *reason = "formal_video_disabled";
        return false;
    }
    if (catalogs_.training_subjects.empty() || selected_subject_ >= catalogs_.training_subjects.size()) {
        *reason = "training_subject_required";
        return false;
    }
    reason->clear();
    return true;
}

void PluginApp::start_calibration() {
    if (writer_.active()) { set_status("Stop recording before calibration."); return; }
    if (selected_profile_ >= profiles_.size() || controls_.empty()) { set_status("Select a resolvable Profile first."); return; }
    if (!site_.configured()) { set_status("Configure site.json before calibration."); return; }
    calibration_results_.clear();
    calibration_channel_ = 0;
    begin_calibration_channel();
}

void PluginApp::begin_calibration_channel() {
    if (calibration_channel_ >= controls_.size()) {
        calibration_stage_ = CalibrationStage::Complete;
        write_calibration_receipt();
        return;
    }
    const auto count = controls_.size();
    calibration_minima_.assign(count, std::numeric_limits<double>::infinity());
    calibration_maxima_.assign(count, -std::numeric_limits<double>::infinity());
    calibration_seen_.assign(count, false);
    calibration_low_.reset();
    calibration_short_ = false;
    calibration_hold_ = false;
    calibration_end_ = false;
    calibration_stage_started_ = SteadyClock::now();
    if (controls_[calibration_channel_]->definition->kind == ChannelKind::CommandPhase) {
        calibration_stage_ = CalibrationStage::CommandShort;
    } else {
        calibration_stage_ = CalibrationStage::Baseline;
    }
}

void PluginApp::update_calibration(const std::vector<double>& values, SteadyClock::time_point now) {
    if (calibration_stage_ == CalibrationStage::Idle || calibration_stage_ == CalibrationStage::Complete ||
        values.size() != controls_.size()) return;
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (!std::isfinite(values[index])) continue;
        calibration_seen_[index] = true;
        calibration_minima_[index] = std::min(calibration_minima_[index], values[index]);
        calibration_maxima_[index] = std::max(calibration_maxima_[index], values[index]);
    }
    if (calibration_stage_ == CalibrationStage::Baseline && now - calibration_stage_started_ >= std::chrono::seconds(2)) {
        calibration_stage_ = CalibrationStage::CaptureLow;
    }
    if (controls_[calibration_channel_]->definition->kind == ChannelKind::CommandPhase) {
        const int code = static_cast<int>(values[calibration_channel_]);
        if (code == 4) calibration_short_ = true;
        if (code == 1) calibration_short_ = true;
        if (code == 2) calibration_hold_ = true;
        if (code == 3 || code == 4) calibration_end_ = true;
    }
}

void PluginApp::advance_calibration() {
    if (calibration_stage_ == CalibrationStage::Idle || calibration_stage_ == CalibrationStage::Complete) return;
    if (calibration_channel_ >= controls_.size()) return;
    const auto& definition = *controls_[calibration_channel_]->definition;
    if (calibration_stage_ == CalibrationStage::Baseline) {
        set_status("Wait for the two-second calibration baseline.");
        return;
    }
    if (calibration_stage_ == CalibrationStage::CaptureLow) {
        const auto value = definition.kind == ChannelKind::CommandPhase
                               ? std::optional<double>{}
                               : read_scalar(controls_[calibration_channel_]->dataref);
        if (!value.has_value()) { set_status("Could not read the selected channel."); return; }
        calibration_low_ = *value;
        calibration_stage_ = CalibrationStage::CaptureHigh;
        return;
    }
    if (calibration_stage_ == CalibrationStage::CaptureHigh) {
        finish_calibration_channel();
        return;
    }
    if (calibration_stage_ == CalibrationStage::CommandShort) {
        calibration_stage_ = CalibrationStage::CommandHold;
        return;
    }
    if (calibration_stage_ == CalibrationStage::CommandHold) finish_calibration_channel();
}

void PluginApp::finish_calibration_channel() {
    const auto& definition = *controls_[calibration_channel_]->definition;
    CalibrationResult result;
    result.channel = definition.name;
    if (definition.kind == ChannelKind::CommandPhase) {
        result.short_press_observed = calibration_short_ && calibration_end_;
        result.hold_observed = calibration_hold_;
        result.end_observed = calibration_end_;
        result.passed = (!definition.calibration.require_short_press || result.short_press_observed) &&
                        (!definition.calibration.require_hold || (result.hold_observed && result.end_observed));
        result.reason = result.passed ? "ok" : "required_command_pattern_not_observed";
    } else {
        const auto high = read_scalar(controls_[calibration_channel_]->dataref);
        result.low = calibration_low_;
        result.high = high;
        if (!calibration_low_.has_value() || !high.has_value()) {
            result.reason = "channel_read_failed";
        } else {
            result.observed_span = std::abs(*high - *calibration_low_);
            const bool direction_ok = definition.calibration.expected_direction == "increasing"
                                          ? *high > *calibration_low_
                                          : *high < *calibration_low_;
            for (std::size_t index = 0; index < controls_.size(); ++index) {
                if (index == calibration_channel_ || controls_[index]->definition->kind == ChannelKind::CommandPhase ||
                    !calibration_seen_[index]) continue;
                const double span = calibration_maxima_[index] - calibration_minima_[index];
                if (span > controls_[index]->definition->calibration.crosstalk_tolerance) {
                    result.crosstalk_channels.push_back(controls_[index]->definition->name);
                }
            }
            const bool crosstalk_ok = !definition.calibration.enforce_crosstalk || result.crosstalk_channels.empty();
            result.passed = result.observed_span >= definition.calibration.minimum_span && direction_ok && crosstalk_ok;
            if (result.observed_span < definition.calibration.minimum_span) result.reason = "insufficient_span";
            else if (!direction_ok) result.reason = "direction_mismatch";
            else if (!crosstalk_ok) result.reason = "crosstalk_exceeded";
            else result.reason = "ok";
        }
    }
    calibration_results_.push_back(std::move(result));
    ++calibration_channel_;
    begin_calibration_channel();
}

void PluginApp::write_calibration_receipt() {
    if (selected_profile_ >= profiles_.size()) return;
    bool passed = unresolved_controls_.empty() && controls_.size() == profiles_[selected_profile_].controls.size();
    json results = json::array();
    for (const auto& result : calibration_results_) {
        passed = passed && result.passed;
        json item = {{"channel", result.channel}, {"passed", result.passed}, {"reason", result.reason},
                     {"observed_span", result.observed_span}, {"short_press_observed", result.short_press_observed},
                     {"hold_observed", result.hold_observed}, {"end_observed", result.end_observed},
                     {"crosstalk_channels", result.crosstalk_channels}};
        if (result.low.has_value()) item["low"] = *result.low;
        if (result.high.has_value()) item["high"] = *result.high;
        results.push_back(std::move(item));
    }
    const auto& profile = profiles_[selected_profile_];
    const json receipt = {
        {"schema_version", 1}, {"created_t_ms", epoch_ms()}, {"passed", passed},
        {"profile_id", profile.profile_id}, {"profile_sha256", profile.sha256},
        {"aircraft_fingerprint", aircraft_.fingerprint}, {"site_id", site_.site_id},
        {"station_id", site_.station_id}, {"hardware_profile_id", site_.hardware_profile_id},
        {"results", results}, {"unresolved_controls", unresolved_controls_},
    };
    try {
        write_json_file(calibration_receipt_path(), receipt);
        set_status(passed ? "Calibration PASSED." : "Calibration FAILED; review the receipt.");
    } catch (const std::exception& error) {
        set_status(std::string("Could not write calibration receipt: ") + error.what());
    }
}

void PluginApp::cancel_calibration() {
    calibration_stage_ = CalibrationStage::Idle;
    calibration_results_.clear();
    calibration_channel_ = 0;
}

std::string PluginApp::calibration_prompt() const {
    if (calibration_stage_ == CalibrationStage::Idle) return "Calibration: idle";
    if (calibration_stage_ == CalibrationStage::Complete) return "Calibration complete; see status and receipt.";
    if (calibration_channel_ >= controls_.size()) return "Calibration complete.";
    const auto& label = controls_[calibration_channel_]->definition->label;
    const auto progress = " [" + std::to_string(calibration_channel_ + 1) + "/" + std::to_string(controls_.size()) + "] ";
    if (calibration_stage_ == CalibrationStage::Baseline) return progress + label + ": keep all controls still (2 s).";
    if (calibration_stage_ == CalibrationStage::CaptureLow) return progress + label + ": set LOW/negative, then Capture.";
    if (calibration_stage_ == CalibrationStage::CaptureHigh) return progress + label + ": move full range, set HIGH/positive, then Capture.";
    if (calibration_stage_ == CalibrationStage::CommandShort) return progress + label + ": short press, release, then Continue.";
    return progress + label + ": hold at least 0.2 s, release, then Continue.";
}

json PluginApp::build_setup_snapshot() const {
    json setup = {
        {"site_id", site_.site_id},
        {"station_id", site_.station_id},
        {"hardware_profile_id", site_.hardware_profile_id},
    };
    if (!catalogs_.training_subjects.empty() && selected_subject_ < catalogs_.training_subjects.size()) {
        const auto& subject = catalogs_.training_subjects[selected_subject_];
        setup["training_subject_id"] = subject.id;
        setup["training_subject_label"] = subject.label;
        setup["task_text"] = subject.task_text;
    }
    const auto path = collector_root_ / "session_setup.json";
    if (std::filesystem::exists(path)) {
        try {
            const auto override = json::parse(read_text_file(path));
            if (override.contains("task_text_override") && override.at("task_text_override").is_string()) {
                const auto text = override.at("task_text_override").get<std::string>();
                if (!text.empty() && text.size() <= 4096) setup["task_text"] = text;
            }
            if (override.contains("context") && override.at("context").is_object()) setup["context"] = override.at("context");
        } catch (...) {
            setup["session_setup_warning"] = "session_setup.json could not be parsed";
        }
    }
    return setup;
}

json PluginApp::build_manifest() const {
    const auto& profile = profiles_[selected_profile_];
    json control_channels = json::array();
    for (std::size_t index = 0; index < controls_.size(); ++index) {
        const auto& binding = *controls_[index];
        const auto& definition = *binding.definition;
        json item = {
            {"index", index}, {"name", definition.name}, {"label", definition.label},
            {"kind", adaptive::channel_kind_name(definition.kind)}, {"selected_source", binding.selected_path},
            {"array_index", binding.dataref.array_index},
            {"raw", {{"min", definition.raw.minimum}, {"max", definition.raw.maximum},
                     {"neutral", definition.raw.neutral}, {"deadband", definition.raw.deadband}}},
            {"normalization", {{"output_min", definition.normalization.output_minimum},
                               {"output_max", definition.normalization.output_maximum},
                               {"invert", definition.normalization.invert}}},
        };
        if (definition.kind == ChannelKind::CommandPhase) {
            item["command_phase_codes"] = {{"idle", 0}, {"begin", 1}, {"held", 2}, {"end", 3}, {"once", 4}};
            item["array_index"] = nullptr;
        }
        control_channels.push_back(std::move(item));
    }
    json state_channels = json::array();
    for (std::size_t index = 0; index < states_.size(); ++index) {
        const auto& binding = states_[index];
        state_channels.push_back({
            {"index", index}, {"name", binding.definition->name}, {"label", binding.definition->label},
            {"required", binding.definition->required}, {"selected_source", binding.dataref.selected_path},
            {"array_index", binding.dataref.array_index},
        });
    }
    const json audio = {
        {"audio_schema_version", adaptive::kAudioManifestSchemaVersion},
        {"config_schema_version", audio_config_.schema_version},
        {"enabled", audio_config_.enabled},
        {"required", mode_ == CollectorMode::Formal},
        {"sample_format", "pcm_s16le"},
        {"sample_rate_hz", audio_config_.sample_rate_hz},
        {"channels", audio_config_.channels},
        {"endpoint_id", audio_config_.endpoint_id},
        {"config_snapshot_sha256", adaptive::sha256_text(audio_config_snapshot_)},
        {"timing", "sample_index+qpc_elapsed_us"},
    };
    const bool ffmpeg_backend = uses_ffmpeg_video();
    json video = {
        {"video_schema_version", ffmpeg_backend ? 2 : 3},
        {"requested", session_video_requested_},
        {"required", mode_ == CollectorMode::Formal && video_config_.required_in_formal},
        {"backend", adaptive::video_backend_name(video_config_.backend)},
        {"enabled", video_config_.enabled},
        {"command", ffmpeg_backend ? json(nullptr) : json(kVideoToggleCommand)},
        {"command_ownership", ffmpeg_backend ? "not_applicable" : "exclusive_during_session"},
        {"expected_output_directory", ffmpeg_backend ? "session_partial" : "Output"},
        {"final_filename", adaptive::kVideoFilename},
        {"config_snapshot_sha256", adaptive::sha256_text(video_config_snapshot_)},
        {"capture_target", adaptive::video_capture_target_name(video_config_.capture_target)},
        {"encoder", adaptive::video_encoder_name(video_config_.encoder)},
        {"frame_rate_hz", video_config_.frame_rate_hz},
        {"max_width_px", video_config_.max_width_px},
        {"bitrate_kbps", video_config_.bitrate_kbps},
        {"sync_marker_schema_version", 1},
        {"alignment", "visible_sync_marker_manual"},
        {"integrity", "unhashed_large_media"},
    };
    if (!ffmpeg_backend) {
        video["processing_manifest"] = adaptive::kVideoTranscodeCheckpointFilename;
        video["processing"] = "native_capture_then_transcode";
    }
    return {
        {"schema_version", adaptive::kSessionSchemaVersion},
        {"plugin", {{"name", "Co-Pilot Adaptive Data Collector"},
                    {"version", kPluginVersion}, {"build_id", adaptive::kBuildId}}},
        {"control_semantics", "profile_ordered_raw_inputs"},
        {"state_semantics", "profile_ordered_numeric_with_validity_mask"},
        {"state_validity", {{"field", "valid"}, {"scope", "per_frame_per_channel"},
                            {"true_means", "x_value_is_valid"},
                            {"false_means", "x_value_is_placeholder_and_must_be_ignored"},
                            {"invalid_placeholder", 0.0},
                            {"missing_mask", "invalid_record"}}},
        {"profile", {{"profile_schema_version", profile.schema_version}, {"profile_id", profile.profile_id},
                     {"profile_sha256", profile.sha256}, {"status", profile.status}}},
        {"sampling", {{"control_hz", profile.sampling.control_hz}, {"state_hz", profile.sampling.state_hz},
                      {"max_gap_periods", profile.sampling.max_gap_periods},
                      {"clock", "session_epoch_ms+qpc_elapsed_us"}}},
        {"audio", audio},
        {"video", video},
        {"aircraft", {{"xplane_major", aircraft_.xplane_major}, {"xplane_minor", aircraft_.xplane_minor},
                      {"acf_filename", aircraft_.acf_filename}, {"acf_relative_path", aircraft_.acf_relative_path},
                      {"icao", aircraft_.icao}, {"description", aircraft_.description},
                      {"fingerprint", aircraft_.fingerprint}}},
        {"site", {{"site_id", site_.site_id}, {"station_id", site_.station_id},
                  {"hardware_profile_id", site_.hardware_profile_id}}},
        {"control_vector_length", controls_.size()}, {"control_channels", control_channels},
        {"state_vector_length", states_.size()}, {"state_channels", state_channels},
        {"unresolved_controls", unresolved_controls_},
        {"unresolved_required_states", unresolved_required_states_},
        {"unresolved_optional_states", unresolved_optional_states_},
        {"created_t_ms", session_clock_.epoch_origin_ms()},
        {"capture", {{"automatic_start", automatic_session_start_},
                     {"auto_collect_enabled", auto_capture_.enabled()}}},
    };
}

void PluginApp::start_session(bool automatic) {
    if (session_state_ != SessionState::Idle) { set_status("A session is already active or finalizing video."); return; }
    microphone_panel_.stop_test();
    audio_config_ = configured_audio_;
    audio_config_.enabled = record_audio_next_session_;
    audio_config_snapshot_ = adaptive::serialize_audio_config(audio_config_);
    if (calibration_stage_ != CalibrationStage::Idle && calibration_stage_ != CalibrationStage::Complete) {
        set_status("Finish or cancel calibration before recording.");
        return;
    }
    if (selected_profile_ >= profiles_.size() || controls_.empty()) { set_status("No resolved Profile is available."); return; }
    if (mode_ == CollectorMode::Formal) {
        std::string reason;
        if (!formal_ready(&reason)) { set_status("Formal session blocked: " + reason); return; }
    }
    for (const auto& control : controls_) control->command_tracker.reset();
    control_sequence_ = 0;
    state_frames_ = 0;
    sampling_gaps_ = 0;
    command_overflows_ = 0;
    out_of_range_values_ = 0;
    non_finite_values_ = 0;
    read_failures_ = 0;
    maximum_gap_us_ = 0;
    maximum_callback_us_ = 0;
    channel_stats_.assign(controls_.size(), {});
    state_channel_stats_.assign(states_.size(), {});
    quality_reasons_.clear();
    quality_warnings_.clear();
    active_event_.clear();
    active_event_instance_id_.clear();
    event_instance_counter_ = 0;
    sync_marker_counter_ = 0;
    sync_markers_.clear();
    pending_score_ = 0;
    audio_result_ = {};
    audio_attempted_ = false;
    audio_reconnect_event_open_ = false;
    audio_terminal_event_written_ = false;
    ffmpeg_result_ = {};
    video_transcoder_.reset();
    video_transcode_result_ = {};
    video_stopped_early_ = false;
    cancel_pending_session_start_ = false;
    session_video_requested_ = record_video_next_session_;
    automatic_session_start_ = automatic;
    video_start_command_issued_ = false;
    video_start_during_session_ = false;
    video_stop_command_issued_ = false;
    video_baseline_ = {};
    video_candidates_.clear();
    video_candidate_.reset();
    next_video_poll_elapsed_us_ = 0;
    video_finalize_deadline_elapsed_us_ = 0;
    video_start_request_elapsed_us_ = -1;
    video_stop_request_elapsed_us_ = -1;
    stopped_duration_seconds_ = 0.0;
    sampling_stopped_timestamp_ = {};
    sampling_stopped_ = false;
    session_stop_reason_.clear();
    video_status_ = session_video_requested_ ? "awaiting_start" : "not_requested";
    video_error_.clear();
    video_original_filename_.clear();
    video_source_stored_filename_.clear();
    video_source_size_bytes_ = 0;
    video_stored_filename_.clear();
    video_size_bytes_ = 0;
    try {
        const std::string calibration_snapshot = mode_ == CollectorMode::Formal
                                                     ? read_text_file(calibration_receipt_path())
                                                     : "{\"not_required_for_survey\":true}\n";
        session_clock_.start();
        auto manifest = build_manifest();
        manifest["calibration"] = {
            {"required", mode_ == CollectorMode::Formal},
            {"snapshot_sha256", adaptive::sha256_text(calibration_snapshot)},
        };
        writer_.start(SessionStartRequest{collector_root_, mode_name(mode_), std::move(manifest),
                                          profiles_[selected_profile_].source_text, calibration_snapshot,
                                          build_setup_snapshot(), audio_config_snapshot_,
                                          video_config_snapshot_});
        if (session_video_requested_) {
            if (!video_config_.enabled) {
                if (!begin_recording()) return;
                const auto video_requested = session_clock_.now();
                video_start_request_elapsed_us_ = video_requested.elapsed_us;
                write_mark_at({{"kind", "video_start_requested"},
                               {"backend", adaptive::video_backend_name(video_config_.backend)},
                               {"command", nullptr}}, video_requested);
                video_status_ = "disabled_by_config";
                video_error_ = video_config_error_.empty()
                                   ? "video capture is disabled by video.json"
                                   : "video capture disabled because video.json is missing or invalid: " +
                                         video_config_error_;
                add_quality_warning("video_capture_invalid");
            } else if (uses_ffmpeg_video()) {
                std::string start_error;
                const auto target_window = video_config_.capture_target == adaptive::VideoCaptureTarget::XPlaneWindow
                                               ? find_xplane_capture_window()
                                               : 0;
                if (ffmpeg_recorder_.start(video_config_, collector_root_, writer_.partial_directory(),
                                           target_window, &start_error)) {
                    video_start_command_issued_ = true;
                    video_status_ = "encoder_starting";
                    video_original_filename_ = adaptive::kVideoPartialFilename;
                    session_state_ = SessionState::StartingVideo;
                    next_video_poll_elapsed_us_ = 0;
                    set_status("Starting compressed MP4 capture; telemetry sampling has not started yet.");
                    return;
                } else {
                    ffmpeg_result_ = ffmpeg_recorder_.terminate_now(
                        start_error.empty() ? "FFmpeg could not be started" : start_error);
                    if (!begin_recording()) return;
                    const auto video_requested = session_clock_.now();
                    video_start_request_elapsed_us_ = video_requested.elapsed_us;
                    write_mark_at({{"kind", "video_start_requested"}, {"backend", "ffmpeg"},
                                   {"command", nullptr}}, video_requested);
                    video_status_ = "encoder_start_failed";
                    video_error_ = start_error.empty() ? ffmpeg_result_.error : start_error;
                    add_quality_warning("video_capture_invalid");
                }
            } else {
                if (!begin_recording()) return;
                const auto video_requested = session_clock_.now();
                video_start_request_elapsed_us_ = video_requested.elapsed_us;
                write_mark_at({{"kind", "video_start_requested"}, {"backend", "xplane_avi"},
                               {"command", kVideoToggleCommand}}, video_requested);
                video_baseline_ = adaptive::snapshot_video_directory(video_output_directory_);
                if (!video_baseline_.warnings.empty()) add_quality_warning("video_output_scan_warning");
                if (invoke_video_toggle()) {
                    video_start_command_issued_ = true;
                    video_status_ = "start_command_issued";
                    enqueue_sync_marker("session_start", {}, video_requested);
                } else {
                    video_status_ = "command_unavailable";
                    video_error_ = "X-Plane video record toggle command was not found";
                    add_quality_warning("video_capture_invalid");
                }
            }
        } else if (!begin_recording()) {
            return;
        }
        if (session_video_requested_ && video_start_command_issued_) {
            set_status("Recording " + mode_name(mode_) + " session with " +
                       std::string(uses_ffmpeg_video() ? "compressed MP4 video." : "legacy X-Plane AVI video."));
        } else if (session_video_requested_) {
            set_status("Recording session, but video could not be started.");
        } else {
            set_status("Recording " + mode_name(mode_) + " session.");
        }
    } catch (const std::exception& error) {
        if (ffmpeg_recorder_.status().running) {
            ffmpeg_result_ = ffmpeg_recorder_.terminate_now("session start failed");
        }
        if (audio_attempted_) audio_result_ = audio_recorder_.stop();
        if (writer_.active()) writer_.abort(std::string("session_start_exception: ") + error.what());
        session_state_ = SessionState::Idle;
        session_video_requested_ = false;
        sync_markers_.clear();
        update_sync_overlay_visibility();
        set_status(std::string("Could not start session: ") + error.what());
    }
}

void PluginApp::start_video_during_session() {
    if (session_state_ != SessionState::Recording || !writer_.active()) return;
    if (video_start_command_issued_) {
        set_status("Video has already been started; it ends with Stop Session.");
        return;
    }
    if (!video_config_error_.empty() || !video_config_.enabled) {
        set_status("Video unavailable: check video.json. Telemetry recording continues.");
        return;
    }
    try {
        // Preserve the original session identity and clock; only its video declaration changes.
        const auto manifest_path = writer_.partial_directory() / "manifest.json";
        auto manifest = json::parse(read_text_file(manifest_path));
        manifest.at("video")["requested"] = true;
        write_json_file(manifest_path, manifest);
        session_video_requested_ = true;
        video_error_.clear();
        next_video_poll_elapsed_us_ = 0;
        if (!uses_ffmpeg_video()) {
            video_baseline_ = adaptive::snapshot_video_directory(video_output_directory_);
            if (!video_baseline_.warnings.empty()) add_quality_warning("video_output_scan_warning");
        }
        const auto target_window = uses_ffmpeg_video() &&
                                   video_config_.capture_target == adaptive::VideoCaptureTarget::XPlaneWindow
                                       ? find_xplane_capture_window() : 0;
        const auto requested = session_clock_.now();
        video_start_request_elapsed_us_ = requested.elapsed_us;
        write_mark_at({{"kind", "video_start_requested"},
                       {"backend", adaptive::video_backend_name(video_config_.backend)},
                       {"command", uses_ffmpeg_video() ? json(nullptr) : json(kVideoToggleCommand)},
                       {"during_session", true}}, requested);
        if (uses_ffmpeg_video()) {
            std::string error;
            if (ffmpeg_recorder_.start(video_config_, collector_root_, writer_.partial_directory(),
                                       target_window, &error)) {
                video_start_command_issued_ = true;
                video_start_during_session_ = true;
                video_status_ = "encoder_starting";
                video_original_filename_ = adaptive::kVideoPartialFilename;
                set_status("Starting video. Telemetry and the session clock continue unchanged.");
            } else {
                ffmpeg_result_ = ffmpeg_recorder_.terminate_now(error.empty() ? "FFmpeg could not be started" : error);
                video_status_ = "encoder_start_failed";
                video_error_ = error.empty() ? ffmpeg_result_.error : error;
                add_quality_warning("video_capture_invalid");
                write_mark({{"kind", "video_start_failed"}, {"error", video_error_}});
                set_status("Video could not start. Telemetry recording continues.");
            }
        } else if (invoke_video_toggle()) {
            video_start_command_issued_ = true;
            video_status_ = "start_command_issued";
            enqueue_sync_marker("video_start", {}, requested);
            set_status("Video recording started; its session timestamp was saved.");
        } else {
            video_status_ = "command_unavailable";
            video_error_ = "X-Plane video record toggle command was not found";
            add_quality_warning("video_capture_invalid");
            write_mark({{"kind", "video_start_failed"}, {"error", video_error_}});
            set_status("Video could not start. Telemetry recording continues.");
        }
        write_video_manifest();
        (void)writer_.flush();
    } catch (const std::exception& error) {
        video_error_ = error.what();
        add_quality_warning("video_capture_invalid");
        set_status(std::string("Video startup error; telemetry continues: ") + error.what());
    }
}

void PluginApp::start_audio_during_session() {
    if (session_state_ != SessionState::Recording || !writer_.active()) return;
    if (audio_attempted_) {
        set_status("Audio has already been started; it ends with Stop Session.");
        return;
    }
    microphone_panel_.stop_test();
    try {
        audio_config_ = configured_audio_;
        audio_config_.enabled = true;
        audio_config_snapshot_ = adaptive::serialize_audio_config(audio_config_);
        const auto requested = session_clock_.now();
        const auto manifest_path = writer_.partial_directory() / "manifest.json";
        auto manifest = json::parse(read_text_file(manifest_path));
        auto& audio = manifest.at("audio");
        audio["enabled"] = true;
        audio["endpoint_id"] = audio_config_.endpoint_id;
        audio["config_snapshot_sha256"] = adaptive::sha256_text(audio_config_snapshot_);
        audio["start_request_elapsed_us"] = requested.elapsed_us;
        write_json_file(writer_.partial_directory() / "audio_config_snapshot.json",
                        json::parse(audio_config_snapshot_));
        write_json_file(manifest_path, manifest);
        write_mark_at({{"kind", "audio_start_requested"}, {"endpoint_id", audio_config_.endpoint_id}}, requested);
        audio_attempted_ = true;
        quality_warnings_.erase(std::remove(quality_warnings_.begin(), quality_warnings_.end(), "audio_not_recorded"),
                                quality_warnings_.end());
        std::string audio_error;
        if (!audio_recorder_.start(audio_config_, writer_.partial_directory(), session_clock_, &audio_error)) {
            audio_result_ = audio_recorder_.stop();
            if (audio_result_.error.empty()) audio_result_.error = audio_error;
            add_quality_warning("audio_start_failed");
            write_mark({{"kind", "audio_start_failed"}, {"error", audio_result_.error}});
            set_status("Audio could not start: " + audio_result_.error + ". Telemetry continues.");
        } else {
            write_mark({{"kind", "audio_start_confirmed"}, {"endpoint_id", audio_recorder_.status().endpoint_id}});
            set_status("Audio recording started; its session timestamp was saved.");
        }
        (void)writer_.flush();
    } catch (const std::exception& error) {
        add_quality_warning("audio_start_failed");
        set_status(std::string("Audio startup error; telemetry continues: ") + error.what());
    }
}

bool PluginApp::begin_recording() {
    if (!writer_.active()) return false;
    const auto now = SteadyClock::now();
    last_control_tick_ = now;
    last_flush_ = now;
    next_state_elapsed_us_ = 0;
    next_control_due_us_ = steady_us();
    session_state_ = SessionState::Recording;
    write_mark_at({{"kind", "session_start"}, {"automatic", automatic_session_start_}}, session_clock_.now());
    if (audio_config_.enabled) start_audio_during_session();
    else add_quality_warning("audio_not_recorded");
    return true;
}

void PluginApp::abort_pending_session_start(const std::string& reason) {
    if (writer_.active()) writer_.abort(reason);
    session_state_ = SessionState::Idle;
    session_video_requested_ = false;
    cancel_pending_session_start_ = false;
    sync_markers_.clear();
    update_sync_overlay_visibility();
    set_status("Session start cancelled before telemetry sampling began.");
}

void PluginApp::add_quality_reason(const std::string& reason) {
    if (std::find(quality_reasons_.begin(), quality_reasons_.end(), reason) == quality_reasons_.end()) {
        quality_reasons_.push_back(reason);
    }
}

void PluginApp::add_quality_warning(const std::string& warning) {
    if (std::find(quality_warnings_.begin(), quality_warnings_.end(), warning) == quality_warnings_.end()) {
        quality_warnings_.push_back(warning);
    }
}

json PluginApp::build_summary(const std::vector<std::string>& reasons, double duration_seconds) const {
    json stats = json::array();
    for (std::size_t index = 0; index < channel_stats_.size(); ++index) {
        const auto& observed = channel_stats_[index];
        json item = {{"index", index}, {"name", controls_[index]->definition->name},
                     {"seen", observed.seen}, {"changes", observed.changes}};
        if (observed.seen) {
            item["min"] = observed.minimum;
            item["max"] = observed.maximum;
        }
        stats.push_back(std::move(item));
    }
    json state_stats = json::array();
    json invalid_state_channels = json::array();
    std::uint64_t state_valid_values = 0;
    std::uint64_t state_invalid_values = 0;
    for (std::size_t index = 0; index < state_channel_stats_.size(); ++index) {
        const auto& observed = state_channel_stats_[index];
        state_valid_values += observed.valid_samples;
        state_invalid_values += observed.invalid_samples;
        json item = {
            {"index", index},
            {"name", states_[index].definition->name},
            {"required", states_[index].definition->required},
            {"valid_samples", observed.valid_samples},
            {"invalid_samples", observed.invalid_samples},
            {"read_failures", observed.read_failures},
            {"non_finite_values", observed.non_finite_values},
            {"changes", observed.values.changes},
        };
        const auto total = observed.valid_samples + observed.invalid_samples;
        item["valid_fraction"] = total == 0 ? 0.0 :
            static_cast<double>(observed.valid_samples) / static_cast<double>(total);
        if (observed.values.seen) {
            item["min"] = observed.values.minimum;
            item["max"] = observed.values.maximum;
        }
        if (observed.invalid_samples > 0) invalid_state_channels.push_back(states_[index].definition->name);
        state_stats.push_back(std::move(item));
    }
    const bool valid = reasons.empty() && !writer_.failed();
    const std::set<std::string> telemetry_failure_reasons = {
        "writer_failed", "excessive_sampling_gaps", "no_control_frames", "no_state_frames",
        "control_read_failure", "control_value_out_of_range", "command_phase_overflow",
        "non_finite_control_value", "required_state_invalid", "state_sample_internal_error",
    };
    const bool telemetry_usable =
        !writer_.failed() && control_sequence_ > 0 && (states_.empty() || state_frames_ > 0) &&
        std::none_of(reasons.begin(), reasons.end(), [&](const std::string& reason) {
            return telemetry_failure_reasons.find(reason) != telemetry_failure_reasons.end();
        });
    const bool audio_usable =
        audio_config_.enabled && audio_result_.valid && audio_result_.header_finalized &&
        audio_result_.coverage_ratio >= kMinimumUsableAudioCoverage;
    const bool video_usable = session_video_requested_ && video_status_ == "attached";
    const bool multimodal_usable = telemetry_usable && audio_usable && video_usable;
    const auto gap_assessment = adaptive::assess_sampling_gaps(
        sampling_gaps_, control_sequence_, maximum_gap_us_, kMaximumToleratedSingleGapUs,
        kMaximumToleratedGapFraction, kMinimumExcessiveGapCount);
    const json audio = {
        {"enabled", audio_config_.enabled},
        {"sample_rate_hz", audio_config_.sample_rate_hz},
        {"channels", audio_config_.channels},
        {"attempted", audio_attempted_ || audio_result_.attempted},
        {"capture_valid", audio_result_.valid},
        {"failed", audio_result_.failed},
        {"requested_endpoint_id", audio_result_.requested_endpoint_id},
        {"actual_endpoint_id", audio_result_.actual_endpoint_id},
        {"endpoint_id", audio_result_.endpoint_id},
        {"endpoint_name", audio_result_.endpoint_name},
        {"frames", audio_result_.frames},
        {"captured_frames", audio_result_.captured_frames},
        {"gap_frames", audio_result_.gap_frames},
        {"requested_duration_us", audio_result_.requested_duration_us},
        {"actual_duration_us", audio_result_.actual_duration_us},
        {"coverage_ratio", audio_result_.coverage_ratio},
        {"header_finalized", audio_result_.header_finalized},
        {"first_elapsed_us", audio_result_.first_elapsed_us},
        {"last_elapsed_us", audio_result_.last_elapsed_us},
        {"discontinuities", audio_result_.discontinuities},
        {"startup_discontinuities_ignored", audio_result_.startup_discontinuities_ignored},
        {"timestamp_errors", audio_result_.timestamp_errors},
        {"silent_packets", audio_result_.silent_packets},
        {"peak_level", audio_result_.peak_level},
        {"signal_detected", adaptive::audio_signal_detected(audio_result_.peak_level)},
        {"overall_rms", audio_result_.overall_rms},
        {"activity_window_count", audio_result_.activity_window_count},
        {"active_window_count", audio_result_.active_window_count},
        {"active_duration_ms", audio_result_.active_duration_ms},
        {"active_fraction", audio_result_.active_fraction},
        {"sustained_audio_activity_detected", audio_result_.speech_activity_detected},
        {"speech_activity_detected", audio_result_.speech_activity_detected},
        {"reconnect_attempts", audio_result_.reconnect_attempts},
        {"reconnect_successes", audio_result_.reconnect_successes},
        {"reconnect_failures", audio_result_.reconnect_failures},
        {"reconnect_gap_count", audio_result_.reconnect_gap_count},
        {"reconnect_gap_duration_us", audio_result_.reconnect_gap_duration_us},
        {"last_reconnect_error", audio_result_.last_reconnect_error},
        {"terminal_error", audio_result_.terminal_error},
        {"error", audio_result_.error},
    };
    json video = {
        {"requested", session_video_requested_},
        {"capture_valid", video_status_ == "attached"},
        {"status", video_status_},
        {"backend", adaptive::video_backend_name(video_config_.backend)},
        {"stored_filename", video_stored_filename_},
        {"file_size_bytes", video_size_bytes_},
        {"nominal_bytes_per_hour", adaptive::estimated_video_bytes(video_config_, 3'600)},
        {"error", video_error_},
    };
    if (!uses_ffmpeg_video()) {
        video["processing_status"] = video_transcode_result_.attempted
                                         ? adaptive::video_transcode_phase_name(
                                               video_transcode_result_.phase)
                                         : "not_started";
        video["content_validation"] = {
            {"performed", video_transcode_result_.attempted && video_transcode_result_.finished &&
                               !video_transcode_result_.failed},
            {"source_duration_us", video_transcode_result_.source_duration_us},
            {"output_duration_us", video_transcode_result_.output_duration_us},
            {"duration_us", video_transcode_result_.duration_us},
            {"black_duration_us", video_transcode_result_.black_duration_us},
            {"nonblack", video_transcode_result_.attempted && video_transcode_result_.finished &&
                              !video_transcode_result_.failed},
        };
    }
    return {
        {"schema_version", 2}, {"complete", true}, {"collection_valid", valid},
        {"automatic_start", automatic_session_start_},
        {"stop_reason", session_stop_reason_.empty() ? "manual_stop" : session_stop_reason_},
        {"normal_stop", adaptive::normal_session_stop(session_stop_reason_)},
        {"telemetry_usable", telemetry_usable}, {"audio_usable", audio_usable},
        {"video_usable", video_usable}, {"multimodal_usable", multimodal_usable},
        {"formal_training_candidate", mode_ == CollectorMode::Formal && valid},
        {"quality_reasons", reasons}, {"quality_warnings", quality_warnings_}, {"duration_s", duration_seconds},
        {"control_frames", control_sequence_}, {"state_frames", state_frames_},
        {"sampling_gaps", sampling_gaps_}, {"maximum_gap_us", maximum_gap_us_},
        {"sampling_gap_fraction", gap_assessment.fraction},
        {"command_overflows", command_overflows_}, {"out_of_range_values", out_of_range_values_},
        {"non_finite_values", non_finite_values_}, {"read_failures", read_failures_},
        {"maximum_callback_us", maximum_callback_us_}, {"channel_stats", stats},
        {"state_valid_values", state_valid_values}, {"state_invalid_values", state_invalid_values},
        {"invalid_state_channels", invalid_state_channels}, {"state_channel_stats", state_stats},
        {"audio", audio},
        {"video", video},
    };
}

void PluginApp::stop_session(const std::string& forced_reason, bool immediate) {
    if (session_state_ == SessionState::Idle || !writer_.active()) {
        set_status("No active session.");
        return;
    }
    if (session_state_ == SessionState::StartingVideo) {
        cancel_pending_session_start_ = true;
        session_stop_reason_ = forced_reason;
        session_state_ = SessionState::FinalizingVideo;
        video_stop_command_issued_ = true;
        video_status_ = "encoder_stopping_before_session_start";
        if (immediate) {
            ffmpeg_result_ = ffmpeg_recorder_.terminate_now(
                forced_reason.empty() ? "session cancelled during video startup" : forced_reason);
            abort_pending_session_start("session_cancelled_during_video_startup");
        } else {
            std::string stop_error;
            if (!ffmpeg_recorder_.request_stop(&stop_error)) {
                ffmpeg_result_ = ffmpeg_recorder_.terminate_now(stop_error);
                abort_pending_session_start("video_stop_request_failed_during_startup: " + stop_error);
                return;
            }
            set_status("Cancelling video startup; the collector remains responsive.");
        }
        return;
    }
    if (session_state_ == SessionState::FinalizingVideo) {
        if (immediate && uses_ffmpeg_video()) {
            consume_ffmpeg_result(ffmpeg_recorder_.terminate_now(
                forced_reason.empty() ? "plugin lifecycle ended during video finalization" : forced_reason));
            if (cancel_pending_session_start_) abort_pending_session_start("session_cancelled_during_video_startup");
            else finish_session();
        } else if (immediate) {
            poll_video_capture(true);
        } else {
            set_status("The session is already finalizing video.");
        }
        return;
    }
    if (!active_event_.empty()) {
        end_event(true);
        add_quality_warning("open_instructor_event_closed_implicitly");
    }
    if (!adaptive::normal_session_stop(forced_reason)) add_quality_reason(forced_reason);
    finish_sync_markers("session_stopped");
    const auto stopped = session_clock_.now();
    sampling_stopped_timestamp_ = stopped;
    sampling_stopped_ = true;
    session_stop_reason_ = forced_reason;
    stopped_duration_seconds_ = static_cast<double>(stopped.elapsed_us) / 1'000'000.0;
    if (sampling_gaps_ > 0) {
        const auto gap_assessment = adaptive::assess_sampling_gaps(
            sampling_gaps_, control_sequence_, maximum_gap_us_, kMaximumToleratedSingleGapUs,
            kMaximumToleratedGapFraction, kMinimumExcessiveGapCount);
        if (gap_assessment.excessive) {
            add_quality_reason("excessive_sampling_gaps");
        } else {
            add_quality_warning("isolated_sampling_gap");
        }
    }
    if (mode_ == CollectorMode::Formal && stopped_duration_seconds_ < kMinimumFormalDurationSeconds) {
        add_quality_reason("formal_session_too_short");
    }
    if (control_sequence_ == 0) add_quality_reason("no_control_frames");
    if (!states_.empty() && state_frames_ == 0) add_quality_reason("no_state_frames");
    write_mark_at({{"kind", "sampling_end"}, {"forced_reason", forced_reason},
                   {"duration_s", stopped_duration_seconds_}}, stopped);
    if (audio_attempted_) {
        write_mark({{"kind", "audio_stop_requested"}});
        audio_result_ = audio_recorder_.stop();
    }
    if (audio_config_.enabled && (!audio_attempted_ || !audio_result_.valid)) {
        if (mode_ == CollectorMode::Formal) add_quality_reason("audio_capture_invalid");
        else add_quality_warning("audio_capture_invalid");
    }
    if (audio_result_.valid && !adaptive::audio_signal_detected(audio_result_.peak_level)) {
        add_quality_warning("audio_no_signal_detected");
    }
    if (audio_result_.valid && !audio_result_.speech_activity_detected) {
        if (mode_ == CollectorMode::Formal && audio_config_.required_in_formal) {
            add_quality_reason("audio_sustained_activity_missing");
        } else {
            add_quality_warning("audio_sustained_activity_missing");
        }
    }
    session_state_ = SessionState::FinalizingVideo;
    if (!session_video_requested_ || !video_start_command_issued_) {
        finish_session();
        return;
    }

    if (uses_ffmpeg_video()) {
        const auto video_stop_requested = session_clock_.now();
        video_stop_request_elapsed_us_ = video_stop_requested.elapsed_us;
        write_mark_at({{"kind", "video_stop_requested"}, {"backend", "ffmpeg"}, {"command", nullptr}},
                      video_stop_requested);
        video_stop_command_issued_ = true;
        video_status_ = "encoder_stopping";
        if (immediate) {
            consume_ffmpeg_result(ffmpeg_recorder_.terminate_now(
                forced_reason.empty() ? "video recording terminated immediately" : forced_reason));
            finish_session();
            return;
        }
        std::string stop_error;
        if (!ffmpeg_recorder_.request_stop(&stop_error)) {
            consume_ffmpeg_result(ffmpeg_recorder_.terminate_now(stop_error));
            finish_session();
            return;
        }
        set_status("Finalizing compressed MP4; the collector remains responsive.");
        return;
    }

    refresh_video_candidate();
    const auto video_stop_requested = session_clock_.now();
    video_stop_request_elapsed_us_ = video_stop_requested.elapsed_us;
    write_mark_at({{"kind", "video_stop_requested"}, {"command", kVideoToggleCommand}}, video_stop_requested);
    if (invoke_video_toggle()) {
        video_stop_command_issued_ = true;
        video_status_ = "stop_command_issued";
    } else {
        video_status_ = "stop_command_failed";
        video_error_ = "X-Plane video record toggle command was unavailable at stop";
    }
    video_finalize_deadline_elapsed_us_ = video_stop_requested.elapsed_us + kVideoFinalizeTimeoutUs;
    next_video_poll_elapsed_us_ = 0;
    set_status("Finalizing X-Plane video; the collector remains responsive.");
    poll_video_capture(immediate);
}

void PluginApp::refresh_video_candidate() {
    if (!session_video_requested_) return;
    const auto current = adaptive::snapshot_video_directory(video_output_directory_);
    if (!current.warnings.empty() && video_error_.empty()) video_error_ = current.warnings.front();
    video_candidates_ = adaptive::new_video_candidates(video_baseline_, current);
    video_candidate_.reset();
    if (video_candidates_.size() == 1 && !video_candidates_.front().container_extension.empty()) {
        video_candidate_ = video_candidates_.front();
        video_original_filename_ = video_candidate_->path.filename().u8string();
        if (session_state_ == SessionState::Recording) video_status_ = "recording_confirmed";
    } else if (video_candidates_.size() > 1 && session_state_ == SessionState::Recording) {
        video_status_ = "ambiguous_candidates";
    }
    update_sync_overlay_visibility();
}

void PluginApp::write_video_manifest() {
    json candidates = json::array();
    for (const auto& candidate : video_candidates_) {
        json item = {
            {"filename", candidate.path.filename().u8string()},
            {"file_size_bytes", candidate.size_bytes},
            {"container", candidate.container_extension},
            {"file_identity_available", candidate.identity.valid},
        };
        item["volume_serial"] = candidate.identity.valid ? json(candidate.identity.volume_serial) : json(nullptr);
        item["file_index"] = candidate.identity.valid ? json(candidate.identity.file_index) : json(nullptr);
        candidates.push_back(std::move(item));
    }
    std::string stored_container;
    if (!video_stored_filename_.empty()) {
        stored_container = std::filesystem::u8path(video_stored_filename_).extension().u8string();
        if (!stored_container.empty() && stored_container.front() == '.') {
            stored_container.erase(stored_container.begin());
        }
        std::transform(stored_container.begin(), stored_container.end(), stored_container.begin(),
                       [](unsigned char character) {
                           return static_cast<char>(std::tolower(character));
                       });
    }
    const bool content_valid = video_status_ == "attached";
    const bool native_source_captured = !video_source_stored_filename_.empty();
    const bool processing_checkpoint_exists =
        std::filesystem::is_regular_file(writer_.partial_directory() /
                                         adaptive::kVideoTranscodeCheckpointFilename);
    const bool processing_resumable =
        session_video_requested_ && !uses_ffmpeg_video() && native_source_captured &&
        !content_valid &&
        (!processing_checkpoint_exists ||
         (!video_transcode_result_.failed &&
          video_transcode_result_.phase != adaptive::VideoTranscodePhase::Completed));
    const auto processing_status = video_transcode_result_.attempted
                                       ? adaptive::video_transcode_phase_name(video_transcode_result_.phase)
                                       : "not_started";
    json manifest = {
        {"schema_version", uses_ffmpeg_video() ? 2 : 3},
        {"requested", session_video_requested_},
        {"required", mode_ == CollectorMode::Formal && video_config_.required_in_formal},
        {"capture_valid", video_status_ == "attached"},
        {"status", video_status_},
        {"error", video_error_},
        {"backend", adaptive::video_backend_name(video_config_.backend)},
        {"command", uses_ffmpeg_video() ? json(nullptr) : json(kVideoToggleCommand)},
        {"start_command_issued", video_start_command_issued_},
        {"stop_command_issued", video_stop_command_issued_},
        {"output_baseline_file_count", video_baseline_.files.size()},
        {"original_filename", video_original_filename_},
        {"stored_filename", video_stored_filename_},
        {"container", stored_container},
        {"file_size_bytes", video_size_bytes_},
        {"config_snapshot_sha256", adaptive::sha256_text(video_config_snapshot_)},
        {"capture_target", adaptive::video_capture_target_name(video_config_.capture_target)},
        {"encoder", adaptive::video_encoder_name(video_config_.encoder)},
        {"frame_rate_hz", video_config_.frame_rate_hz},
        {"max_width_px", video_config_.max_width_px},
        {"bitrate_kbps", video_config_.bitrate_kbps},
        {"nominal_bytes_per_hour", adaptive::estimated_video_bytes(video_config_, 3'600)},
        {"start_request_elapsed_us", video_start_request_elapsed_us_},
        {"stop_request_elapsed_us", video_stop_request_elapsed_us_},
        {"candidate_count", video_candidates_.size()},
        {"candidates", candidates},
        {"timeout_us", kVideoFinalizeTimeoutUs},
        {"source_preserved_on_failure", !content_valid && native_source_captured},
        {"alignment", {{"method", "visible_sync_marker_manual"}, {"automatic", false},
                       {"timestamp_semantics", "qpc_elapsed_us_at_draw_attempt"}}},
        {"integrity", {{"method", "runtime_size_only"}, {"sha256", nullptr},
                       {"reason", "large_media_not_hashed_in_simulator"}}},
    };
    if (uses_ffmpeg_video()) {
        manifest["encoder_process_id"] = ffmpeg_result_.process_id;
        manifest["encoder_exit_code"] = ffmpeg_result_.exit_code.has_value()
                                              ? json(*ffmpeg_result_.exit_code) : json(nullptr);
        manifest["stop_signal_sent"] = ffmpeg_result_.stop_signal_sent;
        manifest["graceful_stop"] = ffmpeg_result_.graceful_stop;
        manifest["forced_termination"] = ffmpeg_result_.forced_termination;
    } else {
        manifest["source_capture_valid"] = native_source_captured;
        manifest["content_valid"] = content_valid;
        manifest["source"] = {
            {"original_filename", video_original_filename_},
            {"stored_filename", video_source_stored_filename_},
            {"container", video_candidate_.has_value()
                              ? video_candidate_->container_extension : std::string()},
            {"file_size_bytes", video_source_size_bytes_},
            {"preserved", !video_source_stored_filename_.empty() &&
                              std::filesystem::is_regular_file(
                                  writer_.partial_directory() /
                                  video_source_stored_filename_)},
        };
        manifest["processing"] = {
            {"status", processing_status},
            {"manifest", adaptive::kVideoTranscodeCheckpointFilename},
            {"resumable", processing_resumable},
            {"output_filename", adaptive::kVideoTranscodeFinalFilename},
        };
        manifest["content_validation"] = {
            {"performed", video_transcode_result_.attempted &&
                              video_transcode_result_.finished &&
                              !video_transcode_result_.failed},
            {"source_duration_us", video_transcode_result_.source_duration_us},
            {"output_duration_us", video_transcode_result_.output_duration_us},
            {"duration_us", video_transcode_result_.duration_us},
            {"black_duration_us", video_transcode_result_.black_duration_us},
            {"nonblack", video_transcode_result_.attempted &&
                             video_transcode_result_.finished &&
                             !video_transcode_result_.failed},
        };
    }
    write_json_file(writer_.partial_directory() / "video_manifest.json", manifest);
}

void PluginApp::finish_session() {
    if (!writer_.active()) {
        session_state_ = SessionState::Idle;
        return;
    }
    finish_sync_markers("session_finalized");
    if (video_status_ != "attached" && (session_video_requested_ ||
        (mode_ == CollectorMode::Formal && video_config_.required_in_formal))) {
        if (mode_ == CollectorMode::Formal && video_config_.required_in_formal) {
            add_quality_reason("video_capture_invalid");
        } else {
            add_quality_warning("video_capture_invalid");
        }
    }
    if (writer_.failed()) add_quality_reason("writer_failed");
    try {
        write_video_manifest();
        const auto finalized = session_clock_.now();
        json session_end = {
            {"kind", "session_end"},
            {"forced_reason", session_stop_reason_},
            {"normal_stop", adaptive::normal_session_stop(session_stop_reason_)},
            {"duration_s", stopped_duration_seconds_},
            {"video_status", video_status_},
        };
        if (sampling_stopped_) {
            session_end["sampling_end_t_ms"] = sampling_stopped_timestamp_.epoch_ms;
            session_end["sampling_end_elapsed_us"] = sampling_stopped_timestamp_.elapsed_us;
            session_end["finalization_elapsed_us"] =
                std::max<std::int64_t>(0, finalized.elapsed_us - sampling_stopped_timestamp_.elapsed_us);
        }
        write_mark_at(std::move(session_end), finalized);
        if (writer_.failed()) add_quality_reason("writer_failed");
        const auto final_path = writer_.finish(build_summary(quality_reasons_, stopped_duration_seconds_));
        last_session_path_ = final_path.string();
        if (!quality_reasons_.empty()) {
            set_status("Session completed but is not valid for formal training data.");
        } else if (session_video_requested_ && video_status_ != "attached") {
            set_status("Session completed; optional video was not fully captured.");
        } else {
            set_status("Session completed and validated.");
        }
    } catch (const std::exception& error) {
        if (writer_.active()) writer_.abort(std::string("session_finalization_exception: ") + error.what());
        set_status(std::string("Session finalization failed; partial data retained: ") + error.what());
    }
    session_state_ = SessionState::Idle;
    session_video_requested_ = false;
    cancel_pending_session_start_ = false;
    sync_markers_.clear();
    update_sync_overlay_visibility();
}

bool PluginApp::start_native_video_transcode(const std::filesystem::path& source_path) {
    video_transcoder_ = std::make_unique<adaptive::VideoTranscoder>();
    adaptive::VideoTranscodeConfig config;
    config.ffmpeg_relative_path = video_config_.ffmpeg_relative_path;
    std::string error;
    if (!video_transcoder_->start_or_resume(
            config, collector_root_, writer_.partial_directory(), source_path, &error)) {
        video_transcode_result_ = video_transcoder_->status();
        video_status_ = "transcode_start_failed";
        video_error_ = error.empty() ? video_transcode_result_.error : error;
        return false;
    }
    video_transcode_result_ = video_transcoder_->status();
    video_status_ = "transcoding";
    video_error_.clear();
    set_status("Compressing native X-Plane video in the background; telemetry is already stopped.");
    return true;
}

void PluginApp::poll_native_video_transcode(bool immediate) {
    if (!video_transcoder_) return;
    if (immediate) {
        handoff_native_video_finalization();
        return;
    }
    video_transcode_result_ = video_transcoder_->poll();
    if (video_transcode_result_.running) {
        video_status_ = video_transcode_result_.phase == adaptive::VideoTranscodePhase::Validating
                            ? "validating_transcode"
                            : "transcoding";
        return;
    }
    if (!video_transcode_result_.finished) return;
    if (video_transcode_result_.failed) {
        video_status_ = "transcode_failed";
        video_error_ = video_transcode_result_.error;
        finish_session();
        return;
    }
    std::error_code size_error;
    const auto output = video_transcode_result_.output_path;
    const auto size = std::filesystem::file_size(output, size_error);
    if (size_error || size == 0) {
        video_status_ = "transcode_output_missing";
        video_error_ = size_error ? size_error.message() : "validated transcode output is empty";
        finish_session();
        return;
    }
    video_stored_filename_ = output.filename().u8string();
    video_size_bytes_ = size;
    video_status_ = "attached";
    video_error_.clear();
    finish_session();
}

void PluginApp::handoff_native_video_finalization() {
    if (video_transcoder_) {
        video_transcoder_->interrupt();
        video_transcode_result_ = video_transcoder_->status();
        video_transcoder_.reset();
    } else {
        refresh_video_candidate();
    }
    const auto worker = collector_root_ / "tools/CoPilotVideoFinalizer.exe";
    json job = {
        {"schema_version", 1}, {"status", "pending"},
        {"ffmpeg_relative_path", video_config_.ffmpeg_relative_path.generic_u8string()},
        {"source_path", video_source_stored_filename_.empty() && video_candidates_.size() == 1
                            ? video_candidates_.front().path.u8string() : std::string()},
    };
    try {
        write_json_file(writer_.partial_directory() / "video_finalize.json", job);
    } catch (const std::exception& error) {
        video_error_ = error.what();
        video_status_ = "transcode_handoff_failed";
        finish_session();
        return;
    }
    video_status_ = "transcode_pending";
    video_error_.clear();
    last_session_path_.clear();
    finish_session();
    if (last_session_path_.empty()) return;

    // The child must use the final directory, after SessionWriter renames .partial.
    const std::filesystem::path session(last_session_path_);
    std::wstring command = L"\"" + worker.wstring() + L"\" \"" + session.wstring() + L"\"";
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(worker.c_str(), command.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, collector_root_.c_str(), &startup, &process)) {
        job["status"] = "failed";
        job["error"] = "Could not start CoPilotVideoFinalizer.exe; Win32 error " +
                       std::to_string(GetLastError());
        try { write_json_file(session / "video_finalize.json", job); } catch (...) {}
        set_status(job["error"].get<std::string>() + "; source video retained.");
        return;
    }
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    set_status("Session saved; video compression will continue after X-Plane closes.");
}

void PluginApp::poll_video_capture(bool immediate) {
    if (!session_video_requested_ || session_state_ == SessionState::Idle) return;
    if (immediate && !uses_ffmpeg_video() && session_state_ == SessionState::FinalizingVideo) {
        handoff_native_video_finalization();
        return;
    }
    const auto timestamp = session_clock_.now();
    if (!immediate && timestamp.elapsed_us < next_video_poll_elapsed_us_) return;
    next_video_poll_elapsed_us_ = timestamp.elapsed_us + kVideoPollIntervalUs;
    if (!uses_ffmpeg_video() && session_state_ == SessionState::FinalizingVideo &&
        video_transcoder_) {
        poll_native_video_transcode(immediate);
        return;
    }
    if (uses_ffmpeg_video()) {
        const auto recorder_status = ffmpeg_recorder_.status();
        if (session_state_ == SessionState::StartingVideo ||
            (session_state_ == SessionState::Recording && video_start_during_session_)) {
            const bool delayed_video = video_start_during_session_;
            if (recorder_status.startup_confirmed && recorder_status.running) {
                video_status_ = "recording_confirmed";
                if (!delayed_video && !begin_recording()) return;
                const auto video_started = session_clock_.now();
                if (!delayed_video) {
                    video_start_request_elapsed_us_ = video_started.elapsed_us;
                    write_mark_at({{"kind", "video_start_requested"}, {"backend", "ffmpeg"},
                                   {"command", nullptr}}, video_started);
                }
                write_mark_at({{"kind", "video_start_confirmed"},
                               {"encoder_process_id", recorder_status.process_id}}, video_started);
                enqueue_sync_marker(delayed_video ? "video_start" : "session_start", {}, video_started);
                video_start_during_session_ = false;
                set_status("Recording " + mode_name(mode_) + " session with compressed MP4 video.");
            } else if (recorder_status.failed) {
                std::string stop_error;
                (void)ffmpeg_recorder_.request_stop(&stop_error);
                const auto result = ffmpeg_recorder_.poll_stop();
                if (!result.has_value()) return;
                if (!delayed_video && !begin_recording()) return;
                const auto video_failed = session_clock_.now();
                if (!delayed_video) {
                    video_start_request_elapsed_us_ = video_failed.elapsed_us;
                    write_mark_at({{"kind", "video_start_requested"}, {"backend", "ffmpeg"},
                                   {"command", nullptr}}, video_failed);
                }
                write_mark_at({{"kind", "video_start_failed"}, {"error", result->error}}, video_failed);
                video_start_during_session_ = false;
                consume_ffmpeg_result(*result);
                set_status("Recording session, but compressed video could not be started.");
            }
            update_sync_overlay_visibility();
            return;
        }
        if (session_state_ == SessionState::FinalizingVideo) {
            std::optional<adaptive::FfmpegRecorderResult> result;
            if (immediate) {
                result = ffmpeg_recorder_.terminate_now("plugin lifecycle ended during video finalization");
            } else {
                if (!recorder_status.stop_requested) {
                    std::string stop_error;
                    if (!ffmpeg_recorder_.request_stop(&stop_error)) {
                        result = ffmpeg_recorder_.terminate_now(stop_error);
                    }
                }
                if (!result.has_value()) result = ffmpeg_recorder_.poll_stop();
            }
            if (!result.has_value()) return;
            consume_ffmpeg_result(*result);
            if (cancel_pending_session_start_) {
                abort_pending_session_start("session_cancelled_during_video_startup");
            } else {
                finish_session();
            }
            return;
        }
        if (session_state_ == SessionState::Recording && recorder_status.stop_requested) {
            const auto result = ffmpeg_recorder_.poll_stop();
            if (result.has_value()) {
                consume_ffmpeg_result(*result);
                if (video_stopped_early_) add_quality_warning("video_stopped_low_disk");
            }
            update_sync_overlay_visibility();
            return;
        }
        if (session_state_ == SessionState::Recording && recorder_status.failed) {
            finish_sync_markers("video_encoder_failed");
            std::string stop_error;
            (void)ffmpeg_recorder_.request_stop(&stop_error);
            const auto result = ffmpeg_recorder_.poll_stop();
            if (result.has_value()) consume_ffmpeg_result(*result);
            update_sync_overlay_visibility();
            return;
        }
        if (session_state_ == SessionState::Recording && recorder_status.running) {
            std::error_code space_error;
            const auto space = std::filesystem::space(writer_.partial_directory(), space_error);
            const auto minimum_bytes = static_cast<std::uint64_t>(video_config_.minimum_free_space_mb) *
                                       1'024ULL * 1'024ULL;
            if (!space_error && space.available < minimum_bytes) {
                video_stopped_early_ = true;
                video_stop_command_issued_ = true;
                video_stop_request_elapsed_us_ = timestamp.elapsed_us;
                video_status_ = "encoder_stopping_low_disk";
                write_mark_at({{"kind", "video_stopped_low_disk"},
                               {"available_bytes", space.available},
                               {"minimum_free_space_mb", video_config_.minimum_free_space_mb}}, timestamp);
                finish_sync_markers("video_stopped_low_disk");
                add_quality_warning("video_stopped_low_disk");
                std::string stop_error;
                if (!ffmpeg_recorder_.request_stop(&stop_error)) {
                    consume_ffmpeg_result(ffmpeg_recorder_.terminate_now(stop_error));
                }
            }
            update_sync_overlay_visibility();
            return;
        }
        update_sync_overlay_visibility();
        return;
    }
    refresh_video_candidate();
    if (session_state_ == SessionState::Recording) return;

    if (video_candidate_.has_value()) {
        const auto probe = adaptive::probe_exclusive_read(video_candidate_->path);
        if (probe.status == adaptive::ExclusiveFileStatus::Ready) {
            const auto container = adaptive::detect_video_container(video_candidate_->path);
            if (container.has_value() && *container == video_candidate_->container_extension) {
                std::error_code size_error;
                const auto size = std::filesystem::file_size(video_candidate_->path, size_error);
                const auto destination = writer_.partial_directory() / ("screen_recording." + *container);
                std::string move_error;
                if (!size_error && size > 0 &&
                    adaptive::move_video_file(video_candidate_->path, destination, &move_error)) {
                    video_size_bytes_ = size;
                    video_stored_filename_ = destination.filename().u8string();
                    video_source_stored_filename_ = video_stored_filename_;
                    video_source_size_bytes_ = size;
                    video_candidate_->container_extension = *container;
                    if (!start_native_video_transcode(destination)) finish_session();
                    return;
                }
                video_error_ = size_error ? size_error.message() : move_error;
                video_status_ = "move_failed";
            } else {
                video_status_ = "container_unverified";
                video_error_ = "video container signature changed or is unavailable";
            }
        } else if (probe.status == adaptive::ExclusiveFileStatus::Busy) {
            video_status_ = "waiting_for_file_close";
        } else {
            video_error_ = probe.error;
        }
    }

    const bool timed_out = timestamp.elapsed_us >= video_finalize_deadline_elapsed_us_;
    if (!immediate && !timed_out) return;
    if (immediate) {
        video_status_ = "forced_finalize_preserved_output";
        if (video_error_.empty()) video_error_ = "plugin lifecycle ended before video could be attached";
    } else if (video_candidates_.empty()) {
        video_status_ = "candidate_not_found";
        video_error_ = "no new X-Plane video file was uniquely identified before timeout";
    } else if (video_candidates_.size() > 1) {
        video_status_ = "ambiguous_candidates";
        video_error_ = "multiple new X-Plane video files were found; none was moved";
    } else if (video_candidate_.has_value()) {
        video_status_ = "close_timeout";
        video_error_ = "X-Plane video file was not exclusively readable before timeout";
    } else {
        video_status_ = "container_unverified";
        video_error_ = "the unique new video file did not have a supported container signature";
    }
    finish_session();
}

void PluginApp::write_mark(json mark) {
    if (!writer_.active()) return;
    write_mark_at(std::move(mark), session_clock_.now());
}

void PluginApp::write_mark_at(json mark, const adaptive::SessionTimestamp& timestamp) {
    if (!writer_.active()) return;
    mark["t_ms"] = timestamp.epoch_ms;
    mark["elapsed_us"] = timestamp.elapsed_us;
    mark["control_seq"] = control_sequence_;
    if (!writer_.write_mark(mark)) add_quality_reason("writer_failed");
}

void PluginApp::enqueue_sync_marker(const std::string& trigger_kind,
                                    const std::string& event_instance_id,
                                    const adaptive::SessionTimestamp& timestamp) {
    std::ostringstream identifier;
    identifier << "sync-" << std::setw(6) << std::setfill('0') << ++sync_marker_counter_;
    SyncMarker marker;
    marker.marker_id = identifier.str();
    marker.trigger_kind = trigger_kind;
    marker.event_instance_id = event_instance_id;
    marker.trigger_elapsed_us = timestamp.elapsed_us;
    marker.requested_elapsed_us = timestamp.elapsed_us;
    sync_markers_.push_back(marker);
    write_mark_at({
        {"kind", "sync_marker_requested"},
        {"marker_id", marker.marker_id},
        {"trigger_kind", trigger_kind},
        {"event_instance_id", event_instance_id},
        {"trigger_elapsed_us", timestamp.elapsed_us},
        {"render_surface", "xplane_main_window_overlay"},
    }, timestamp);
    update_sync_overlay_visibility();
}

void PluginApp::finish_front_sync_marker(const std::string& status) {
    if (sync_markers_.empty()) return;
    const auto marker = sync_markers_.front();
    sync_markers_.pop_front();
    json mark = {
        {"kind", "sync_marker_draw_summary"},
        {"marker_id", marker.marker_id},
        {"trigger_kind", marker.trigger_kind},
        {"event_instance_id", marker.event_instance_id},
        {"trigger_elapsed_us", marker.trigger_elapsed_us},
        {"requested_elapsed_us", marker.requested_elapsed_us},
        {"draw_attempt_count", marker.draw_attempt_count},
        {"status", status},
        {"render_surface", "xplane_main_window_overlay"},
        {"capture_verified", false},
    };
    mark["first_draw_attempt_elapsed_us"] = marker.first_draw_attempt_elapsed_us >= 0
                                                ? json(marker.first_draw_attempt_elapsed_us) : json(nullptr);
    mark["last_draw_attempt_elapsed_us"] = marker.last_draw_attempt_elapsed_us >= 0
                                               ? json(marker.last_draw_attempt_elapsed_us) : json(nullptr);
    write_mark(std::move(mark));
    update_sync_overlay_visibility();
}

void PluginApp::finish_sync_markers(const std::string& status) {
    while (!sync_markers_.empty()) finish_front_sync_marker(status);
}

void PluginApp::advance_sync_markers() {
    if (session_state_ != SessionState::Recording || sync_markers_.empty()) {
        update_sync_overlay_visibility();
        return;
    }
    const auto elapsed_us = session_clock_.now().elapsed_us;
    const auto& marker = sync_markers_.front();
    if (marker.first_draw_attempt_elapsed_us < 0 &&
        elapsed_us - marker.requested_elapsed_us >= kSyncMarkerDrawTimeoutUs) {
        finish_front_sync_marker("not_drawn_before_timeout");
    } else if (marker.first_draw_attempt_elapsed_us >= 0 &&
               elapsed_us - marker.first_draw_attempt_elapsed_us >= kSyncMarkerVisibleUs) {
        finish_front_sync_marker("draw_attempt_window_complete");
    }
}

void PluginApp::update_sync_overlay_visibility() {
    if (sync_overlay_window_ == nullptr) return;
    const bool visible = session_state_ == SessionState::Recording && video_ready_for_sync_marker() &&
                         !sync_markers_.empty();
    XPLMSetWindowIsVisible(sync_overlay_window_, visible ? 1 : 0);
}

void PluginApp::start_event() {
    if (session_state_ != SessionState::Recording || !active_event_.empty() || catalogs_.event_types.empty()) return;
    active_event_ = catalogs_.event_types[selected_event_].id;
    std::ostringstream identifier;
    identifier << "event-" << std::setw(6) << std::setfill('0') << ++event_instance_counter_;
    active_event_instance_id_ = identifier.str();
    pending_score_ = 0;
    const auto timestamp = session_clock_.now();
    write_mark_at({{"kind", "event_start"}, {"event_id", active_event_},
                   {"event_instance_id", active_event_instance_id_},
                   {"event_label", catalogs_.event_types[selected_event_].label}}, timestamp);
    if (session_video_requested_ && video_ready_for_sync_marker()) {
        enqueue_sync_marker("event_start", active_event_instance_id_, timestamp);
    }
}

void PluginApp::end_event(bool incomplete) {
    if (!writer_.active() || active_event_.empty()) return;
    json mark = {{"kind", "event_end"}, {"event_id", active_event_},
                 {"event_instance_id", active_event_instance_id_}, {"incomplete", incomplete}};
    if (pending_score_ > 0) mark["score"] = pending_score_;
    write_mark(std::move(mark));
    active_event_.clear();
    active_event_instance_id_.clear();
    pending_score_ = 0;
}

float PluginApp::on_flight_loop() {
    microphone_panel_.pump();
    const auto callback_started = SteadyClock::now();
    if (flight_time_ref_ != nullptr) {
        const double flight_time = XPLMGetDataf(flight_time_ref_);
        const bool in_replay = replay_ref_ != nullptr && XPLMGetDatai(replay_ref_) != 0;
        if (in_replay) {
            last_flight_time_s_ = -1.0;
        } else if (std::isfinite(flight_time)) {
            // Same-aircraft restarts can reset the clock without unloading it.
            if (last_flight_time_s_ >= 0.0 &&
                flight_time + adaptive::AutoCapture::kClockResetToleranceSeconds < last_flight_time_s_) {
                on_airport_loaded();
            }
            last_flight_time_s_ = flight_time;
        }
    }
    if (session_state_ != SessionState::Idle) {
        poll_video_capture(false);
        advance_sync_markers();
    }
    const bool start_ready = !aircraft_.acf_filename.empty() &&
                            (replay_ref_ == nullptr || XPLMGetDatai(replay_ref_) == 0) &&
                            (calibration_stage_ == CalibrationStage::Idle || calibration_stage_ == CalibrationStage::Complete);
    if (auto_capture_.take_start_request(steady_us(), start_ready, session_state_ == SessionState::Idle)) {
        // Aircraft plugins can publish custom datarefs after PLANE_LOADED.
        resolve_selected_profile();
        start_session(true);
        XPLMDebugString(("[AdaptiveCollector] auto capture: " + status_message_ + "\n").c_str());
    }
    const int control_hz = selected_profile_ < profiles_.size() ? profiles_[selected_profile_].sampling.control_hz : 20;
    const std::int64_t control_period_us = 1000000LL / control_hz;
    const std::int64_t callback_started_us = std::chrono::duration_cast<std::chrono::microseconds>(
        callback_started.time_since_epoch()).count();
    if (next_control_due_us_ == 0) next_control_due_us_ = callback_started_us;
    if (callback_started_us < next_control_due_us_) return -1.0f;
    next_control_due_us_ = adaptive::advance_sampling_deadline(
        next_control_due_us_, callback_started_us, control_period_us);
    std::vector<double> controls;
    int overflows = 0;
    const bool controls_ok = sample_control_vector(&controls, &overflows);
    const auto now = SteadyClock::now();
    if (controls_ok) update_calibration(controls, now);

    if (session_state_ == SessionState::Recording && writer_.active()) {
        const auto timestamp = session_clock_.now();
        const auto elapsed_us = timestamp.elapsed_us;
        if (audio_attempted_) {
            const auto audio_status = audio_recorder_.status();
            if (audio_status.reconnecting && !audio_reconnect_event_open_) {
                audio_reconnect_event_open_ = true;
                write_mark_at({{"kind", "audio_reconnect_started"},
                               {"endpoint_id", audio_status.endpoint_id},
                               {"attempt", audio_status.reconnect_attempts}}, timestamp);
            } else if (!audio_status.reconnecting && audio_reconnect_event_open_) {
                audio_reconnect_event_open_ = false;
                write_mark_at({{"kind", audio_status.failed ? "audio_reconnect_failed"
                                                              : "audio_reconnect_recovered"},
                               {"attempts", audio_status.reconnect_attempts},
                               {"gap_frames", audio_status.gap_frames}}, timestamp);
            }
            if (audio_status.failed && !audio_terminal_event_written_) {
                audio_terminal_event_written_ = true;
                add_quality_warning("audio_capture_failed_while_telemetry_continued");
                write_mark_at({{"kind", "audio_capture_failed"},
                               {"endpoint_id", audio_status.endpoint_id},
                               {"terminal_error", audio_status.terminal_error}}, timestamp);
            }
        }
        const auto gap_us = std::chrono::duration_cast<std::chrono::microseconds>(now - last_control_tick_).count();
        const auto expected_us = 1000000LL / control_hz;
        maximum_gap_us_ = std::max(maximum_gap_us_, gap_us);
        if (control_sequence_ > 0 && gap_us > expected_us * profiles_[selected_profile_].sampling.max_gap_periods) {
            ++sampling_gaps_;
            write_mark({{"kind", "sampling_gap"}, {"gap_us", gap_us}, {"expected_us", expected_us}});
        }
        last_control_tick_ = now;
        if (!controls_ok) {
            ++read_failures_;
            add_quality_reason("control_read_failure");
        } else {
            bool finite = true;
            std::uint64_t frame_out_of_range = 0;
            for (std::size_t index = 0; index < controls.size(); ++index) {
                const auto value = controls[index];
                if (!std::isfinite(value)) {
                    finite = false;
                    continue;
                }
                const auto& definition = *controls_[index]->definition;
                if (value < definition.raw.minimum - kRangeEpsilon || value > definition.raw.maximum + kRangeEpsilon) {
                    ++frame_out_of_range;
                }
            }
            if (finite && writer_.write_controls(control_sequence_, timestamp.epoch_ms, elapsed_us, controls)) {
                for (std::size_t index = 0; index < controls.size(); ++index) {
                    channel_stats_[index].observe(controls[index], controls_[index]->definition->raw.deadband);
                }
                out_of_range_values_ += frame_out_of_range;
                if (frame_out_of_range > 0) {
                    if (mode_ == CollectorMode::Survey) add_quality_warning("control_value_out_of_range");
                    else add_quality_reason("control_value_out_of_range");
                }
                if (overflows > 0) {
                    command_overflows_ += static_cast<std::uint64_t>(overflows);
                    add_quality_reason("command_phase_overflow");
                }
                ++control_sequence_;
            } else if (!finite) {
                ++non_finite_values_;
                ++read_failures_;
                add_quality_reason("non_finite_control_value");
            } else {
                add_quality_reason("writer_failed");
            }
        }

        if (writer_.failed()) {
            stop_session("writer_failed", true);
            return -1.0f;
        }

        if (elapsed_us >= next_state_elapsed_us_) {
            std::vector<double> states;
            std::vector<bool> state_validity;
            std::vector<StateSampleStatus> state_statuses;
            bool required_state_invalid = false;
            if (sample_state_vector(&states, &state_validity, &state_statuses, &required_state_invalid)) {
                if (writer_.write_states(state_frames_, timestamp.epoch_ms, elapsed_us, states, state_validity)) {
                    for (std::size_t index = 0; index < states.size(); ++index) {
                        auto& stats = state_channel_stats_[index];
                        if (state_statuses[index] == StateSampleStatus::Valid) {
                            ++stats.valid_samples;
                            stats.values.observe(states[index], kRangeEpsilon);
                            continue;
                        }
                        ++stats.invalid_samples;
                        if (state_statuses[index] == StateSampleStatus::ReadFailure) {
                            ++stats.read_failures;
                            ++read_failures_;
                        } else {
                            ++stats.non_finite_values;
                            ++non_finite_values_;
                        }
                        if (!states_[index].definition->required) {
                            add_quality_warning("optional_state_values_masked");
                        }
                    }
                    if (required_state_invalid) add_quality_reason("required_state_invalid");
                    ++state_frames_;
                } else {
                    add_quality_reason("writer_failed");
                }
            } else {
                ++read_failures_;
                add_quality_reason("state_sample_internal_error");
            }
            const std::int64_t state_period_us = 1000000LL / profiles_[selected_profile_].sampling.state_hz;
            next_state_elapsed_us_ = adaptive::advance_sampling_deadline(
                next_state_elapsed_us_, elapsed_us, state_period_us);
        }
        if (writer_.failed()) {
            stop_session("writer_failed", true);
            return -1.0f;
        }
        if (now - last_flush_ >= std::chrono::seconds(1)) {
            if (!writer_.flush()) {
                add_quality_reason("writer_failed");
                stop_session("writer_failed", true);
                return -1.0f;
            }
            last_flush_ = now;
        }
    }
    const auto callback_us = std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - callback_started).count();
    maximum_callback_us_ = std::max(maximum_callback_us_, callback_us);
    return -1.0f;
}

float flight_loop_callback(float, float, int, void*) {
    return g_app != nullptr ? g_app->on_flight_loop() : 0.05f;
}

void PluginApp::handle_action(int action, int value) {
    if (action == ActionToggleAutoCapture) {
        const bool enabled = !auto_capture_.enabled();
        if (!save_capture_preferences(enabled, record_audio_next_session_, record_video_next_session_)) return;
        auto_capture_.set_enabled(enabled, steady_us(), session_state_ != SessionState::Idle);
        if (!enabled && session_state_ != SessionState::Idle) stop_session("auto_capture_disabled");
        else set_status(enabled ? "Auto collection ON (saved). Recording starts after the flight is loaded."
                                : "Auto collection OFF (saved).");
        return;
    }
    if (action == ActionMicrophoneSettings) { open_microphone_settings(); return; }
    if (action == ActionToggleAudio) {
        if (session_state_ != SessionState::Idle && session_state_ != SessionState::Recording) {
            set_status("Wait for session startup or finalization to finish.");
            return;
        }
        const bool selected = !record_audio_next_session_;
        if (selected && (!audio_config_error_.empty() || configured_audio_.endpoint_id.empty())) {
            open_microphone_settings();
            set_status("Select and save a microphone, then enable Record Audio.");
            return;
        }
        if (!save_capture_preferences(auto_capture_.enabled(), selected, record_video_next_session_)) return;
        record_audio_next_session_ = selected;
        if (session_state_ == SessionState::Recording && selected && !audio_attempted_) {
            start_audio_during_session();
        } else {
            if (session_state_ == SessionState::Idle) audio_config_.enabled = selected;
            set_status(selected ? "Audio ON for future sessions (saved)."
                       : audio_attempted_ && session_state_ == SessionState::Recording
                           ? "Audio OFF for future sessions (saved); current audio ends with Session End."
                           : "Audio OFF (saved). Telemetry collection is unchanged.");
        }
        return;
    }
    if (action == ActionToggleMode) {
        if (session_state_ != SessionState::Idle) { set_status("Finish the active session before changing mode."); return; }
        mode_ = mode_ == CollectorMode::Survey ? CollectorMode::Formal : CollectorMode::Survey;
        return;
    }
    if (action == ActionProfilePrevious || action == ActionProfileNext) {
        if (session_state_ != SessionState::Idle || profiles_.empty()) return;
        const auto count = profiles_.size();
        const auto current = selected_profile_ < count ? selected_profile_ : 0;
        select_profile(action == ActionProfileNext ? (current + 1) % count : (current + count - 1) % count);
        set_status("Profile selected manually; formal mode still requires a unique aircraft match.");
        return;
    }
    if (action == ActionConfirmProfile) {
        if (selected_profile_ >= profiles_.size()) return;
        const auto matches = adaptive::matching_approved_profiles(profiles_, aircraft_);
        profile_confirmed_ = matches.size() == 1 && matches.front() == selected_profile_;
        set_status(profile_confirmed_ ? "Profile confirmed for the loaded aircraft." :
                                       "Cannot confirm: approved Profile match is not unique.");
        return;
    }
    if (action == ActionReload) { reload_configuration(); return; }
    if (action == ActionStartCalibration) { start_calibration(); return; }
    if (action == ActionAdvanceCalibration) { advance_calibration(); return; }
    if (action == ActionCancelCalibration) { cancel_calibration(); set_status("Calibration cancelled."); return; }
    if (action == ActionToggleVideo) {
        if (session_state_ != SessionState::Idle && session_state_ != SessionState::Recording) {
            set_status("Wait for video startup or session finalization to finish.");
            return;
        }
        if (!video_config_error_.empty()) {
            record_video_next_session_ = false;
            set_status("Video unavailable: fix video.json, then click Reload Config.");
            return;
        }
        if (!video_config_.enabled) {
            record_video_next_session_ = false;
            set_status("Video capture is disabled in video.json.");
            return;
        }
        const bool selected = !record_video_next_session_;
        if (!save_capture_preferences(auto_capture_.enabled(), record_audio_next_session_, selected)) return;
        record_video_next_session_ = selected;
        if (session_state_ == SessionState::Recording && selected && !video_start_command_issued_) {
            start_video_during_session();
        } else {
            set_status(selected ? "Video ON for future sessions (saved)."
                       : video_start_command_issued_ && session_state_ == SessionState::Recording
                           ? "Video OFF for future sessions (saved); current video ends with Session End."
                           : "Video OFF (saved). Telemetry collection is unchanged.");
        }
        return;
    }
    if (action == ActionSubjectPrevious || action == ActionSubjectNext) {
        if (session_state_ != SessionState::Idle || catalogs_.training_subjects.empty()) return;
        const auto count = catalogs_.training_subjects.size();
        selected_subject_ = action == ActionSubjectNext ? (selected_subject_ + 1) % count
                                                       : (selected_subject_ + count - 1) % count;
        return;
    }
    if (action == ActionStartSession) { auto_capture_.manual_action(); start_session(); return; }
    if (action == ActionStopSession) { auto_capture_.manual_action(); stop_session(); return; }
    if (action == ActionEventPrevious || action == ActionEventNext) {
        if (!active_event_.empty() || catalogs_.event_types.empty()) return;
        const auto count = catalogs_.event_types.size();
        selected_event_ = action == ActionEventNext ? (selected_event_ + 1) % count
                                                   : (selected_event_ + count - 1) % count;
        return;
    }
    if (action == ActionEventStart) { start_event(); return; }
    if (action == ActionEventEnd) { end_event(); return; }
    if (action == ActionScore && session_state_ == SessionState::Recording &&
        !active_event_.empty() && value >= 1 && value <= 5) {
        pending_score_ = value;
    }
}

void PluginApp::build_buttons() {
    buttons_.clear();
    buttons_.push_back({10, 112, 130, 26, ActionToggleMode, 0, "Mode: " + mode_name(mode_)});
    buttons_.push_back({150, 112, 34, 26, ActionProfilePrevious, 0, "<"});
    buttons_.push_back({190, 112, 34, 26, ActionProfileNext, 0, ">"});
    buttons_.push_back({234, 112, 130, 26, ActionConfirmProfile, 0, "Confirm Profile"});
    buttons_.push_back({374, 112, 110, 26, ActionReload, 0, "Reload Config"});
    buttons_.push_back({500, 112, 260, 26, ActionToggleAutoCapture, 0,
                        std::string(auto_capture_.enabled() ? "[X]" : "[ ]") + " Auto collect (remember)"});

    buttons_.push_back({10, 154, 130, 26, ActionStartCalibration, 0, "Start Calibration"});
    buttons_.push_back({150, 154, 130, 26, ActionAdvanceCalibration, 0, "Capture / Next"});
    buttons_.push_back({290, 154, 100, 26, ActionCancelCalibration, 0, "Cancel Cal"});

    const std::string video_button_label = !video_config_error_.empty()
        ? "[!] Video config invalid"
        : std::string(record_video_next_session_ ? "[X]" : "[ ]") + " Record Video (remember)";
    buttons_.push_back({400, 154, 360, 26, ActionToggleVideo, 0, video_button_label});
    buttons_.push_back({400, 184, 218, 26, ActionToggleAudio, 0,
                        std::string(record_audio_next_session_ ? "[X]" : "[ ]") + " Record Audio (remember)"});
    buttons_.push_back({624, 184, 136, 26, ActionMicrophoneSettings, 0, "Microphone..."});

    buttons_.push_back({10, 216, 34, 26, ActionSubjectPrevious, 0, "<"});
    buttons_.push_back({50, 216, 34, 26, ActionSubjectNext, 0, ">"});
    buttons_.push_back({500, 216, 125, 26, ActionStartSession, 0, "Start Session"});
    buttons_.push_back({635, 216, 125, 26, ActionStopSession, 0, "Stop Session"});

    buttons_.push_back({10, 278, 34, 26, ActionEventPrevious, 0, "<"});
    buttons_.push_back({50, 278, 34, 26, ActionEventNext, 0, ">"});
    buttons_.push_back({500, 278, 125, 26, ActionEventStart, 0, "Event Start"});
    buttons_.push_back({635, 278, 125, 26, ActionEventEnd, 0, "Event End"});
    for (int score = 1; score <= 5; ++score) {
        buttons_.push_back({10 + (score - 1) * 58, 326, 50, 26, ActionScore, score, std::to_string(score)});
    }
}

std::string clipped(std::string value, std::size_t maximum = 112) {
    if (value.size() <= maximum) return value;
    return value.substr(0, maximum - 3) + "...";
}

void draw_text(int left, int top, int x, int y, const std::string& text, float color[3]) {
    if (text.empty()) return;
    XPLMDrawString(color, left + x, top - y - 13, const_cast<char*>(text.c_str()), nullptr, xplmFont_Proportional);
}

void draw_button(int left, int top, const Button& button, bool highlighted) {
    XPLMDrawTranslucentDarkBox(left + button.x, top - button.y,
                              left + button.x + button.width, top - button.y - button.height);
    float normal[3] = {0.95f, 0.95f, 0.95f};
    float active[3] = {0.3f, 1.0f, 0.45f};
    draw_text(left, top, button.x + 7, button.y + 6, button.label, highlighted ? active : normal);
}

void PluginApp::draw(XPLMWindowID window) {
    if (popout_requested_) {
        XPLMSetWindowPositioningMode(window, xplm_WindowPopOut, -1);
        popout_requested_ = false;
    }
    build_buttons();
    int left = 0, top = 0, right = 0, bottom = 0;
    XPLMGetWindowGeometry(window, &left, &top, &right, &bottom);
    float white[3] = {0.95f, 0.95f, 0.95f};
    float dim[3] = {0.70f, 0.75f, 0.80f};
    float green[3] = {0.3f, 1.0f, 0.45f};
    float yellow[3] = {1.0f, 0.85f, 0.25f};
    float red[3] = {1.0f, 0.35f, 0.30f};

    const std::string aircraft = "Aircraft: " + (aircraft_.acf_filename.empty() ? "unknown" : aircraft_.acf_filename) +
                                 " | ICAO: " + (aircraft_.icao.empty() ? "unknown" : aircraft_.icao) +
                                 " | X-Plane " + std::to_string(aircraft_.xplane_major);
    draw_text(left, top, 10, 10, clipped(aircraft), white);
    if (selected_profile_ < profiles_.size()) {
        const auto& profile = profiles_[selected_profile_];
        draw_text(left, top, 10, 32, clipped("Profile: " + profile.profile_id + " [" + profile.status + "]" +
                  (profile_confirmed_ ? " CONFIRMED" : " NOT CONFIRMED")), profile_confirmed_ ? green : yellow);
        draw_text(left, top, 10, 54,
                  "Bindings: controls " + std::to_string(controls_.size()) + "/" + std::to_string(profile.controls.size()) +
                  " | required states missing " + std::to_string(unresolved_required_states_.size()) +
                  " | optional states missing " + std::to_string(unresolved_optional_states_.size()),
                  unresolved_controls_.empty() && unresolved_required_states_.empty() ? green : red);
    } else {
        draw_text(left, top, 10, 32, "Profile: none", red);
    }
    draw_text(left, top, 10, 76, clipped(status_message_), status_message_.find("failed") != std::string::npos ||
              status_message_.find("blocked") != std::string::npos ? red : dim);
    draw_text(left, top, 10, 94, clipped(calibration_prompt()), calibration_stage_ == CalibrationStage::Idle ? dim : yellow);

    for (const auto& button : buttons_) {
        const bool highlight = (button.action == ActionToggleMode && mode_ == CollectorMode::Formal) ||
                               (button.action == ActionToggleAutoCapture && auto_capture_.enabled()) ||
                               (button.action == ActionToggleVideo && record_video_next_session_) ||
                               (button.action == ActionToggleAudio && record_audio_next_session_) ||
                               (button.action == ActionScore && pending_score_ == button.value);
        draw_button(left, top, button, highlight);
    }

    std::string subject = catalogs_.training_subjects.empty() ? "none" : catalogs_.training_subjects[selected_subject_].label;
    draw_text(left, top, 96, 222, clipped("Training subject: " + subject, 60), white);
    std::string event = catalogs_.event_types.empty() ? "none" : catalogs_.event_types[selected_event_].label;
    draw_text(left, top, 96, 284, clipped("Instructor event: " + event, 60), white);
    draw_text(left, top, 310, 332, active_event_.empty() ? "Score applies after Event Start" : "Active event: " + active_event_, dim);

    std::string runtime;
    if (session_state_ == SessionState::StartingVideo) {
        runtime = "STARTING VIDEO | " + video_status_;
    } else if (session_state_ == SessionState::Recording) {
        runtime = "RECORDING | frames=" + std::to_string(control_sequence_) +
                  " states=" + std::to_string(state_frames_) + " gaps=" + std::to_string(sampling_gaps_) +
                  " overflow=" + std::to_string(command_overflows_) + " | video=" + video_status_;
    } else if (session_state_ == SessionState::FinalizingVideo) {
        runtime = "FINALIZING VIDEO | " + video_status_;
    } else {
        runtime = "IDLE";
    }
    draw_text(left, top, 10, 372, clipped(runtime), session_state_ == SessionState::Recording ? green :
              (session_state_ == SessionState::StartingVideo || session_state_ == SessionState::FinalizingVideo
                   ? yellow : dim));
    std::string readiness;
    if (mode_ == CollectorMode::Formal) {
        formal_ready(&readiness);
        readiness = readiness.empty() ? "Formal readiness: READY" : "Formal readiness: " + readiness;
    } else {
        readiness = "Survey mode accepts resolved subsets; unresolved names remain in manifest.";
    }
    draw_text(left, top, 10, 394, clipped(readiness), readiness.find("READY") != std::string::npos ? green : yellow);
    if (!last_session_path_.empty()) draw_text(left, top, 10, 416, clipped("Last session: " + last_session_path_), dim);
    const auto audio_status = audio_recorder_.status();
    std::string audio_line;
    float* audio_color = dim;
    if (!audio_config_error_.empty()) {
        audio_line = "Audio: unavailable (" + audio_config_error_ + ")";
        audio_color = mode_ == CollectorMode::Formal ? red : yellow;
    } else if (session_state_ == SessionState::Idle) {
        audio_line = record_audio_next_session_ ? "Audio: ON for next Session" : "Audio: OFF";
        audio_color = record_audio_next_session_ ? green : dim;
    } else if (!audio_config_.enabled) {
        audio_line = "Audio: disabled";
        audio_color = mode_ == CollectorMode::Formal ? red : dim;
    } else if (audio_status.failed) {
        audio_line = "Audio: FAILED | " +
                     (audio_status.terminal_error.empty() ? audio_status.error
                                                          : audio_status.terminal_error);
        audio_color = red;
    } else if (audio_status.reconnecting) {
        audio_line = "Audio: RECONNECTING | same endpoint | attempt=" +
                     std::to_string(audio_status.reconnect_attempts);
        audio_color = yellow;
    } else if (audio_status.running) {
        audio_line = "Audio: RECORDING | " + audio_status.endpoint_name +
                     " | frames=" + std::to_string(audio_status.frames) +
                     " | signal activity=" + std::to_string(audio_status.active_duration_ms) + "ms";
        audio_color = green;
    } else if (audio_status.header_finalized) {
        audio_line = "Audio: finalized | coverage=" +
                     std::to_string(static_cast<int>(audio_status.coverage_ratio * 100.0)) + "%";
        audio_color = audio_status.coverage_ratio >= kMinimumUsableAudioCoverage ? green : yellow;
    } else {
        audio_line = std::string("Audio: armed | ") +
                     (audio_config_.endpoint_id.empty() ? "Windows default communications input"
                                                       : "configured input endpoint");
    }
    draw_text(left, top, 10, 438, clipped(audio_line), audio_color);
    if (XPLMFindPluginBySignature(kOldPluginSignature) != XPLM_NO_PLUGIN_ID) {
        draw_text(left, top, 10, 462, "Legacy collector is also loaded. Outputs are isolated; avoid recording both unless intended.", yellow);
    }
}

void PluginApp::draw_sync_overlay(XPLMWindowID window) {
    if (session_state_ != SessionState::Recording || !video_ready_for_sync_marker() || sync_markers_.empty()) return;
    auto& marker = sync_markers_.front();
    const auto timestamp = session_clock_.now();
    if (marker.first_draw_attempt_elapsed_us < 0) {
        marker.first_draw_attempt_elapsed_us = timestamp.elapsed_us;
        write_mark_at({
            {"kind", "sync_marker_draw_attempt"},
            {"marker_id", marker.marker_id},
            {"attempt", "first_draw_attempt"},
            {"trigger_kind", marker.trigger_kind},
            {"event_instance_id", marker.event_instance_id},
            {"render_surface", "xplane_main_window_overlay"},
            {"capture_verified", false},
        }, timestamp);
    }
    marker.last_draw_attempt_elapsed_us = timestamp.elapsed_us;
    ++marker.draw_attempt_count;

    int left = 0, top = 0, right = 0, bottom = 0;
    XPLMGetWindowGeometry(window, &left, &top, &right, &bottom);
    XPLMDrawTranslucentDarkBox(left, top, right, bottom);
    float accent[3] = {0.15f, 1.0f, 0.85f};
    float white[3] = {1.0f, 1.0f, 1.0f};
    std::ostringstream time_text;
    time_text << std::fixed << std::setprecision(3)
              << static_cast<double>(timestamp.elapsed_us) / 1'000'000.0;
    draw_text(left, top, 18, 14, "SYNC " + marker.marker_id + " | T+" + time_text.str() + " s", accent);
    const std::string context = marker.trigger_kind == "event_start"
                                    ? "EVENT START | " + marker.event_instance_id
                                    : marker.trigger_kind == "video_start" ? "VIDEO START" : "SESSION START";
    draw_text(left, top, 18, 48, context, white);
}

bool inside(int x, int y, const Button& button) {
    return x >= button.x && x <= button.x + button.width && y >= button.y && y <= button.y + button.height;
}

int PluginApp::mouse(XPLMWindowID window, int x, int y, XPLMMouseStatus status) {
    if (status != xplm_MouseDown) return 1;
    int left = 0, top = 0, right = 0, bottom = 0;
    XPLMGetWindowGeometry(window, &left, &top, &right, &bottom);
    const int local_x = x - left;
    const int local_y = top - y;
    for (const auto& button : buttons_) {
        if (inside(local_x, local_y, button)) {
            handle_action(button.action, button.value);
            return 1;
        }
    }
    return 1;
}

void draw_callback(XPLMWindowID window, void*) { if (g_app != nullptr) g_app->draw(window); }
void sync_draw_callback(XPLMWindowID window, void*) { if (g_app != nullptr) g_app->draw_sync_overlay(window); }
int mouse_callback(XPLMWindowID window, int x, int y, XPLMMouseStatus status, void*) {
    return g_app != nullptr ? g_app->mouse(window, x, y, status) : 1;
}
void key_callback(XPLMWindowID, char, XPLMKeyFlags, char, void*, int) {}
XPLMCursorStatus cursor_callback(XPLMWindowID, int, int, void*) { return xplm_CursorArrow; }
int wheel_callback(XPLMWindowID, int, int, int, int, void*) { return 0; }
int right_click_callback(XPLMWindowID, int, int, XPLMMouseStatus, void*) { return 1; }
int sync_mouse_callback(XPLMWindowID, int, int, XPLMMouseStatus, void*) { return 0; }

void PluginApp::create_window() {
    if (window_ != nullptr) return;
    XPLMCreateWindow_t parameters{};
    parameters.structSize = sizeof(parameters);
    parameters.left = 100;
    parameters.top = 880;
    parameters.right = 880;
    parameters.bottom = 390;
    parameters.visible = 1;
    parameters.drawWindowFunc = draw_callback;
    parameters.handleMouseClickFunc = mouse_callback;
    parameters.handleKeyFunc = key_callback;
    parameters.handleCursorFunc = cursor_callback;
    parameters.handleMouseWheelFunc = wheel_callback;
    parameters.refcon = nullptr;
    parameters.decorateAsFloatingWindow = 1;
    parameters.layer = xplm_WindowLayerFloatingWindows;
    parameters.handleRightClickFunc = right_click_callback;
    window_ = XPLMCreateWindowEx(&parameters);
    if (window_ != nullptr) {
        XPLMSetWindowTitle(window_, "Co-Pilot Adaptive Data Collector");
        popout_requested_ = true;
    }
}

void PluginApp::destroy_window() {
    if (window_ != nullptr) {
        XPLMDestroyWindow(window_);
        window_ = nullptr;
    }
}

void PluginApp::create_sync_overlay() {
    if (sync_overlay_window_ != nullptr) return;
    int screen_left = 0, screen_top = 0, screen_right = 0, screen_bottom = 0;
    XPLMGetScreenBoundsGlobal(&screen_left, &screen_top, &screen_right, &screen_bottom);
    XPLMCreateWindow_t parameters{};
    parameters.structSize = sizeof(parameters);
    parameters.left = screen_left + 32;
    parameters.top = screen_top - 32;
    parameters.right = parameters.left + 620;
    parameters.bottom = parameters.top - 86;
    parameters.visible = 0;
    parameters.drawWindowFunc = sync_draw_callback;
    parameters.handleMouseClickFunc = sync_mouse_callback;
    parameters.handleKeyFunc = key_callback;
    parameters.handleCursorFunc = cursor_callback;
    parameters.handleMouseWheelFunc = wheel_callback;
    parameters.refcon = nullptr;
    parameters.decorateAsFloatingWindow = 0;
    parameters.layer = xplm_WindowLayerFlightOverlay;
    parameters.handleRightClickFunc = sync_mouse_callback;
    sync_overlay_window_ = XPLMCreateWindowEx(&parameters);
}

void PluginApp::destroy_sync_overlay() {
    if (sync_overlay_window_ != nullptr) {
        XPLMDestroyWindow(sync_overlay_window_);
        sync_overlay_window_ = nullptr;
    }
}

void PluginApp::toggle_window() {
    if (window_ != nullptr) XPLMSetWindowIsVisible(window_, XPLMGetWindowIsVisible(window_) ? 0 : 1);
}

void menu_callback(void*, void*) { if (g_app != nullptr) g_app->toggle_window(); }

void PluginApp::setup_menu() {
    const XPLMMenuID plugins = XPLMFindPluginsMenu();
    const int item = XPLMAppendMenuItem(plugins, "Co-Pilot Adaptive Data Collector", nullptr, 0);
    menu_ = XPLMCreateMenu("Co-Pilot Adaptive Data Collector", plugins, item, menu_callback, nullptr);
    XPLMAppendMenuItem(menu_, "Show/Hide Window", nullptr, 0);
}

void PluginApp::teardown_menu() {
    if (menu_ != nullptr) {
        XPLMDestroyMenu(menu_);
        menu_ = nullptr;
    }
}

}  // namespace

PLUGIN_API int XPluginStart(char* out_name, char* out_signature, char* out_description) {
    strncpy_s(out_name, 256, "Co-Pilot Adaptive Data Collector", _TRUNCATE);
    strncpy_s(out_signature, 256, "co.copilot.adaptivecollector", _TRUNCATE);
    strncpy_s(out_description, 256, "Profile-driven synchronized training data collector.", _TRUNCATE);
    try {
        g_app = new PluginApp();
        if (!g_app->initialize()) {
            delete g_app;
            g_app = nullptr;
            return 0;
        }
        return 1;
    } catch (...) {
        delete g_app;
        g_app = nullptr;
        return 0;
    }
}

PLUGIN_API void XPluginStop() {
    if (g_app != nullptr) {
        g_app->shutdown();
        delete g_app;
        g_app = nullptr;
    }
}

PLUGIN_API int XPluginEnable() {
    if (g_app == nullptr) return 0;
    g_app->enable();
    return 1;
}

PLUGIN_API void XPluginDisable() {
    if (g_app != nullptr) g_app->disable();
}

PLUGIN_API void XPluginReceiveMessage(XPLMPluginID, int message, void* parameter) {
    if (g_app == nullptr) return;
    if (message == XPLM_MSG_PLANE_LOADED && reinterpret_cast<std::intptr_t>(parameter) == 0) {
        g_app->on_aircraft_loaded();
    } else if (message == XPLM_MSG_PLANE_UNLOADED && reinterpret_cast<std::intptr_t>(parameter) == 0) {
        g_app->on_aircraft_unloaded();
    } else if (message == XPLM_MSG_AIRPORT_LOADED) {
        g_app->on_airport_loaded();
    }
}
