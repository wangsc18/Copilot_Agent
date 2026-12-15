#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>

namespace adaptive {

struct CapturePreferences {
    bool auto_collect = false;
    bool record_audio = false;
    bool record_video = false;

    static CapturePreferences parse(const nlohmann::json& value, bool installed_audio_enabled = false) {
        const bool remembers_media = value.value("schema_version", 1) >= 2;
        return {value.value("auto_collect", false),
                remembers_media ? value.value("record_audio", false) : installed_audio_enabled,
                remembers_media && value.value("record_video", false)};
    }

    nlohmann::json to_json() const {
        return {{"schema_version", 2}, {"auto_collect", auto_collect},
                {"record_audio", record_audio}, {"record_video", record_video}};
    }
};

// A request belongs to one loaded flight. Manual stop must not restart it.
class AutoCapture {
public:
    static constexpr std::int64_t kLoadSettleUs = 2'000'000;
    static constexpr double kClockResetToleranceSeconds = 1.0;

    bool enabled() const { return enabled_; }

    void set_enabled(bool enabled, std::int64_t now_us, bool session_active) {
        if (enabled_ == enabled) return;
        enabled_ = enabled;
        pending_ = enabled_ && flight_loaded_ && !session_active;
        ready_after_us_ = now_us + kLoadSettleUs;
    }

    void flight_loaded(std::int64_t now_us) {
        flight_loaded_ = true;
        pending_ = enabled_;
        ready_after_us_ = now_us + kLoadSettleUs;
    }

    void flight_unloaded() {
        flight_loaded_ = false;
        pending_ = false;
    }

    void manual_action() { pending_ = false; }

    bool take_start_request(std::int64_t now_us, bool ready, bool session_idle) {
        if (!enabled_ || !flight_loaded_ || !pending_ || !ready || !session_idle || now_us < ready_after_us_) {
            return false;
        }
        pending_ = false;
        return true;
    }

private:
    bool enabled_ = false;
    bool flight_loaded_ = false;
    bool pending_ = false;
    std::int64_t ready_after_us_ = 0;
};

inline bool normal_session_stop(const std::string& reason) {
    return reason.empty() || reason == "aircraft_changed" || reason == "aircraft_unloaded" ||
           reason == "flight_repositioned" || reason == "auto_capture_disabled" ||
           reason == "plugin_stopped_before_user_stop" || reason == "plugin_disabled_before_user_stop";
}

}  // namespace adaptive
