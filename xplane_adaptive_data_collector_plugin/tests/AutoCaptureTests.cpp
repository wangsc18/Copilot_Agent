#include "AutoCapture.h"

#include <iostream>
#include <stdexcept>

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    try {
        const auto saved = adaptive::CapturePreferences{true, true, true}.to_json().dump();
        const auto preferences = adaptive::CapturePreferences::parse(nlohmann::json::parse(saved));
        require(preferences.auto_collect, "preferences did not round trip");
        require(preferences.record_audio && preferences.record_video, "media preferences must round trip");
        const auto media_off = adaptive::CapturePreferences::parse(adaptive::CapturePreferences{true, false, false}.to_json());
        require(media_off.auto_collect && !media_off.record_audio && !media_off.record_video,
                "media switches must be independent from telemetry auto capture");
        const auto legacy = adaptive::CapturePreferences::parse({{"auto_collect", true}, {"record_video", true}});
        require(legacy.auto_collect && !legacy.record_video, "legacy one-shot video choice must not arm future sessions");
        require(adaptive::CapturePreferences::parse(nlohmann::json::object(), true).record_audio,
                "existing installed audio setting must be preserved on upgrade");
        require(!adaptive::CapturePreferences::parse(nlohmann::json::object()).auto_collect, "default must stay manual");
        adaptive::AutoCapture capture;
        capture.set_enabled(preferences.auto_collect, 0, false);
        require(!capture.take_start_request(10'000'000, true, true), "must wait for a loaded flight");
        capture.flight_loaded(0);
        capture.flight_loaded(100'000);
        require(!capture.take_start_request(2'000'000, true, true), "coalesce loading messages");
        require(!capture.take_start_request(3'000'000, false, true), "must wait for readiness");
        require(capture.take_start_request(3'000'000, true, true), "loaded flight should start once");
        require(!capture.take_start_request(4'000'000, true, true), "must not start twice");
        capture.manual_action();
        require(!capture.take_start_request(5'000'000, true, true), "manual stop must not auto restart");
        capture.flight_loaded(6'000'000);
        require(!capture.take_start_request(9'000'000, true, false), "wait for previous media finalization");
        require(capture.take_start_request(9'000'000, true, true), "next flight must rearm");
        capture.flight_unloaded();
        require(!capture.take_start_request(10'000'000, true, true), "unload must disarm");
        capture.flight_loaded(11'000'000);
        capture.set_enabled(false, 12'000'000, false);
        require(!capture.take_start_request(15'000'000, true, true), "disabled preference must cancel pending start");
        require(adaptive::normal_session_stop("plugin_disabled_before_user_stop"), "normal exit is not corruption");
        require(adaptive::normal_session_stop("aircraft_unloaded"), "flight end is normal");
        require(!adaptive::normal_session_stop("writer_failed"), "write failures must remain errors");
        std::cout << "Auto capture lifecycle and preferences: PASSED\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
