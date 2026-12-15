#include "AudioCapture.h"
#include "SessionClock.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::string to_utf8(const std::wstring& value) {
    if (value.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(),
                                         static_cast<int>(value.size()), nullptr, 0, nullptr, nullptr);
    if (size <= 0) throw std::runtime_error("argument is not valid Unicode");
    std::string output(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()),
                        output.data(), size, nullptr, nullptr);
    return output;
}

void print_usage() {
    std::cout << "Co-Pilot Audio Capture Probe\n\n"
              << "  AudioCaptureProbe.exe --list\n"
              << "  AudioCaptureProbe.exe --record-seconds 10 "
                 "[--endpoint-index N | --endpoint-id ID] [--output DIR]\n\n"
              << "Use --endpoint-index with the number shown by --list.\n"
              << "Without a selection, recording uses the Windows default communications input.\n"
              << "Speak clearly throughout the recording so sustained audio activity can be verified.\n";
}

std::optional<std::size_t> list_index(const std::wstring& raw) {
    std::wstring value = raw;
    if (value.size() >= 2 && value.front() == L'[' && value.back() == L']') {
        value = value.substr(1, value.size() - 2);
    }
    if (value.empty() ||
        !std::all_of(value.begin(), value.end(), [](wchar_t character) {
            return character >= L'0' && character <= L'9';
        })) {
        return std::nullopt;
    }
    try {
        const auto parsed = std::stoull(value);
        if (parsed > std::numeric_limits<std::size_t>::max()) {
            throw std::out_of_range("endpoint index");
        }
        return static_cast<std::size_t>(parsed);
    } catch (const std::exception&) {
        throw std::runtime_error("audio endpoint index is outside the supported range");
    }
}

std::vector<adaptive::AudioEndpoint> enumerate_endpoints() {
    std::string error;
    auto endpoints = adaptive::AudioRecorder::enumerate_input_endpoints(&error);
    if (!error.empty()) throw std::runtime_error(error);
    if (endpoints.empty()) throw std::runtime_error("no active Windows input endpoint was found");
    return endpoints;
}

void print_endpoints(const std::vector<adaptive::AudioEndpoint>& endpoints) {
    std::cout << "Active input endpoints: " << endpoints.size() << '\n';
    for (std::size_t index = 0; index < endpoints.size(); ++index) {
        const auto& endpoint = endpoints[index];
        std::cout << '[' << index << "] " << endpoint.name
                  << (endpoint.is_default_communications ? " [DEFAULT COMMUNICATIONS]" : "")
                  << "\n    " << endpoint.id << '\n';
    }
}

std::filesystem::path default_output_directory() {
    SYSTEMTIME time{};
    GetLocalTime(&time);
    std::wostringstream name;
    name << L"audio-probe-" << std::setfill(L'0') << std::setw(4) << time.wYear << std::setw(2)
         << time.wMonth << std::setw(2) << time.wDay << L'-' << std::setw(2) << time.wHour
         << std::setw(2) << time.wMinute << std::setw(2) << time.wSecond;
    return std::filesystem::current_path() / name.str();
}

}  // namespace

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    try {
        bool list = argc == 1;
        int seconds = 0;
        std::string endpoint_id;
        std::optional<std::size_t> endpoint_index;
        bool endpoint_id_used_as_index = false;
        bool endpoint_selection_seen = false;
        std::filesystem::path output;
        for (int index = 1; index < argc; ++index) {
            const std::wstring argument = argv[index];
            if (argument == L"--list") list = true;
            else if (argument == L"--record-seconds" && index + 1 < argc) seconds = std::stoi(argv[++index]);
            else if (argument == L"--endpoint-index" && index + 1 < argc) {
                if (endpoint_selection_seen) throw std::runtime_error("choose only one audio endpoint option");
                endpoint_selection_seen = true;
                endpoint_index = list_index(argv[++index]);
                if (!endpoint_index.has_value()) {
                    throw std::runtime_error("--endpoint-index requires a list number such as 1");
                }
            } else if (argument == L"--endpoint-id" && index + 1 < argc) {
                if (endpoint_selection_seen) throw std::runtime_error("choose only one audio endpoint option");
                endpoint_selection_seen = true;
                const std::wstring value = argv[++index];
                endpoint_index = list_index(value);
                if (endpoint_index.has_value()) endpoint_id_used_as_index = true;
                else endpoint_id = to_utf8(value);
            }
            else if (argument == L"--output" && index + 1 < argc) output = argv[++index];
            else {
                print_usage();
                return 2;
            }
        }

        std::optional<std::vector<adaptive::AudioEndpoint>> endpoints;
        if (list) {
            endpoints = enumerate_endpoints();
            print_endpoints(*endpoints);
            if (seconds <= 0) {
                std::cout << "\nRecord a listed device with --endpoint-index N.\n";
                return 0;
            }
        }
        if (seconds < 1 || seconds > 3600) {
            throw std::runtime_error("--record-seconds must be between 1 and 3600");
        }
        if (!endpoints.has_value()) endpoints = enumerate_endpoints();
        if (endpoint_index.has_value()) {
            if (*endpoint_index >= endpoints->size()) {
                throw std::runtime_error("audio endpoint index " + std::to_string(*endpoint_index) +
                                         " is out of range; run --list again");
            }
            if (endpoint_id_used_as_index) {
                std::cout << "Note: interpreting --endpoint-id as list index; prefer --endpoint-index.\n";
            }
            const auto& selected = endpoints->at(*endpoint_index);
            endpoint_id = selected.id;
            std::cout << "Selected input [" << *endpoint_index << "]: " << selected.name << '\n';
        } else if (!endpoint_id.empty()) {
            const auto selected = std::find_if(endpoints->begin(), endpoints->end(),
                                               [&](const adaptive::AudioEndpoint& item) {
                                                   return item.id == endpoint_id;
                                               });
            if (selected == endpoints->end()) {
                throw std::runtime_error("the requested endpoint ID is not active; run --list again");
            }
            std::cout << "Selected input: " << selected->name << '\n';
        } else {
            const auto selected = std::find_if(endpoints->begin(), endpoints->end(),
                                               [](const adaptive::AudioEndpoint& item) {
                                                   return item.is_default_communications;
                                               });
            if (selected != endpoints->end()) {
                std::cout << "Using DEFAULT COMMUNICATIONS input: " << selected->name
                          << "\nUse --endpoint-index N if this is not the intended microphone.\n";
            }
        }
        if (output.empty()) output = default_output_directory();
        if (std::filesystem::exists(output / "audio.wav")) {
            throw std::runtime_error("output already contains audio.wav; choose a new directory");
        }
        std::filesystem::create_directories(output);

        adaptive::AudioConfig config;
        config.enabled = true;
        config.required_in_formal = true;
        config.endpoint_id = endpoint_id;
        {
            std::ofstream config_file(output / "audio.json", std::ios::binary | std::ios::trunc);
            config_file << adaptive::serialize_audio_config(config);
            if (!config_file) throw std::runtime_error("cannot write audio.json");
        }

        adaptive::SessionClock clock;
        clock.start();
        adaptive::AudioRecorder recorder;
        std::string error;
        if (!recorder.start(config, output, clock, &error)) throw std::runtime_error(error);
        const auto started = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - started < std::chrono::seconds(seconds)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            const auto status = recorder.status();
            std::cout << '\r' << "frames=" << status.frames << " peak=" << std::fixed
                      << std::setprecision(6) << status.peak_level << " discontinuities="
                      << status.discontinuities << " startup_ignored="
                      << status.startup_discontinuities_ignored << " active_ms="
                      << status.active_duration_ms << std::flush;
            if (status.failed) break;
        }
        const auto result = recorder.stop();
        const bool signal_detected = adaptive::audio_signal_detected(result.peak_level);
        const bool probe_valid = result.valid && result.speech_activity_detected;
        std::cout << "\nDevice: " << result.endpoint_name << "\nOutput: " << output.u8string()
                  << "\nFrames: " << result.frames
                  << "\nPeak level: " << std::fixed << std::setprecision(6) << result.peak_level
                  << " (minimum " << adaptive::kMinimumAudioSignalPeak << ')'
                  << "\nOverall RMS: " << result.overall_rms
                  << "\nActivity windows: " << result.active_window_count << '/'
                  << result.activity_window_count
                  << "\nActive duration: " << result.active_duration_ms << " ms ("
                  << std::setprecision(2) << result.active_fraction * 100.0 << "%)"
                  << "\nTransport valid: " << (result.valid ? "yes" : "no")
                  << "\nSignal detected: " << (signal_detected ? "yes" : "no")
                  << "\nSustained speech activity: "
                  << (result.speech_activity_detected ? "yes" : "no")
                  << "\nValid: " << (probe_valid ? "yes" : "no") << '\n';
        if (result.valid && !result.speech_activity_detected) {
            std::cout << "No sustained microphone activity was detected. Speak throughout the test and "
                         "check the selected endpoint, mute state, Windows microphone permission and input level.\n";
        }
        if (!result.error.empty()) std::cout << "Error: " << result.error << '\n';
        return probe_valid ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "AudioCaptureProbe failed: " << error.what() << '\n';
        return 1;
    }
}
