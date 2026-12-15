#include "AudioCapture.h"

#include <windows.h>
#include <audioclient.h>
#include <propkeydef.h>
#include <functiondiscoverykeys_devpkey.h>
#include <mmdeviceapi.h>
#include <propvarutil.h>
#include <wrl/client.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace adaptive {
namespace {

using Microsoft::WRL::ComPtr;
using json = nlohmann::json;

constexpr DWORD kStartTimeoutMs = 5'000;
constexpr DWORD kWaitTimeoutMs = 2'000;

std::string to_utf8(const std::wstring& value) {
    if (value.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(),
                                         static_cast<int>(value.size()), nullptr, 0, nullptr, nullptr);
    if (size <= 0) throw std::runtime_error("cannot convert audio device name to UTF-8");
    std::string output(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()),
                        output.data(), size, nullptr, nullptr);
    return output;
}

std::wstring from_utf8(const std::string& value) {
    if (value.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(),
                                         static_cast<int>(value.size()), nullptr, 0);
    if (size <= 0) throw std::runtime_error("audio endpoint_id is not valid UTF-8");
    std::wstring output(static_cast<std::size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()),
                        output.data(), size);
    return output;
}

std::string hresult_message(const char* operation, HRESULT result) {
    std::ostringstream output;
    output << operation << " failed (HRESULT=0x" << std::uppercase << std::hex
           << static_cast<std::uint32_t>(result) << ')';
    return output.str();
}

class HResultError final : public std::runtime_error {
public:
    HResultError(HRESULT result, const char* operation)
        : std::runtime_error(hresult_message(operation, result)), result_(result) {}

    HRESULT result() const noexcept { return result_; }

private:
    HRESULT result_;
};

void require_hresult(HRESULT result, const char* operation) {
    if (FAILED(result)) throw HResultError(result, operation);
}

class ComApartment {
public:
    ComApartment() {
        const HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (FAILED(result) && result != RPC_E_CHANGED_MODE) {
            throw std::runtime_error(hresult_message("CoInitializeEx", result));
        }
        owns_initialization_ = SUCCEEDED(result);
    }

    ~ComApartment() {
        if (owns_initialization_) CoUninitialize();
    }

    ComApartment(const ComApartment&) = delete;
    ComApartment& operator=(const ComApartment&) = delete;

private:
    bool owns_initialization_ = false;
};

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open audio config: " + path.u8string());
    std::ostringstream output;
    output << input.rdbuf();
    if (!input.good() && !input.eof()) throw std::runtime_error("cannot read audio config");
    return output.str();
}

void write_json_file(const std::filesystem::path& path, const json& value) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot create " + path.u8string());
    output << value.dump(2) << '\n';
    if (!output) throw std::runtime_error("cannot write " + path.u8string());
}

std::pair<std::string, std::string> device_identity(IMMDevice* device) {
    LPWSTR raw_id = nullptr;
    require_hresult(device->GetId(&raw_id), "IMMDevice::GetId");
    const std::wstring wide_id = raw_id == nullptr ? std::wstring{} : std::wstring(raw_id);
    CoTaskMemFree(raw_id);

    std::wstring wide_name = L"Unknown input device";
    ComPtr<IPropertyStore> properties;
    if (SUCCEEDED(device->OpenPropertyStore(STGM_READ, &properties))) {
        PROPVARIANT value;
        PropVariantInit(&value);
        if (SUCCEEDED(properties->GetValue(PKEY_Device_FriendlyName, &value)) &&
            value.vt == VT_LPWSTR && value.pwszVal != nullptr) {
            wide_name = value.pwszVal;
        }
        PropVariantClear(&value);
    }
    return {to_utf8(wide_id), to_utf8(wide_name)};
}

ComPtr<IMMDevice> resolve_device(IMMDeviceEnumerator* enumerator, const std::string& endpoint_id) {
    ComPtr<IMMDevice> device;
    if (endpoint_id.empty()) {
        require_hresult(enumerator->GetDefaultAudioEndpoint(eCapture, eCommunications, &device),
                        "GetDefaultAudioEndpoint");
    } else {
        const auto wide_id = from_utf8(endpoint_id);
        require_hresult(enumerator->GetDevice(wide_id.c_str(), &device), "IMMDeviceEnumerator::GetDevice");
    }
    return device;
}

class WasapiCaptureSession {
public:
    ~WasapiCaptureSession() {
        stop_noexcept();
        if (event != nullptr) CloseHandle(event);
    }

    void stop_checked() {
        if (!started) return;
        started = false;
        require_hresult(audio_client->Stop(), "IAudioClient::Stop");
    }

    void stop_noexcept() noexcept {
        if (!started) return;
        started = false;
        (void)audio_client->Stop();
    }

    ComPtr<IAudioClient> audio_client;
    ComPtr<IAudioCaptureClient> capture;
    HANDLE event = nullptr;
    bool started = false;
};

std::unique_ptr<WasapiCaptureSession> start_capture_session(
    const AudioConfig& config, const std::string& endpoint_id,
    const std::string& expected_endpoint_id, std::pair<std::string, std::string>* identity) {
    ComPtr<IMMDeviceEnumerator> enumerator;
    require_hresult(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                     IID_PPV_ARGS(&enumerator)),
                    "CoCreateInstance(MMDeviceEnumerator)");
    auto device = resolve_device(enumerator.Get(), endpoint_id);
    const auto resolved_identity = device_identity(device.Get());
    if (!expected_endpoint_id.empty() && resolved_identity.first != expected_endpoint_id) {
        throw std::runtime_error("reconnected audio endpoint identity changed");
    }

    auto session = std::make_unique<WasapiCaptureSession>();
    require_hresult(device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                                     reinterpret_cast<void**>(session->audio_client.GetAddressOf())),
                    "IMMDevice::Activate(IAudioClient)");
    WAVEFORMATEX format{};
    format.wFormatTag = WAVE_FORMAT_PCM;
    format.nChannels = config.channels;
    format.nSamplesPerSec = config.sample_rate_hz;
    format.wBitsPerSample = 16;
    format.nBlockAlign = static_cast<WORD>(format.nChannels * format.wBitsPerSample / 8U);
    format.nAvgBytesPerSec = format.nSamplesPerSec * format.nBlockAlign;
    const DWORD stream_flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK |
                               AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                               AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
    require_hresult(session->audio_client->Initialize(
                        AUDCLNT_SHAREMODE_SHARED, stream_flags, 0, 0, &format, nullptr),
                    "IAudioClient::Initialize");
    session->event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (session->event == nullptr) throw std::runtime_error("cannot create WASAPI event");
    require_hresult(session->audio_client->SetEventHandle(session->event),
                    "IAudioClient::SetEventHandle");
    require_hresult(session->audio_client->GetService(IID_PPV_ARGS(&session->capture)),
                    "IAudioClient::GetService(IAudioCaptureClient)");
    require_hresult(session->audio_client->Start(), "IAudioClient::Start");
    session->started = true;
    *identity = resolved_identity;
    return session;
}

class CaptureBufferGuard {
public:
    CaptureBufferGuard(IAudioCaptureClient* capture, UINT32 frames)
        : capture_(capture), frames_(frames) {}
    ~CaptureBufferGuard() {
        if (!released_) (void)capture_->ReleaseBuffer(frames_);
    }

    HRESULT release() noexcept {
        released_ = true;
        return capture_->ReleaseBuffer(frames_);
    }

private:
    IAudioCaptureClient* capture_;
    UINT32 frames_;
    bool released_ = false;
};

void write_u16(std::ostream& output, std::uint16_t value) {
    const char bytes[] = {static_cast<char>(value & 0xffU), static_cast<char>((value >> 8U) & 0xffU)};
    output.write(bytes, sizeof(bytes));
}

void write_u32(std::ostream& output, std::uint32_t value) {
    const char bytes[] = {
        static_cast<char>(value & 0xffU), static_cast<char>((value >> 8U) & 0xffU),
        static_cast<char>((value >> 16U) & 0xffU), static_cast<char>((value >> 24U) & 0xffU),
    };
    output.write(bytes, sizeof(bytes));
}

void write_wav_header(std::ostream& output, const AudioConfig& config, std::uint32_t data_bytes) {
    output.write("RIFF", 4);
    write_u32(output, 36U + data_bytes);
    output.write("WAVEfmt ", 8);
    write_u32(output, 16);
    write_u16(output, WAVE_FORMAT_PCM);
    write_u16(output, config.channels);
    write_u32(output, config.sample_rate_hz);
    const auto block_align = static_cast<std::uint16_t>(config.channels * sizeof(std::int16_t));
    write_u32(output, config.sample_rate_hz * block_align);
    write_u16(output, block_align);
    write_u16(output, 16);
    output.write("data", 4);
    write_u32(output, data_bytes);
}

void finalize_wav(std::fstream& output, const AudioConfig& config, std::uint64_t data_bytes) {
    if (data_bytes > std::numeric_limits<std::uint32_t>::max() - 36U) {
        throw std::runtime_error("audio.wav exceeded the RIFF 4 GiB limit");
    }
    output.flush();
    output.seekp(0, std::ios::beg);
    write_wav_header(output, config, static_cast<std::uint32_t>(data_bytes));
    output.flush();
    if (!output) throw std::runtime_error("cannot finalize audio.wav");
}

std::vector<std::string> packet_flags(DWORD flags) {
    std::vector<std::string> values;
    if ((flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) != 0) values.push_back("data_discontinuity");
    if ((flags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR) != 0) values.push_back("timestamp_error");
    if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0) values.push_back("silent");
    return values;
}

void copy_activity_metrics(const AudioActivityMetrics& metrics, AudioCaptureStatus* status) {
    status->overall_rms = metrics.overall_rms;
    status->activity_window_count = metrics.activity_window_count;
    status->active_window_count = metrics.active_window_count;
    status->active_duration_ms = metrics.active_duration_ms;
    status->active_fraction = metrics.active_fraction;
    status->speech_activity_detected = metrics.speech_activity_detected;
}

void update_duration_metrics(AudioCaptureResult* result, std::uint64_t requested_duration_us,
                             std::uint32_t sample_rate_hz) {
    result->frames = result->captured_frames + result->gap_frames;
    result->requested_duration_us = requested_duration_us;
    result->actual_duration_us = audio_duration_us_for_frames(result->frames, sample_rate_hz);
    result->reconnect_gap_duration_us =
        audio_duration_us_for_frames(result->gap_frames, sample_rate_hz);
    result->coverage_ratio =
        audio_capture_coverage_ratio(result->captured_frames, requested_duration_us,
                                     sample_rate_hz);
}

}  // namespace

std::uint64_t audio_frames_for_duration_us(std::int64_t duration_us,
                                           std::uint32_t sample_rate_hz) {
    if (duration_us <= 0 || sample_rate_hz == 0) return 0;
    const auto duration = static_cast<std::uint64_t>(duration_us);
    const auto whole_seconds = duration / 1'000'000ULL;
    const auto remainder_us = duration % 1'000'000ULL;
    if (whole_seconds > std::numeric_limits<std::uint64_t>::max() / sample_rate_hz) {
        throw std::overflow_error("audio duration is too large to convert to frames");
    }
    const auto whole_frames = whole_seconds * sample_rate_hz;
    const auto rounded_remainder =
        (remainder_us * sample_rate_hz + 500'000ULL) / 1'000'000ULL;
    if (whole_frames > std::numeric_limits<std::uint64_t>::max() - rounded_remainder) {
        throw std::overflow_error("audio duration is too large to convert to frames");
    }
    return whole_frames + rounded_remainder;
}

std::uint64_t audio_duration_us_for_frames(std::uint64_t frames,
                                           std::uint32_t sample_rate_hz) {
    if (frames == 0 || sample_rate_hz == 0) return 0;
    const auto whole_seconds = frames / sample_rate_hz;
    const auto remainder_frames = frames % sample_rate_hz;
    if (whole_seconds > std::numeric_limits<std::uint64_t>::max() / 1'000'000ULL) {
        throw std::overflow_error("audio frame count is too large to convert to duration");
    }
    return whole_seconds * 1'000'000ULL +
           remainder_frames * 1'000'000ULL / sample_rate_hz;
}

double audio_capture_coverage_ratio(std::uint64_t captured_frames,
                                    std::uint64_t requested_duration_us,
                                    std::uint32_t sample_rate_hz) {
    if (requested_duration_us == 0 || sample_rate_hz == 0) return 0.0;
    const long double captured_duration_us =
        static_cast<long double>(captured_frames) * 1'000'000.0L /
        static_cast<long double>(sample_rate_hz);
    const long double ratio =
        captured_duration_us / static_cast<long double>(requested_duration_us);
    return static_cast<double>(std::min<long double>(1.0L, std::max<long double>(0.0L, ratio)));
}

AudioActivityAccumulator::AudioActivityAccumulator(std::uint32_t sample_rate_hz,
                                                   std::uint16_t channels)
    : channels_(channels) {
    if (sample_rate_hz == 0 || channels == 0) {
        throw std::invalid_argument("audio activity format must have a positive sample rate and channel count");
    }
    samples_per_window_ =
        static_cast<std::uint64_t>(sample_rate_hz) * channels * kAudioActivityWindowMs / 1'000U;
    if (samples_per_window_ == 0) samples_per_window_ = 1;
}

void AudioActivityAccumulator::observe_pcm16(const std::int16_t* interleaved_samples,
                                             std::uint64_t frames) {
    const auto sample_count = frames * channels_;
    for (std::uint64_t index = 0; index < sample_count; ++index) {
        const double sample = interleaved_samples == nullptr
                                  ? 0.0
                                  : static_cast<double>(interleaved_samples[index]) / 32768.0;
        const double square = sample * sample;
        total_square_sum_ += square;
        ++total_sample_count_;
        window_square_sum_ += square;
        ++window_sample_count_;
        if (window_sample_count_ == samples_per_window_) finish_window();
    }
}

void AudioActivityAccumulator::finish_window() {
    const double rms = std::sqrt(window_square_sum_ / static_cast<double>(window_sample_count_));
    ++activity_window_count_;
    if (rms >= kMinimumAudioActivityWindowRms) ++active_window_count_;
    window_sample_count_ = 0;
    window_square_sum_ = 0.0;
}

AudioActivityMetrics AudioActivityAccumulator::metrics() const {
    AudioActivityMetrics result;
    result.overall_rms = total_sample_count_ == 0
                             ? 0.0
                             : std::sqrt(total_square_sum_ / static_cast<double>(total_sample_count_));
    result.activity_window_count = activity_window_count_;
    result.active_window_count = active_window_count_;
    result.active_duration_ms = active_window_count_ * kAudioActivityWindowMs;
    result.active_fraction = activity_window_count_ == 0
                                 ? 0.0
                                 : static_cast<double>(active_window_count_) /
                                       static_cast<double>(activity_window_count_);
    result.speech_activity_detected =
        audio_speech_activity_detected(activity_window_count_, active_window_count_);
    return result;
}

AudioConfig load_audio_config(const std::filesystem::path& path) {
    const auto raw = json::parse(read_text(path));
    if (!raw.is_object()) throw std::runtime_error("audio config must be a JSON object");
    const std::set<std::string> allowed = {
        "schema_version", "enabled", "required_in_formal", "endpoint_id", "sample_rate_hz", "channels",
    };
    for (auto it = raw.begin(); it != raw.end(); ++it) {
        if (allowed.find(it.key()) == allowed.end()) throw std::runtime_error("unknown audio config field: " + it.key());
    }
    AudioConfig config;
    config.schema_version = raw.value("schema_version", 0);
    config.enabled = raw.value("enabled", false);
    config.required_in_formal = raw.value("required_in_formal", true);
    config.endpoint_id = raw.value("endpoint_id", std::string{});
    config.sample_rate_hz = raw.value("sample_rate_hz", 0U);
    config.channels = raw.value("channels", static_cast<std::uint16_t>(0));
    if (config.schema_version != kAudioConfigSchemaVersion) {
        throw std::runtime_error("unsupported audio config schema_version");
    }
    if (config.endpoint_id.size() > 2048) throw std::runtime_error("audio endpoint_id is too long");
    if (!config.endpoint_id.empty()) {
        std::string possible_index = config.endpoint_id;
        if (possible_index.size() >= 2 && possible_index.front() == '[' && possible_index.back() == ']') {
            possible_index = possible_index.substr(1, possible_index.size() - 2);
        }
        if (!possible_index.empty() &&
            std::all_of(possible_index.begin(), possible_index.end(), [](unsigned char character) {
                return character >= '0' && character <= '9';
            })) {
            throw std::runtime_error(
                "audio endpoint_id must be the full Windows endpoint ID, not a --list index; "
                "copy audio.json generated by AudioCaptureProbe");
        }
    }
    if (config.sample_rate_hz != 16'000 || config.channels != 1) {
        throw std::runtime_error("the first audio release requires 16000 Hz mono PCM16");
    }
    return config;
}

std::string serialize_audio_config(const AudioConfig& config) {
    return json{{"schema_version", config.schema_version}, {"enabled", config.enabled},
                {"required_in_formal", config.required_in_formal}, {"endpoint_id", config.endpoint_id},
                {"sample_rate_hz", config.sample_rate_hz}, {"channels", config.channels}}
               .dump(2) + "\n";
}

struct AudioRecorder::Impl {
    mutable std::mutex mutex;
    std::condition_variable ready_condition;
    std::thread worker;
    HANDLE stop_event = nullptr;
    bool ready = false;
    bool start_succeeded = false;
    AudioConfig config;
    std::filesystem::path session_directory;
    SessionClock clock;
    std::int64_t requested_start_elapsed_us = -1;
    std::int64_t requested_stop_elapsed_us = -1;
    AudioCaptureStatus status;
    AudioCaptureResult result;

    ~Impl() {
        if (stop_event != nullptr) CloseHandle(stop_event);
    }

    void announce_start(bool succeeded, const std::string& error = {}) {
        std::lock_guard<std::mutex> lock(mutex);
        ready = true;
        start_succeeded = succeeded;
        status.running = succeeded;
        if (!error.empty()) {
            status.failed = true;
            status.error = error;
        }
        ready_condition.notify_all();
    }

    std::uint64_t requested_duration_through(std::int64_t elapsed_us) const {
        if (requested_start_elapsed_us < 0 || elapsed_us <= requested_start_elapsed_us) return 0;
        return static_cast<std::uint64_t>(elapsed_us - requested_start_elapsed_us);
    }

    void publish_status(AudioCaptureResult* snapshot, std::int64_t elapsed_us) {
        update_duration_metrics(snapshot, requested_duration_through(elapsed_us),
                                config.sample_rate_hz);
        std::lock_guard<std::mutex> lock(mutex);
        status = *snapshot;
    }

    void write_manifest_noexcept() noexcept {
        try {
            AudioCaptureResult snapshot;
            std::int64_t start_requested = -1;
            std::int64_t stop_requested = -1;
            {
                std::lock_guard<std::mutex> lock(mutex);
                snapshot = result;
                start_requested = requested_start_elapsed_us;
                stop_requested = requested_stop_elapsed_us;
            }
            write_json_file(session_directory / "audio_manifest.json", {
                {"schema_version", kAudioManifestSchemaVersion},
                {"attempted", snapshot.attempted},
                {"capture_valid", snapshot.valid}, {"running", false},
                {"reconnecting", snapshot.reconnecting}, {"failed", snapshot.failed},
                {"header_finalized", snapshot.header_finalized},
                {"requested_endpoint_id", snapshot.requested_endpoint_id},
                {"actual_endpoint_id", snapshot.actual_endpoint_id},
                {"endpoint_id", snapshot.endpoint_id}, {"endpoint_name", snapshot.endpoint_name},
                {"sample_format", "pcm_s16le"}, {"sample_rate_hz", config.sample_rate_hz},
                {"channels", config.channels}, {"frames", snapshot.frames},
                {"captured_frames", snapshot.captured_frames}, {"gap_frames", snapshot.gap_frames},
                {"duration_us", snapshot.actual_duration_us},
                {"requested_duration_us", snapshot.requested_duration_us},
                {"start_request_elapsed_us", start_requested},
                {"stop_request_elapsed_us", stop_requested},
                {"actual_duration_us", snapshot.actual_duration_us},
                {"coverage_ratio", snapshot.coverage_ratio},
                {"first_elapsed_us", snapshot.first_elapsed_us}, {"last_elapsed_us", snapshot.last_elapsed_us},
                {"reconnect_attempts", snapshot.reconnect_attempts},
                {"reconnect_successes", snapshot.reconnect_successes},
                {"reconnect_failures", snapshot.reconnect_failures},
                {"reconnect_gap_count", snapshot.reconnect_gap_count},
                {"reconnect_gap_duration_us", snapshot.reconnect_gap_duration_us},
                {"discontinuities", snapshot.discontinuities}, {"timestamp_errors", snapshot.timestamp_errors},
                {"startup_discontinuities_ignored", snapshot.startup_discontinuities_ignored},
                {"silent_packets", snapshot.silent_packets}, {"peak_level", snapshot.peak_level},
                {"signal_detected", audio_signal_detected(snapshot.peak_level)},
                {"overall_rms", snapshot.overall_rms},
                {"activity_window_count", snapshot.activity_window_count},
                {"active_window_count", snapshot.active_window_count},
                {"active_duration_ms", snapshot.active_duration_ms},
                {"active_fraction", snapshot.active_fraction},
                {"sustained_audio_activity_detected", snapshot.speech_activity_detected},
                {"speech_activity_detected", snapshot.speech_activity_detected},
                {"last_reconnect_error", snapshot.last_reconnect_error},
                {"terminal_error", snapshot.terminal_error}, {"error", snapshot.error},
            });
        } catch (...) {
        }
    }

    void run() noexcept {
        bool announced = false;
        bool capture_completed = false;
        bool header_written = false;
        std::fstream wav;
        std::ofstream timing;
        std::unique_ptr<ComApartment> com;
        std::unique_ptr<WasapiCaptureSession> capture_session;
        AudioCaptureResult local;
        local.attempted = true;
        local.requested_endpoint_id = config.endpoint_id;
        std::uint64_t data_bytes = 0;
        AudioActivityAccumulator activity(config.sample_rate_hz, config.channels);
        std::vector<std::int16_t> silence;
        bool first_packet_after_reconnect = false;

        const auto set_terminal_error = [&](const std::string& message) {
            local.failed = true;
            local.valid = false;
            if (local.terminal_error.empty()) local.terminal_error = message;
            else if (local.terminal_error.find(message) == std::string::npos) {
                local.terminal_error += "; " + message;
            }
            local.error = local.terminal_error;
        };
        const auto publish = [&] {
            copy_activity_metrics(activity.metrics(), &local);
            publish_status(&local, clock.now().elapsed_us);
        };
        const auto append_gap_silence = [&](std::uint64_t frames) {
            constexpr std::uint64_t kSilenceChunkFrames = 4'096;
            constexpr std::uint64_t kMaximumWavDataBytes =
                std::numeric_limits<std::uint32_t>::max() - 36U;
            const auto block_align =
                static_cast<std::uint64_t>(config.channels) * sizeof(std::int16_t);
            if (data_bytes > kMaximumWavDataBytes ||
                frames > (kMaximumWavDataBytes - data_bytes) / block_align) {
                throw std::runtime_error("audio reconnect gap exceeds the RIFF 4 GiB limit");
            }
            std::uint64_t remaining = frames;
            while (remaining > 0) {
                const auto chunk_frames = std::min(remaining, kSilenceChunkFrames);
                silence.assign(static_cast<std::size_t>(chunk_frames) * config.channels, 0);
                wav.write(reinterpret_cast<const char*>(silence.data()),
                          static_cast<std::streamsize>(silence.size() *
                                                       sizeof(std::int16_t)));
                if (!wav) throw std::runtime_error("audio.wav gap write failed");
                activity.observe_pcm16(nullptr, chunk_frames);
                remaining -= chunk_frames;
            }
            const auto bytes = frames * block_align;
            data_bytes += bytes;
            local.gap_frames += frames;
            local.frames = local.captured_frames + local.gap_frames;
        };

        try {
            wav.open(session_directory / "audio.wav",
                     std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
            if (!wav) throw std::runtime_error("cannot create audio.wav");
            write_wav_header(wav, config, 0);
            if (!wav) throw std::runtime_error("cannot write initial audio.wav header");
            header_written = true;
            timing.open(session_directory / "audio_timing.jsonl", std::ios::binary | std::ios::trunc);
            if (!timing) throw std::runtime_error("cannot create audio_timing.jsonl");

            com = std::make_unique<ComApartment>();
            std::pair<std::string, std::string> identity;
            capture_session =
                start_capture_session(config, config.endpoint_id, {}, &identity);
            local.actual_endpoint_id = identity.first;
            local.endpoint_id = local.actual_endpoint_id;
            local.endpoint_name = identity.second;
            if (local.actual_endpoint_id.empty()) {
                throw std::runtime_error(
                    "Windows returned an empty audio endpoint identity");
            }

            local.running = true;
            publish();
            announce_start(true);
            announced = true;

            std::uint64_t next_anchor_frame = 0;
            bool stopping = false;
            while (!stopping) {
                try {
                    const HANDLE events[] = {stop_event, capture_session->event};
                    const DWORD wait =
                        WaitForMultipleObjects(2, events, FALSE, kWaitTimeoutMs);
                    if (wait == WAIT_OBJECT_0) stopping = true;
                    else if (wait != WAIT_OBJECT_0 + 1 && wait != WAIT_TIMEOUT) {
                        throw std::runtime_error("WASAPI event wait failed");
                    }

                    UINT32 packet_frames = 0;
                    require_hresult(
                        capture_session->capture->GetNextPacketSize(&packet_frames),
                        "IAudioCaptureClient::GetNextPacketSize");
                    while (packet_frames > 0) {
                        BYTE* bytes = nullptr;
                        UINT32 frames = 0;
                        DWORD flags = 0;
                        UINT64 device_position = 0;
                        UINT64 qpc_position = 0;
                        require_hresult(
                            capture_session->capture->GetBuffer(
                                &bytes, &frames, &flags, &device_position, &qpc_position),
                            "IAudioCaptureClient::GetBuffer");
                        CaptureBufferGuard buffer(capture_session->capture.Get(), frames);

                        const auto timestamp = clock.from_qpc_100ns(qpc_position);
                        std::int64_t observed_gap_us = 0;
                        std::uint64_t inserted_gap_frames = 0;
                        if (first_packet_after_reconnect && local.last_elapsed_us >= 0) {
                            if ((flags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR) != 0) {
                                ++local.timestamp_errors;
                                throw std::runtime_error(
                                    "reconnected audio packet has an invalid QPC timestamp");
                            }
                            if (timestamp.elapsed_us < local.last_elapsed_us) {
                                ++local.timestamp_errors;
                                throw std::runtime_error(
                                    "reconnected audio QPC timestamp moved backwards");
                            }
                            observed_gap_us = timestamp.elapsed_us - local.last_elapsed_us;
                            inserted_gap_frames =
                                audio_frames_for_duration_us(observed_gap_us,
                                                             config.sample_rate_hz);
                            append_gap_silence(inserted_gap_frames);
                            ++local.reconnect_gap_count;
                        }

                        const auto packet_start_frame = local.frames;
                        const auto sample_count =
                            static_cast<std::size_t>(frames) * config.channels;
                        const auto packet_bytes =
                            static_cast<std::uint64_t>(sample_count * sizeof(std::int16_t));
                        constexpr std::uint64_t kMaximumWavDataBytes =
                            std::numeric_limits<std::uint32_t>::max() - 36U;
                        if (data_bytes > kMaximumWavDataBytes ||
                            packet_bytes > kMaximumWavDataBytes - data_bytes) {
                            throw std::runtime_error(
                                "audio.wav exceeded the RIFF 4 GiB limit");
                        }
                        if ((flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || bytes == nullptr) {
                            local.recent_peak_level = 0.0;
                            silence.assign(sample_count, 0);
                            wav.write(reinterpret_cast<const char*>(silence.data()),
                                      static_cast<std::streamsize>(
                                          silence.size() * sizeof(std::int16_t)));
                            ++local.silent_packets;
                            activity.observe_pcm16(nullptr, frames);
                        } else {
                            wav.write(reinterpret_cast<const char*>(bytes),
                                      static_cast<std::streamsize>(packet_bytes));
                            const auto* samples =
                                reinterpret_cast<const std::int16_t*>(bytes);
                            double packet_peak = 0.0;
                            for (std::size_t index = 0; index < sample_count; ++index) {
                                const auto magnitude =
                                    std::abs(static_cast<int>(samples[index]));
                                packet_peak =
                                    std::max(packet_peak,
                                             static_cast<double>(magnitude) / 32768.0);
                            }
                            local.peak_level = std::max(local.peak_level, packet_peak);
                            local.recent_peak_level = packet_peak;
                            activity.observe_pcm16(samples, frames);
                        }
                        local.level_updated_tick_ms = GetTickCount64();
                        if (!wav) throw std::runtime_error("audio.wav write failed");

                        if ((flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) != 0) {
                            if (packet_start_frame == 0 || first_packet_after_reconnect) {
                                ++local.startup_discontinuities_ignored;
                            } else {
                                ++local.discontinuities;
                            }
                        }
                        if ((flags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR) != 0) {
                            ++local.timestamp_errors;
                        }
                        if (local.first_elapsed_us < 0) {
                            local.first_elapsed_us = timestamp.elapsed_us;
                        }
                        local.last_elapsed_us =
                            timestamp.elapsed_us +
                            static_cast<std::int64_t>(frames) * 1'000'000LL /
                                config.sample_rate_hz;
                        local.captured_frames += frames;
                        local.frames = local.captured_frames + local.gap_frames;
                        data_bytes += packet_bytes;

                        if (packet_start_frame >= next_anchor_frame || flags != 0 ||
                            first_packet_after_reconnect) {
                            auto recorded_flags = packet_flags(flags);
                            json anchor = {
                                {"seq", packet_start_frame / config.sample_rate_hz},
                                {"sample_index", packet_start_frame},
                                {"device_position", device_position},
                                {"qpc_100ns", qpc_position},
                                {"t_ms", timestamp.epoch_ms},
                                {"elapsed_us", timestamp.elapsed_us},
                            };
                            if (first_packet_after_reconnect) {
                                recorded_flags.push_back("reconnected");
                                if (inserted_gap_frames > 0) {
                                    recorded_flags.push_back("gap_silence_inserted");
                                }
                                anchor["kind"] = "reconnect_gap";
                                anchor["reconnect_ordinal"] = local.reconnect_successes;
                                anchor["observed_gap_us"] = observed_gap_us;
                                anchor["gap_frames"] = inserted_gap_frames;
                                anchor["gap_duration_us"] =
                                    audio_duration_us_for_frames(
                                        inserted_gap_frames, config.sample_rate_hz);
                                anchor["endpoint_id"] = local.endpoint_id;
                            }
                            anchor["flags"] = std::move(recorded_flags);
                            timing << anchor.dump() << '\n';
                            timing.flush();
                            if (!timing) {
                                throw std::runtime_error(
                                    "audio_timing.jsonl write failed");
                            }
                            next_anchor_frame =
                                packet_start_frame + config.sample_rate_hz;
                        }

                        first_packet_after_reconnect = false;
                        require_hresult(buffer.release(),
                                        "IAudioCaptureClient::ReleaseBuffer");
                        require_hresult(
                            capture_session->capture->GetNextPacketSize(&packet_frames),
                            "IAudioCaptureClient::GetNextPacketSize");
                        publish();
                    }
                } catch (const HResultError& error) {
                    if (error.result() != AUDCLNT_E_DEVICE_INVALIDATED) throw;
                    const std::string invalidation_error = error.what();
                    if (stopping ||
                        WaitForSingleObject(stop_event, 0) == WAIT_OBJECT_0) {
                        throw std::runtime_error(
                            invalidation_error +
                            "; audio endpoint was invalidated while stopping");
                    }

                    local.reconnecting = true;
                    local.last_reconnect_error = invalidation_error;
                    capture_session.reset();
                    publish();

                    bool reconnected = false;
                    for (const auto backoff_ms : kAudioReconnectBackoffMs) {
                        const DWORD backoff_wait =
                            WaitForSingleObject(stop_event, backoff_ms);
                        if (backoff_wait == WAIT_OBJECT_0) {
                            throw std::runtime_error(
                                invalidation_error +
                                "; audio capture stopped while reconnecting the invalidated endpoint");
                        }
                        if (backoff_wait != WAIT_TIMEOUT) {
                            throw std::runtime_error(
                                invalidation_error +
                                "; audio reconnect backoff wait failed");
                        }

                        ++local.reconnect_attempts;
                        publish();
                        try {
                            std::pair<std::string, std::string> reconnected_identity;
                            auto replacement = start_capture_session(
                                config, local.actual_endpoint_id,
                                local.actual_endpoint_id,
                                &reconnected_identity);
                            capture_session = std::move(replacement);
                            ++local.reconnect_successes;
                            local.reconnecting = false;
                            first_packet_after_reconnect = true;
                            publish();
                            reconnected = true;
                            break;
                        } catch (const std::exception& reconnect_error) {
                            ++local.reconnect_failures;
                            local.last_reconnect_error = reconnect_error.what();
                            publish();
                        }
                    }
                    if (!reconnected) {
                        throw std::runtime_error(
                            invalidation_error +
                            "; audio endpoint remained unavailable after 5 reconnect attempts; "
                            "last error: " +
                            local.last_reconnect_error);
                    }
                }
            }
            capture_session->stop_checked();
            capture_session.reset();
            timing.flush();
            if (!timing) throw std::runtime_error("cannot flush audio_timing.jsonl");
            copy_activity_metrics(activity.metrics(), &local);
            capture_completed = true;
        } catch (const std::exception& error) {
            set_terminal_error(error.what());
            if (!announced) {
                announce_start(false, local.error);
                announced = true;
            }
        }
        capture_session.reset();
        if (timing.is_open()) {
            timing.flush();
            if (!timing) set_terminal_error("cannot finalize audio_timing.jsonl");
            timing.close();
        }
        if (wav.is_open() && header_written) {
            try {
                finalize_wav(wav, config, data_bytes);
                local.header_finalized = true;
            } catch (const std::exception& error) {
                set_terminal_error(error.what());
            }
        }
        if (wav.is_open()) wav.close();
        com.reset();
        copy_activity_metrics(activity.metrics(), &local);
        local.reconnecting = false;
        local.running = false;
        update_duration_metrics(&local,
                                requested_duration_through(clock.now().elapsed_us),
                                config.sample_rate_hz);
        local.valid = capture_completed && !local.failed && local.header_finalized &&
                      local.frames > 0 && local.discontinuities == 0 &&
                      local.timestamp_errors == 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            result = local;
            status = local;
        }
        write_manifest_noexcept();
    }
};

AudioRecorder::AudioRecorder() : impl_(std::make_unique<Impl>()) {}

AudioRecorder::~AudioRecorder() { (void)stop(); }

bool AudioRecorder::start(const AudioConfig& config, const std::filesystem::path& session_directory,
                          const SessionClock& clock, std::string* error) {
    if (impl_->worker.joinable()) {
        if (error != nullptr) *error = "audio recorder is already active";
        return false;
    }
    if (!config.enabled || !clock.started() || config.sample_rate_hz != 16'000 || config.channels != 1) {
        if (error != nullptr) *error = "audio recorder configuration is not ready";
        return false;
    }
    std::filesystem::create_directories(session_directory);
    impl_->config = config;
    impl_->session_directory = session_directory;
    impl_->clock = clock;
    impl_->requested_start_elapsed_us = clock.now().elapsed_us;
    impl_->requested_stop_elapsed_us = -1;
    impl_->ready = false;
    impl_->start_succeeded = false;
    impl_->status = {};
    impl_->result = {};
    impl_->stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (impl_->stop_event == nullptr) {
        if (error != nullptr) *error = "cannot create audio stop event";
        return false;
    }
    impl_->worker = std::thread([implementation = impl_.get()] { implementation->run(); });
    std::unique_lock<std::mutex> lock(impl_->mutex);
    const bool ready = impl_->ready_condition.wait_for(lock, std::chrono::milliseconds(kStartTimeoutMs),
                                                       [this] { return impl_->ready; });
    const bool succeeded = ready && impl_->start_succeeded;
    const std::string failure = ready ? impl_->status.error : "audio recorder startup timed out";
    lock.unlock();
    if (!succeeded) {
        SetEvent(impl_->stop_event);
        if (impl_->worker.joinable()) impl_->worker.join();
        CloseHandle(impl_->stop_event);
        impl_->stop_event = nullptr;
        if (error != nullptr) *error = failure;
    }
    return succeeded;
}

AudioCaptureResult AudioRecorder::stop() {
    if (impl_ == nullptr) return {};
    std::int64_t requested_stop_elapsed_us = -1;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (impl_->requested_start_elapsed_us >= 0) {
            if (impl_->requested_stop_elapsed_us < 0) {
                impl_->requested_stop_elapsed_us = impl_->clock.now().elapsed_us;
            }
            requested_stop_elapsed_us = impl_->requested_stop_elapsed_us;
        }
    }
    if (impl_->worker.joinable()) {
        if (impl_->stop_event != nullptr) SetEvent(impl_->stop_event);
        impl_->worker.join();
    }
    if (impl_->stop_event != nullptr) {
        CloseHandle(impl_->stop_event);
        impl_->stop_event = nullptr;
    }
    AudioCaptureResult snapshot;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        snapshot = impl_->result;
        if (snapshot.attempted && requested_stop_elapsed_us >= 0) {
            update_duration_metrics(
                &snapshot,
                impl_->requested_duration_through(requested_stop_elapsed_us),
                impl_->config.sample_rate_hz);
            impl_->result = snapshot;
            impl_->status = snapshot;
        }
    }
    if (snapshot.attempted) impl_->write_manifest_noexcept();
    return snapshot;
}

AudioCaptureStatus AudioRecorder::status() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->status;
}

bool AudioRecorder::running() const { return status().running; }

std::vector<AudioEndpoint> AudioRecorder::enumerate_input_endpoints(std::string* error) {
    std::vector<AudioEndpoint> endpoints;
    try {
        ComApartment com;
        ComPtr<IMMDeviceEnumerator> enumerator;
        require_hresult(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                         IID_PPV_ARGS(&enumerator)), "CoCreateInstance(MMDeviceEnumerator)");
        std::string default_id;
        ComPtr<IMMDevice> default_device;
        if (SUCCEEDED(enumerator->GetDefaultAudioEndpoint(eCapture, eCommunications, &default_device))) {
            default_id = device_identity(default_device.Get()).first;
        }
        ComPtr<IMMDeviceCollection> collection;
        require_hresult(enumerator->EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE, &collection),
                        "EnumAudioEndpoints");
        UINT count = 0;
        require_hresult(collection->GetCount(&count), "IMMDeviceCollection::GetCount");
        for (UINT index = 0; index < count; ++index) {
            ComPtr<IMMDevice> device;
            require_hresult(collection->Item(index, &device), "IMMDeviceCollection::Item");
            const auto identity = device_identity(device.Get());
            endpoints.push_back({identity.first, identity.second, identity.first == default_id});
        }
    } catch (const std::exception& caught) {
        if (error != nullptr) *error = caught.what();
        endpoints.clear();
    }
    return endpoints;
}

}  // namespace adaptive
