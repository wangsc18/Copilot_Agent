#pragma once

#include "AudioCapture.h"

#include <functional>
#include <memory>

namespace adaptive {

class MicrophonePanel {
public:
    using SaveEndpoint = std::function<bool(const std::string&, std::string*)>;
    using RecordingStatus = std::function<AudioCaptureStatus()>;

    MicrophonePanel();
    ~MicrophonePanel();
    void open(const AudioConfig& config, SaveEndpoint save, RecordingStatus recording_status);
    void stop_test();
    void close();
    void pump();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace adaptive
