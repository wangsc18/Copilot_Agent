#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace adaptive {

constexpr int kProfileSchemaVersion = 1;
constexpr int kSessionSchemaVersion = 1;
constexpr std::size_t kMaxControlChannels = 128;
constexpr std::size_t kMaxStateChannels = 256;
constexpr std::size_t kMaxSourceCandidates = 8;

enum class ChannelKind {
    Continuous,
    Latched,
    CommandPhase,
};

struct SourceCandidate {
    std::string path;
    int array_index = -1;
};

struct RawRange {
    double minimum = 0.0;
    double maximum = 1.0;
    double neutral = 0.0;
    double deadband = 0.01;
};

struct Normalization {
    double output_minimum = 0.0;
    double output_maximum = 1.0;
    bool invert = false;
};

struct CalibrationSpec {
    double minimum_span = 0.5;
    std::string expected_direction = "increasing";
    double crosstalk_tolerance = 0.25;
    bool enforce_crosstalk = false;
    bool require_short_press = false;
    bool require_hold = false;
};

struct ControlDefinition {
    std::string name;
    std::string label;
    ChannelKind kind = ChannelKind::Continuous;
    std::vector<SourceCandidate> sources;
    RawRange raw;
    Normalization normalization;
    CalibrationSpec calibration;
};

struct StateDefinition {
    std::string name;
    std::string label;
    bool required = false;
    std::vector<SourceCandidate> sources;
};

struct AircraftMatch {
    int xplane_major = 11;
    std::vector<std::string> acf_filenames;
    std::vector<std::string> acf_path_suffixes;
    std::vector<std::string> icao_codes;
};

struct SamplingConfig {
    int control_hz = 20;
    int state_hz = 5;
    int max_gap_periods = 3;
};

struct Profile {
    int schema_version = kProfileSchemaVersion;
    std::string profile_id;
    std::string display_name;
    std::string status;
    AircraftMatch aircraft_match;
    SamplingConfig sampling;
    std::vector<ControlDefinition> controls;
    std::vector<StateDefinition> states;
    std::filesystem::path source_path;
    std::string source_text;
    std::string sha256;

    bool approved() const { return status == "approved"; }
};

struct AircraftIdentity {
    int xplane_major = 0;
    int xplane_minor = 0;
    std::string acf_filename;
    std::string acf_relative_path;
    std::string icao;
    std::string description;
    std::string fingerprint;
};

struct SiteConfig {
    int schema_version = 1;
    std::string site_id;
    std::string station_id;
    std::string hardware_profile_id;

    bool configured() const;
};

struct TrainingSubject {
    std::string id;
    std::string label;
    std::string task_text;
};

struct EventType {
    std::string id;
    std::string label;
};

struct Catalogs {
    std::vector<TrainingSubject> training_subjects;
    std::vector<EventType> event_types;
};

std::string channel_kind_name(ChannelKind kind);

}  // namespace adaptive

