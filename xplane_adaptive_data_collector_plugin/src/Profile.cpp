#include "Profile.h"

#include "Sha256.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace adaptive {
namespace {

using json = nlohmann::json;

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open file: " + path.string());
    std::ostringstream out;
    out << input.rdbuf();
    if (!input.good() && !input.eof()) throw std::runtime_error("cannot read file: " + path.string());
    return out.str();
}

void reject_unknown(const json& object, const std::set<std::string>& allowed, const std::string& where) {
    if (!object.is_object()) throw std::runtime_error(where + " must be an object");
    for (auto it = object.begin(); it != object.end(); ++it) {
        if (allowed.count(it.key()) == 0) throw std::runtime_error(where + " has unknown field: " + it.key());
    }
}

template <typename T>
T required(const json& object, const char* key, const std::string& where) {
    if (!object.contains(key)) throw std::runtime_error(where + " is missing " + key);
    try {
        return object.at(key).get<T>();
    } catch (const json::exception& error) {
        throw std::runtime_error(where + "." + key + " has invalid type: " + error.what());
    }
}

template <typename T>
T optional(const json& object, const char* key, T fallback, const std::string& where) {
    if (!object.contains(key)) return fallback;
    try {
        return object.at(key).get<T>();
    } catch (const json::exception& error) {
        throw std::runtime_error(where + "." + key + " has invalid type: " + error.what());
    }
}

bool valid_identifier(const std::string& value) {
    if (value.empty() || value.size() > 96) return false;
    if (!(std::isalpha(static_cast<unsigned char>(value[0])) || value[0] == '_')) return false;
    return std::all_of(value.begin() + 1, value.end(), [](char c) {
        const auto byte = static_cast<unsigned char>(c);
        return std::isalnum(byte) != 0 || c == '_' || c == '-' || c == '.';
    });
}

void validate_text(const std::string& value, const std::string& where, std::size_t maximum = 512) {
    if (value.empty() || value.size() > maximum || value.find('\0') != std::string::npos ||
        value.find('\n') != std::string::npos || value.find('\r') != std::string::npos) {
        throw std::runtime_error(where + " is empty, too long, or contains a line break");
    }
}

std::vector<std::string> string_list(const json& object, const char* key, const std::string& where) {
    if (!object.contains(key)) return {};
    if (!object.at(key).is_array()) throw std::runtime_error(where + "." + key + " must be an array");
    std::vector<std::string> out;
    for (const auto& item : object.at(key)) {
        if (!item.is_string()) throw std::runtime_error(where + "." + key + " must contain strings");
        auto value = item.get<std::string>();
        validate_text(value, where + "." + key);
        out.push_back(std::move(value));
    }
    return out;
}

ChannelKind parse_kind(const std::string& value, const std::string& where) {
    if (value == "continuous") return ChannelKind::Continuous;
    if (value == "latched") return ChannelKind::Latched;
    if (value == "command_phase") return ChannelKind::CommandPhase;
    throw std::runtime_error(where + " must be continuous, latched, or command_phase");
}

std::vector<SourceCandidate> parse_sources(const json& value, const std::string& where) {
    if (!value.is_array() || value.empty() || value.size() > kMaxSourceCandidates) {
        throw std::runtime_error(where + " must contain 1-8 candidates");
    }
    std::vector<SourceCandidate> out;
    std::set<std::pair<std::string, int>> unique;
    for (std::size_t index = 0; index < value.size(); ++index) {
        const auto& raw = value.at(index);
        const std::string item_where = where + "[" + std::to_string(index) + "]";
        reject_unknown(raw, {"path", "array_index"}, item_where);
        SourceCandidate item;
        item.path = required<std::string>(raw, "path", item_where);
        item.array_index = optional<int>(raw, "array_index", -1, item_where);
        validate_text(item.path, item_where + ".path");
        if (item.array_index < -1 || item.array_index > 1023) {
            throw std::runtime_error(item_where + ".array_index must be -1 or 0-1023");
        }
        if (!unique.emplace(item.path, item.array_index).second) {
            throw std::runtime_error(where + " contains a duplicate candidate");
        }
        out.push_back(std::move(item));
    }
    return out;
}

ControlDefinition parse_control(const json& raw, std::size_t index) {
    const std::string where = "controls[" + std::to_string(index) + "]";
    reject_unknown(raw, {"name", "label", "kind", "sources", "raw", "normalization", "calibration"}, where);
    ControlDefinition out;
    out.name = required<std::string>(raw, "name", where);
    out.label = required<std::string>(raw, "label", where);
    out.kind = parse_kind(required<std::string>(raw, "kind", where), where + ".kind");
    out.sources = parse_sources(raw.at("sources"), where + ".sources");
    if (!valid_identifier(out.name)) throw std::runtime_error(where + ".name is not a valid identifier");
    validate_text(out.label, where + ".label", 160);

    if (out.kind == ChannelKind::CommandPhase) {
        for (const auto& source : out.sources) {
            if (source.array_index != -1) throw std::runtime_error(where + " command source cannot have array_index");
        }
        out.raw = {0.0, 4.0, 0.0, 0.0};
        out.normalization = {0.0, 4.0, false};
    } else {
        if (!raw.contains("raw") || !raw.contains("normalization")) {
            throw std::runtime_error(where + " dataref channel requires raw and normalization");
        }
        const auto& range = raw.at("raw");
        reject_unknown(range, {"min", "max", "neutral", "deadband"}, where + ".raw");
        out.raw.minimum = required<double>(range, "min", where + ".raw");
        out.raw.maximum = required<double>(range, "max", where + ".raw");
        out.raw.neutral = required<double>(range, "neutral", where + ".raw");
        out.raw.deadband = required<double>(range, "deadband", where + ".raw");
        const auto& normalization = raw.at("normalization");
        reject_unknown(normalization, {"output_min", "output_max", "invert"}, where + ".normalization");
        out.normalization.output_minimum = required<double>(normalization, "output_min", where + ".normalization");
        out.normalization.output_maximum = required<double>(normalization, "output_max", where + ".normalization");
        out.normalization.invert = optional<bool>(normalization, "invert", false, where + ".normalization");
        const double values[] = {out.raw.minimum, out.raw.maximum, out.raw.neutral, out.raw.deadband,
                                 out.normalization.output_minimum, out.normalization.output_maximum};
        for (const double value : values) if (!std::isfinite(value)) throw std::runtime_error(where + " contains non-finite range data");
        if (!(out.raw.minimum < out.raw.maximum) || out.raw.neutral < out.raw.minimum ||
            out.raw.neutral > out.raw.maximum || out.raw.deadband < 0.0 ||
            !(out.normalization.output_minimum < out.normalization.output_maximum)) {
            throw std::runtime_error(where + " has an invalid raw or normalization range");
        }
    }

    if (raw.contains("calibration")) {
        const auto& calibration = raw.at("calibration");
        reject_unknown(calibration, {"min_span", "direction", "crosstalk_tolerance", "enforce_crosstalk",
                                     "require_short_press", "require_hold"}, where + ".calibration");
        out.calibration.minimum_span = optional<double>(calibration, "min_span", out.calibration.minimum_span, where + ".calibration");
        out.calibration.expected_direction = optional<std::string>(calibration, "direction", out.calibration.expected_direction, where + ".calibration");
        out.calibration.crosstalk_tolerance = optional<double>(calibration, "crosstalk_tolerance", out.calibration.crosstalk_tolerance, where + ".calibration");
        out.calibration.enforce_crosstalk = optional<bool>(calibration, "enforce_crosstalk", false, where + ".calibration");
        out.calibration.require_short_press = optional<bool>(calibration, "require_short_press", false, where + ".calibration");
        out.calibration.require_hold = optional<bool>(calibration, "require_hold", false, where + ".calibration");
    }
    if (out.calibration.minimum_span < 0.0 || out.calibration.crosstalk_tolerance < 0.0 ||
        (out.calibration.expected_direction != "increasing" && out.calibration.expected_direction != "decreasing")) {
        throw std::runtime_error(where + " has invalid calibration settings");
    }
    return out;
}

StateDefinition parse_state(const json& raw, std::size_t index) {
    const std::string where = "states[" + std::to_string(index) + "]";
    reject_unknown(raw, {"name", "label", "required", "sources"}, where);
    StateDefinition out;
    out.name = required<std::string>(raw, "name", where);
    out.label = required<std::string>(raw, "label", where);
    out.required = optional<bool>(raw, "required", false, where);
    out.sources = parse_sources(raw.at("sources"), where + ".sources");
    if (!valid_identifier(out.name)) throw std::runtime_error(where + ".name is not a valid identifier");
    validate_text(out.label, where + ".label", 160);
    return out;
}

std::string lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    return value;
}

std::string normalized_path(std::string value) {
    std::replace(value.begin(), value.end(), '\\', '/');
    return lower_ascii(std::move(value));
}

bool includes_ci(const std::vector<std::string>& values, const std::string& expected) {
    const auto needle = lower_ascii(expected);
    return std::any_of(values.begin(), values.end(), [&](const std::string& item) {
        return lower_ascii(item) == needle;
    });
}

bool suffix_matches(const std::vector<std::string>& suffixes, const std::string& path) {
    const auto normalized = normalized_path(path);
    return std::any_of(suffixes.begin(), suffixes.end(), [&](const std::string& suffix) {
        const auto candidate = normalized_path(suffix);
        return normalized.size() >= candidate.size() &&
               normalized.compare(normalized.size() - candidate.size(), candidate.size(), candidate) == 0;
    });
}

template <typename Item>
std::vector<Item> load_catalog_items(const std::filesystem::path& path, const char* key) {
    const auto raw = json::parse(read_text(path));
    reject_unknown(raw, {"schema_version", key}, path.filename().string());
    if (required<int>(raw, "schema_version", path.filename().string()) != 1) {
        throw std::runtime_error(path.string() + " has unsupported schema_version");
    }
    if (!raw.contains(key) || !raw.at(key).is_array()) throw std::runtime_error(path.string() + " is missing an array");
    std::vector<Item> out;
    std::set<std::string> ids;
    for (std::size_t index = 0; index < raw.at(key).size(); ++index) {
        const auto& entry = raw.at(key).at(index);
        const std::string where = std::string(key) + "[" + std::to_string(index) + "]";
        if constexpr (std::is_same_v<Item, TrainingSubject>) {
            reject_unknown(entry, {"id", "label", "task_text"}, where);
            Item item{required<std::string>(entry, "id", where), required<std::string>(entry, "label", where),
                      required<std::string>(entry, "task_text", where)};
            if (!valid_identifier(item.id)) throw std::runtime_error(where + ".id is invalid");
            validate_text(item.label, where + ".label", 160);
            if (item.task_text.empty() || item.task_text.size() > 4096) throw std::runtime_error(where + ".task_text is invalid");
            if (!ids.insert(item.id).second) throw std::runtime_error(where + ".id is duplicated");
            out.push_back(std::move(item));
        } else {
            reject_unknown(entry, {"id", "label"}, where);
            Item item{required<std::string>(entry, "id", where), required<std::string>(entry, "label", where)};
            if (!valid_identifier(item.id)) throw std::runtime_error(where + ".id is invalid");
            validate_text(item.label, where + ".label", 160);
            if (!ids.insert(item.id).second) throw std::runtime_error(where + ".id is duplicated");
            out.push_back(std::move(item));
        }
    }
    if (out.empty()) throw std::runtime_error(path.string() + " must contain at least one item");
    return out;
}

}  // namespace

std::string channel_kind_name(ChannelKind kind) {
    if (kind == ChannelKind::Continuous) return "continuous";
    if (kind == ChannelKind::Latched) return "latched";
    return "command_phase";
}

bool SiteConfig::configured() const {
    const auto valid = [](const std::string& value) {
        return valid_identifier(value) && value.find("unconfigured") == std::string::npos;
    };
    return valid(site_id) && valid(station_id) && valid(hardware_profile_id);
}

Profile load_profile(const std::filesystem::path& path) {
    Profile out;
    out.source_path = path;
    out.source_text = read_text(path);
    out.sha256 = sha256_text(out.source_text);
    const auto raw = json::parse(out.source_text);
    reject_unknown(raw, {"profile_schema_version", "profile_id", "display_name", "status", "aircraft_match",
                         "sampling", "controls", "states"}, "profile");
    out.schema_version = required<int>(raw, "profile_schema_version", "profile");
    if (out.schema_version != kProfileSchemaVersion) throw std::runtime_error("unsupported profile_schema_version");
    out.profile_id = required<std::string>(raw, "profile_id", "profile");
    out.display_name = required<std::string>(raw, "display_name", "profile");
    out.status = required<std::string>(raw, "status", "profile");
    if (!valid_identifier(out.profile_id)) throw std::runtime_error("profile_id is invalid");
    validate_text(out.display_name, "display_name", 160);
    if (out.status != "draft" && out.status != "approved") throw std::runtime_error("status must be draft or approved");

    const auto& match = raw.at("aircraft_match");
    reject_unknown(match, {"xplane_major", "acf_filenames", "acf_path_suffixes", "icao"}, "aircraft_match");
    out.aircraft_match.xplane_major = required<int>(match, "xplane_major", "aircraft_match");
    out.aircraft_match.acf_filenames = string_list(match, "acf_filenames", "aircraft_match");
    out.aircraft_match.acf_path_suffixes = string_list(match, "acf_path_suffixes", "aircraft_match");
    out.aircraft_match.icao_codes = string_list(match, "icao", "aircraft_match");
    if (out.aircraft_match.xplane_major != 11) throw std::runtime_error("first release only supports xplane_major=11");
    if (out.approved() && out.aircraft_match.acf_filenames.empty() &&
        out.aircraft_match.acf_path_suffixes.empty() && out.aircraft_match.icao_codes.empty()) {
        throw std::runtime_error("approved profile requires at least one aircraft identifier");
    }

    const auto& sampling = raw.at("sampling");
    reject_unknown(sampling, {"control_hz", "state_hz", "max_gap_periods"}, "sampling");
    out.sampling.control_hz = required<int>(sampling, "control_hz", "sampling");
    out.sampling.state_hz = required<int>(sampling, "state_hz", "sampling");
    out.sampling.max_gap_periods = optional<int>(sampling, "max_gap_periods", 3, "sampling");
    if (out.sampling.control_hz < 10 || out.sampling.control_hz > 50 || out.sampling.state_hz < 2 ||
        out.sampling.state_hz > 50 || out.sampling.state_hz > out.sampling.control_hz ||
        out.sampling.max_gap_periods < 2 || out.sampling.max_gap_periods > 10) {
        throw std::runtime_error("sampling rates or max_gap_periods are invalid");
    }

    if (!raw.at("controls").is_array() || raw.at("controls").empty() || raw.at("controls").size() > kMaxControlChannels) {
        throw std::runtime_error("controls must contain 1-128 channels");
    }
    std::set<std::string> names;
    for (std::size_t index = 0; index < raw.at("controls").size(); ++index) {
        auto channel = parse_control(raw.at("controls").at(index), index);
        if (!names.insert(channel.name).second) throw std::runtime_error("duplicate channel name: " + channel.name);
        out.controls.push_back(std::move(channel));
    }
    if (!raw.at("states").is_array() || raw.at("states").size() > kMaxStateChannels) {
        throw std::runtime_error("states must be an array with at most 256 channels");
    }
    for (std::size_t index = 0; index < raw.at("states").size(); ++index) {
        auto state = parse_state(raw.at("states").at(index), index);
        if (!names.insert(state.name).second) throw std::runtime_error("duplicate channel/state name: " + state.name);
        out.states.push_back(std::move(state));
    }
    return out;
}

std::vector<Profile> load_profiles(const std::filesystem::path& directory, std::vector<std::string>* errors) {
    std::vector<Profile> out;
    if (!std::filesystem::exists(directory)) return out;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (!entry.is_regular_file() || lower_ascii(entry.path().extension().string()) != ".json") continue;
        try {
            out.push_back(load_profile(entry.path()));
        } catch (const std::exception& error) {
            if (errors != nullptr) errors->push_back(entry.path().filename().string() + ": " + error.what());
        }
    }
    std::sort(out.begin(), out.end(), [](const Profile& a, const Profile& b) { return a.profile_id < b.profile_id; });
    return out;
}

bool profile_matches_aircraft(const Profile& profile, const AircraftIdentity& aircraft) {
    const auto& match = profile.aircraft_match;
    if (match.xplane_major != aircraft.xplane_major) return false;
    if (!match.acf_filenames.empty() && !includes_ci(match.acf_filenames, aircraft.acf_filename)) return false;
    if (!match.acf_path_suffixes.empty() && !suffix_matches(match.acf_path_suffixes, aircraft.acf_relative_path)) return false;
    if (!match.icao_codes.empty() && !includes_ci(match.icao_codes, aircraft.icao)) return false;
    return true;
}

std::vector<std::size_t> matching_approved_profiles(const std::vector<Profile>& profiles,
                                                    const AircraftIdentity& aircraft) {
    std::vector<std::size_t> out;
    for (std::size_t index = 0; index < profiles.size(); ++index) {
        if (profiles[index].approved() && profile_matches_aircraft(profiles[index], aircraft)) out.push_back(index);
    }
    return out;
}

std::optional<std::size_t> profile_index_by_id(const std::vector<Profile>& profiles,
                                               std::string_view profile_id) {
    for (std::size_t index = 0; index < profiles.size(); ++index) {
        if (profiles[index].profile_id == profile_id) return index;
    }
    return std::nullopt;
}

std::optional<std::size_t> automatic_profile_index(const std::vector<Profile>& profiles,
                                                   const AircraftIdentity& aircraft) {
    const auto matches = matching_approved_profiles(profiles, aircraft);
    if (matches.size() == 1) return matches.front();
    const auto generic = profile_index_by_id(profiles, kGenericSurveyProfileId);
    if (generic.has_value() && profile_matches_aircraft(profiles[*generic], aircraft)) return generic;
    return std::nullopt;
}

SiteConfig load_site_config(const std::filesystem::path& path) {
    const auto raw = json::parse(read_text(path));
    reject_unknown(raw, {"schema_version", "site_id", "station_id", "hardware_profile_id"}, "site_config");
    SiteConfig out;
    out.schema_version = required<int>(raw, "schema_version", "site_config");
    out.site_id = required<std::string>(raw, "site_id", "site_config");
    out.station_id = required<std::string>(raw, "station_id", "site_config");
    out.hardware_profile_id = required<std::string>(raw, "hardware_profile_id", "site_config");
    if (out.schema_version != 1) throw std::runtime_error("unsupported site config schema_version");
    return out;
}

Catalogs load_catalogs(const std::filesystem::path& training_path, const std::filesystem::path& event_path) {
    Catalogs out;
    out.training_subjects = load_catalog_items<TrainingSubject>(training_path, "subjects");
    out.event_types = load_catalog_items<EventType>(event_path, "events");
    return out;
}

}  // namespace adaptive
