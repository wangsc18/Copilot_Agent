#include "XPlaneMoviePreferences.h"

#include <windows.h>

#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace adaptive::manager {
namespace {

struct Setting {
    std::string key;
    std::string value;
};

std::array<Setting, 3> managed_settings() {
    return {{
        {"_movie_dx", std::to_string(kManagedMovieWidthPx)},
        {"_movie_framerate", std::to_string(kManagedMovieFrameRateHz) + ".000000"},
        {"_time_compression", std::to_string(kManagedMovieTimeCompression)},
    }};
}

std::string path_text(const std::filesystem::path& path) { return path.u8string(); }

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read X-Plane preferences: " + path_text(path));
    std::ostringstream output;
    output << input.rdbuf();
    if (!input.good() && !input.eof()) {
        throw std::runtime_error("failed while reading X-Plane preferences: " + path_text(path));
    }
    return output.str();
}

void write_text_atomic(const std::filesystem::path& path, const std::string& text) {
    const auto temporary = std::filesystem::path(path.wstring() + L".copilot.tmp");
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("cannot create temporary preferences file");
        output.write(text.data(), static_cast<std::streamsize>(text.size()));
        output.flush();
        if (!output) throw std::runtime_error("cannot write temporary preferences file");
    }
    if (!MoveFileExW(temporary.c_str(), path.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const auto error = GetLastError();
        DeleteFileW(temporary.c_str());
        throw std::runtime_error("cannot atomically replace X-Plane preferences (Win32=" +
                                 std::to_string(error) + ")");
    }
}

bool key_matches(std::string_view line, std::string_view key) {
    const auto first = line.find_first_not_of(" \t");
    if (first == std::string_view::npos || line.substr(first, key.size()) != key) return false;
    const auto end = first + key.size();
    return end == line.size() || line[end] == ' ' || line[end] == '\t' || line[end] == '\r';
}

bool managed_value_matches(std::string_view line, const Setting& setting) {
    if (!key_matches(line, setting.key)) return false;
    auto cursor = line.find_first_not_of(" \t");
    cursor += setting.key.size();
    cursor = line.find_first_not_of(" \t", cursor);
    if (cursor == std::string_view::npos) return false;
    const auto end = line.find_last_not_of(" \t");
    if (end == std::string_view::npos) return false;
    const std::string value(line.substr(cursor, end - cursor + 1));
    if (value == setting.value) return true;
    try {
        std::size_t actual_end = 0;
        std::size_t expected_end = 0;
        const auto actual = std::stod(value, &actual_end);
        const auto expected = std::stod(setting.value, &expected_end);
        return actual_end == value.size() && expected_end == setting.value.size() &&
               std::isfinite(actual) && std::abs(actual - expected) < 1e-9;
    } catch (const std::exception&) {
        return false;
    }
}

std::string configure_text(const std::string& original) {
    const auto settings = managed_settings();
    std::array<bool, 3> found{};
    std::string output;
    output.reserve(original.size() + 96);
    std::size_t cursor = 0;
    while (cursor < original.size()) {
        const auto newline = original.find('\n', cursor);
        const auto segment_end = newline == std::string::npos ? original.size() : newline + 1;
        auto content_end = newline == std::string::npos ? segment_end : newline;
        if (content_end > cursor && original[content_end - 1] == '\r') --content_end;
        const std::string_view line(original.data() + cursor, content_end - cursor);
        bool replaced = false;
        for (std::size_t index = 0; index < settings.size(); ++index) {
            if (!key_matches(line, settings[index].key)) continue;
            const auto first = line.find_first_not_of(" \t");
            output.append(line.substr(0, first));
            output += settings[index].key;
            output.push_back(' ');
            output += settings[index].value;
            output.append(original, content_end, segment_end - content_end);
            found[index] = true;
            replaced = true;
            break;
        }
        if (!replaced) output.append(original, cursor, segment_end - cursor);
        cursor = segment_end;
    }
    const std::string_view newline = original.find("\r\n") != std::string::npos ? "\r\n" : "\n";
    for (std::size_t index = 0; index < settings.size(); ++index) {
        if (found[index]) continue;
        if (!output.empty() && output.back() != '\n') output.append(newline);
        output += settings[index].key;
        output.push_back(' ');
        output += settings[index].value;
        output.append(newline);
    }
    return output;
}

std::string restore_text(const std::string& current, const std::string& original,
                         bool* preserved_user_changes) {
    const auto settings = managed_settings();
    std::array<std::string, 3> original_lines{};
    std::array<bool, 3> original_found{};

    std::size_t cursor = 0;
    while (cursor < original.size()) {
        const auto newline = original.find('\n', cursor);
        const auto segment_end = newline == std::string::npos ? original.size() : newline + 1;
        auto content_end = newline == std::string::npos ? segment_end : newline;
        if (content_end > cursor && original[content_end - 1] == '\r') --content_end;
        const std::string_view line(original.data() + cursor, content_end - cursor);
        for (std::size_t index = 0; index < settings.size(); ++index) {
            if (!original_found[index] && key_matches(line, settings[index].key)) {
                original_lines[index].assign(line);
                original_found[index] = true;
                break;
            }
        }
        cursor = segment_end;
    }

    bool preserved = false;
    std::string output;
    output.reserve(current.size());
    cursor = 0;
    while (cursor < current.size()) {
        const auto newline = current.find('\n', cursor);
        const auto segment_end = newline == std::string::npos ? current.size() : newline + 1;
        auto content_end = newline == std::string::npos ? segment_end : newline;
        if (content_end > cursor && current[content_end - 1] == '\r') --content_end;
        const std::string_view line(current.data() + cursor, content_end - cursor);
        bool handled = false;
        for (std::size_t index = 0; index < settings.size(); ++index) {
            if (!key_matches(line, settings[index].key)) continue;
            handled = true;
            if (!managed_value_matches(line, settings[index])) {
                output.append(current, cursor, segment_end - cursor);
                preserved = true;
            } else if (original_found[index]) {
                output += original_lines[index];
                output.append(current, content_end, segment_end - content_end);
            }
            break;
        }
        if (!handled) output.append(current, cursor, segment_end - cursor);
        cursor = segment_end;
    }
    if (preserved_user_changes != nullptr) *preserved_user_changes = preserved;
    return output;
}

std::filesystem::path preferences_path(const std::filesystem::path& xplane_root) {
    return xplane_root / "Output" / "preferences" / "X-Plane.prf";
}

std::filesystem::path backup_path(const std::filesystem::path& collector_root) {
    return collector_root / kMoviePreferencesBackupFilename;
}

}  // namespace

MoviePreferencesResult configure_xplane_movie_preferences(
    const std::filesystem::path& xplane_root,
    const std::filesystem::path& collector_root) {
    MoviePreferencesResult result;
    result.preferences_path = preferences_path(xplane_root);
    result.backup_path = backup_path(collector_root);
    try {
        if (!std::filesystem::is_regular_file(result.preferences_path)) {
            throw std::runtime_error("X-Plane preferences file is missing: " +
                                     path_text(result.preferences_path));
        }
        const auto original = read_text(result.preferences_path);
        const auto configured = configure_text(original);
        if (configured != original) {
            std::filesystem::create_directories(collector_root);
            if (!std::filesystem::exists(result.backup_path)) {
                write_text_atomic(result.backup_path, original);
            }
            write_text_atomic(result.preferences_path, configured);
            result.changed = true;
        }
        result.success = true;
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

MoviePreferencesResult restore_xplane_movie_preferences(
    const std::filesystem::path& xplane_root,
    const std::filesystem::path& collector_root) {
    MoviePreferencesResult result;
    result.preferences_path = preferences_path(xplane_root);
    result.backup_path = backup_path(collector_root);
    try {
        if (!std::filesystem::is_regular_file(result.backup_path)) {
            throw std::runtime_error("no Co-Pilot X-Plane movie preferences backup exists");
        }
        if (!std::filesystem::is_regular_file(result.preferences_path)) {
            throw std::runtime_error("X-Plane preferences file is missing: " +
                                     path_text(result.preferences_path));
        }
        const auto backup = read_text(result.backup_path);
        const auto current = read_text(result.preferences_path);
        const auto restored = restore_text(current, backup, &result.preserved_user_changes);
        if (current != restored) {
            write_text_atomic(result.preferences_path, restored);
            result.changed = true;
        }
        if (result.preserved_user_changes) {
            result.warning =
                "one or more managed movie settings were changed after installation and were preserved";
        }
        result.success = true;
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

}  // namespace adaptive::manager
