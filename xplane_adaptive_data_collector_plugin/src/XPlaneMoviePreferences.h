#pragma once

#include "VideoConfig.h"

#include <cstdint>
#include <filesystem>
#include <string>

namespace adaptive::manager {

inline constexpr std::uint32_t kManagedMovieWidthPx = adaptive::kXPlaneAviMaxWidthPx;
inline constexpr std::uint32_t kManagedMovieFrameRateHz = adaptive::kXPlaneAviFrameRateHz;
inline constexpr std::uint32_t kManagedMovieTimeCompression = 1;
inline constexpr const char* kMoviePreferencesBackupFilename =
    "xplane_movie_preferences.original.prf";

struct MoviePreferencesResult {
    bool success = false;
    bool changed = false;
    bool preserved_user_changes = false;
    std::filesystem::path preferences_path;
    std::filesystem::path backup_path;
    std::string warning;
    std::string error;
};

MoviePreferencesResult configure_xplane_movie_preferences(
    const std::filesystem::path& xplane_root,
    const std::filesystem::path& collector_root);

MoviePreferencesResult restore_xplane_movie_preferences(
    const std::filesystem::path& xplane_root,
    const std::filesystem::path& collector_root);

}  // namespace adaptive::manager
