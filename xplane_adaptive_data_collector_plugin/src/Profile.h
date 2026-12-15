#pragma once

#include "AdaptiveTypes.h"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace adaptive {

inline constexpr std::string_view kGenericSurveyProfileId = "xp11-generic-survey-v1";

Profile load_profile(const std::filesystem::path& path);
std::vector<Profile> load_profiles(const std::filesystem::path& directory,
                                   std::vector<std::string>* errors = nullptr);

bool profile_matches_aircraft(const Profile& profile, const AircraftIdentity& aircraft);
std::vector<std::size_t> matching_approved_profiles(const std::vector<Profile>& profiles,
                                                    const AircraftIdentity& aircraft);
std::optional<std::size_t> profile_index_by_id(const std::vector<Profile>& profiles,
                                               std::string_view profile_id);
std::optional<std::size_t> automatic_profile_index(const std::vector<Profile>& profiles,
                                                   const AircraftIdentity& aircraft);

SiteConfig load_site_config(const std::filesystem::path& path);
Catalogs load_catalogs(const std::filesystem::path& training_path,
                       const std::filesystem::path& event_path);

}  // namespace adaptive
