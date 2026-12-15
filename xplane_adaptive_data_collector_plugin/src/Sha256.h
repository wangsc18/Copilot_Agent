#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace adaptive {

std::string sha256_bytes(const std::vector<std::uint8_t>& data);
std::string sha256_text(const std::string& text);
std::string sha256_file(const std::filesystem::path& path);

}  // namespace adaptive

