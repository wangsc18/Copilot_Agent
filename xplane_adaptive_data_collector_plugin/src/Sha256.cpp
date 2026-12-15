#include "Sha256.h"

#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace adaptive {
namespace {

class AlgorithmHandle {
public:
    AlgorithmHandle() {
        const NTSTATUS status = BCryptOpenAlgorithmProvider(&handle_, BCRYPT_SHA256_ALGORITHM, nullptr, 0);
        if (status < 0) throw std::runtime_error("BCryptOpenAlgorithmProvider(SHA256) failed");
    }
    ~AlgorithmHandle() { if (handle_ != nullptr) BCryptCloseAlgorithmProvider(handle_, 0); }
    BCRYPT_ALG_HANDLE get() const { return handle_; }

private:
    BCRYPT_ALG_HANDLE handle_ = nullptr;
};

class HashHandle {
public:
    explicit HashHandle(BCRYPT_ALG_HANDLE algorithm) : algorithm_(algorithm) {
        DWORD copied = 0;
        DWORD object_size = 0;
        DWORD hash_size = 0;
        if (BCryptGetProperty(algorithm_, BCRYPT_OBJECT_LENGTH,
                              reinterpret_cast<PUCHAR>(&object_size), sizeof(object_size), &copied, 0) < 0 ||
            BCryptGetProperty(algorithm_, BCRYPT_HASH_LENGTH,
                              reinterpret_cast<PUCHAR>(&hash_size), sizeof(hash_size), &copied, 0) < 0) {
            throw std::runtime_error("BCryptGetProperty(SHA256) failed");
        }
        object_.resize(object_size);
        digest_.resize(hash_size);
        if (BCryptCreateHash(algorithm_, &handle_, object_.data(), object_size, nullptr, 0, 0) < 0) {
            throw std::runtime_error("BCryptCreateHash(SHA256) failed");
        }
    }
    ~HashHandle() { if (handle_ != nullptr) BCryptDestroyHash(handle_); }

    void update(const std::uint8_t* data, std::size_t size) {
        while (size > 0) {
            const ULONG chunk = static_cast<ULONG>(std::min<std::size_t>(size, 1U << 20));
            if (BCryptHashData(handle_, const_cast<PUCHAR>(data), chunk, 0) < 0) {
                throw std::runtime_error("BCryptHashData(SHA256) failed");
            }
            data += chunk;
            size -= chunk;
        }
    }

    std::string finish() {
        if (finished_) throw std::logic_error("SHA256 hash already finalized");
        if (BCryptFinishHash(handle_, digest_.data(), static_cast<ULONG>(digest_.size()), 0) < 0) {
            throw std::runtime_error("BCryptFinishHash(SHA256) failed");
        }
        finished_ = true;
        std::ostringstream out;
        out << std::hex << std::uppercase << std::setfill('0');
        for (const auto byte : digest_) out << std::setw(2) << static_cast<unsigned int>(byte);
        return out.str();
    }

private:
    BCRYPT_ALG_HANDLE algorithm_ = nullptr;
    BCRYPT_HASH_HANDLE handle_ = nullptr;
    std::vector<std::uint8_t> object_;
    std::vector<std::uint8_t> digest_;
    bool finished_ = false;
};

}  // namespace

std::string sha256_bytes(const std::vector<std::uint8_t>& data) {
    AlgorithmHandle algorithm;
    HashHandle hash(algorithm.get());
    if (!data.empty()) hash.update(data.data(), data.size());
    return hash.finish();
}

std::string sha256_text(const std::string& text) {
    AlgorithmHandle algorithm;
    HashHandle hash(algorithm.get());
    if (!text.empty()) hash.update(reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
    return hash.finish();
}

std::string sha256_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open file for SHA256: " + path.string());
    AlgorithmHandle algorithm;
    HashHandle hash(algorithm.get());
    std::vector<std::uint8_t> buffer(64U * 1024U);
    while (input) {
        input.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
        const auto count = input.gcount();
        if (count > 0) hash.update(buffer.data(), static_cast<std::size_t>(count));
    }
    if (!input.eof()) throw std::runtime_error("failed while reading file for SHA256: " + path.string());
    return hash.finish();
}

}  // namespace adaptive
