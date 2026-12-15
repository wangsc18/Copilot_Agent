#include "SessionClock.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace adaptive {
namespace {

std::uint64_t counter_to_100ns(std::int64_t counter, std::int64_t frequency) {
    const long double scaled = static_cast<long double>(counter) * 10'000'000.0L /
                               static_cast<long double>(frequency);
    return static_cast<std::uint64_t>(std::llround(scaled));
}

}  // namespace

void SessionClock::start() {
    LARGE_INTEGER frequency{};
    LARGE_INTEGER counter{};
    if (!QueryPerformanceFrequency(&frequency) || frequency.QuadPart <= 0 ||
        !QueryPerformanceCounter(&counter)) {
        throw std::runtime_error("QueryPerformanceCounter is unavailable");
    }
    frequency_ = frequency.QuadPart;
    counter_origin_ = counter.QuadPart;
    epoch_origin_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::system_clock::now().time_since_epoch())
                           .count();
    qpc_origin_100ns_ = counter_to_100ns(counter_origin_, frequency_);
}

SessionTimestamp SessionClock::now() const {
    if (!started()) throw std::logic_error("SessionClock has not been started");
    LARGE_INTEGER counter{};
    if (!QueryPerformanceCounter(&counter)) throw std::runtime_error("QueryPerformanceCounter failed");
    const auto delta = std::max<std::int64_t>(0, counter.QuadPart - counter_origin_);
    const auto elapsed_us = static_cast<std::int64_t>(std::llround(
        static_cast<long double>(delta) * 1'000'000.0L / static_cast<long double>(frequency_)));
    return {epoch_origin_ms_ + elapsed_us / 1000, elapsed_us};
}

SessionTimestamp SessionClock::from_qpc_100ns(std::uint64_t qpc_100ns) const {
    if (!started()) throw std::logic_error("SessionClock has not been started");
    const auto delta_100ns = qpc_100ns > qpc_origin_100ns_ ? qpc_100ns - qpc_origin_100ns_ : 0;
    const auto elapsed_us = static_cast<std::int64_t>(delta_100ns / 10U);
    return {epoch_origin_ms_ + elapsed_us / 1000, elapsed_us};
}

}  // namespace adaptive
