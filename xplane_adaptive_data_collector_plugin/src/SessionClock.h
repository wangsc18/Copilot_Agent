#pragma once

#include <cstdint>

namespace adaptive {

struct SessionTimestamp {
    std::int64_t epoch_ms = 0;
    std::int64_t elapsed_us = 0;
};

class SessionClock {
public:
    void start();
    bool started() const { return frequency_ > 0; }
    SessionTimestamp now() const;
    SessionTimestamp from_qpc_100ns(std::uint64_t qpc_100ns) const;

    std::int64_t epoch_origin_ms() const { return epoch_origin_ms_; }
    std::uint64_t qpc_origin_100ns() const { return qpc_origin_100ns_; }
    std::int64_t qpc_frequency() const { return frequency_; }

private:
    std::int64_t counter_origin_ = 0;
    std::int64_t frequency_ = 0;
    std::int64_t epoch_origin_ms_ = 0;
    std::uint64_t qpc_origin_100ns_ = 0;
};

}  // namespace adaptive
