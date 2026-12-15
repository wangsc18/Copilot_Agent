#pragma once

#include <cstdint>
#include <stdexcept>

namespace adaptive {

struct SamplingGapAssessment {
    double fraction = 0.0;
    bool excessive = false;
    bool long_gap_observed = false;
};

// Returns the first scheduled deadline strictly after observed_us. Missed
// deadlines are skipped, so delayed callbacks never create synthetic backfill.
inline std::int64_t advance_sampling_deadline(std::int64_t deadline_us,
                                              std::int64_t observed_us,
                                              std::int64_t period_us) {
    if (period_us <= 0) throw std::invalid_argument("sampling period must be positive");
    if (deadline_us > observed_us) return deadline_us;
    const auto elapsed_periods = (observed_us - deadline_us) / period_us;
    return deadline_us + (elapsed_periods + 1) * period_us;
}

inline SamplingGapAssessment assess_sampling_gaps(std::uint64_t gap_count,
                                                  std::uint64_t frame_count,
                                                  std::int64_t maximum_gap_us,
                                                  std::int64_t maximum_single_gap_us,
                                                  double maximum_gap_fraction,
                                                  std::uint64_t minimum_excessive_gap_count) {
    if (maximum_single_gap_us <= 0 || maximum_gap_fraction < 0.0 || maximum_gap_fraction > 1.0 ||
        minimum_excessive_gap_count == 0) {
        throw std::invalid_argument("invalid sampling gap policy");
    }
    const double fraction = frame_count == 0 ? (gap_count == 0 ? 0.0 : 1.0)
                                             : static_cast<double>(gap_count) / static_cast<double>(frame_count);
    // A simulator pause remains visible for diagnostics, but one isolated
    // pause does not make every recorded interval unusable.
    const bool long_gap_observed = maximum_gap_us > maximum_single_gap_us;
    const bool excessive = gap_count >= minimum_excessive_gap_count && fraction > maximum_gap_fraction;
    return {fraction, excessive, long_gap_observed};
}

}  // namespace adaptive
