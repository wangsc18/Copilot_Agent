#include "CommandPhase.h"

namespace adaptive {

void CommandPhaseTracker::observe(CommandInputPhase phase) {
    if (pending_.size() >= kMaximumPendingPhases) {
        ++dropped_phases_;
        return;
    }
    pending_.push_back(phase);
}

CommandTick CommandPhaseTracker::consume_tick() {
    const bool initially_active = active_;
    bool simulated_active = active_;
    int begins = 0;
    int ends = 0;
    int overflow = dropped_phases_;

    for (const auto phase : pending_) {
        if (phase == CommandInputPhase::Begin) {
            ++begins;
            if (simulated_active) ++overflow;
            simulated_active = true;
        } else if (phase == CommandInputPhase::Continue) {
            if (!simulated_active) ++overflow;
        } else {
            ++ends;
            if (!simulated_active) ++overflow;
            simulated_active = false;
        }
    }
    if (begins > 1 || ends > 1) overflow += (begins > 1 ? begins - 1 : 0) + (ends > 1 ? ends - 1 : 0);

    int code = 0;
    if (!pending_.empty()) {
        if (!initially_active && begins == 1 && ends == 1 && !simulated_active && overflow == 0) {
            code = 4;
        } else if (!initially_active && simulated_active) {
            code = 1;
        } else if (initially_active && !simulated_active) {
            code = 3;
        } else {
            code = simulated_active ? 2 : 0;
        }
    } else {
        code = active_ ? 2 : 0;
    }

    active_ = simulated_active;
    pending_.clear();
    dropped_phases_ = 0;
    return {code, overflow};
}

void CommandPhaseTracker::reset() {
    active_ = false;
    pending_.clear();
    dropped_phases_ = 0;
}

}  // namespace adaptive
