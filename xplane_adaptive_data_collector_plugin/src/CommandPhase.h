#pragma once

#include <cstddef>
#include <vector>

namespace adaptive {

enum class CommandInputPhase {
    Begin = 0,
    Continue = 1,
    End = 2,
};

struct CommandTick {
    int code = 0;
    int overflow_count = 0;
};

class CommandPhaseTracker {
public:
    void observe(CommandInputPhase phase);
    CommandTick consume_tick();
    void reset();
    bool active() const { return active_; }

private:
    static constexpr std::size_t kMaximumPendingPhases = 64;
    bool active_ = false;
    std::vector<CommandInputPhase> pending_;
    int dropped_phases_ = 0;
};

}  // namespace adaptive
