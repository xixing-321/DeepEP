#pragma once

#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include "shmem.h"

namespace deepep::megamoe::bench {
// Autograd can issue backward on a worker thread in the same rank process.
inline std::atomic_bool enabled{false};

// Read once from the extension initializer, not in a static initializer (an
// invalid value must fail import, not terminate the process) or the hot path.
inline void InitializeLaunchBarrierFromEnvironment()
{
    const char* value = std::getenv("DEEPEP_MEGAMOE_LAUNCH_BARRIER");
    if (value != nullptr && std::string_view(value) != "0" && std::string_view(value) != "1") {
        throw std::invalid_argument("DEEPEP_MEGAMOE_LAUNCH_BARRIER must be 0 or 1 when set");
    }
    enabled.store(value != nullptr && std::string_view(value) == "1", std::memory_order_relaxed);
}

inline bool LaunchBarrierEnabled()
{
    return enabled.load(std::memory_order_relaxed);
}

inline bool SetLaunchBarrier(bool value)
{
    return enabled.exchange(value, std::memory_order_relaxed);
}

inline void AlignLaunch(aclrtStream stream)
{
    // Collective over the initialized SHMEM domain, on this launch's stream.
    // All PEs must issue compatible collective sequences, including autograd.
    if (LaunchBarrierEnabled()) aclshmemx_barrier_all_on_stream(stream);
}
}  // namespace deepep::megamoe::bench
