// Copyright (c) 2026, DeepEP contributors
#pragma once
#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_P2_HD __host_aicore__
#else
#define MEGAMOE_P2_HD
#endif

namespace MegaMoeTrainW8A8 {
// Only change the starting Cube of each plane. Each job retains its
// original tile coordinates, complete K traversal and output location.
struct P2WeightSchedule {
    uint32_t cost[8]{};

    MEGAMOE_P2_HD constexpr void Set(uint32_t e, uint32_t rows)
    {
        cost[e] = (rows + 63U) / 64U;
    }

    MEGAMOE_P2_HD constexpr uint32_t Order(uint32_t e) const
    {
        uint32_t order = 0;
        for (uint32_t i = 0; i < 8; ++i)
            order += cost[i] > cost[e] || (cost[i] == cost[e] && i < e);
        return order;
    }

    // 98 dW2 and 196 dW1 jobs leave two and four extra tiles.
    // Place the five heaviest groups in disjoint six-lane ranges, then
    // walk back from lane 31, pairing smaller K with larger K.
    MEGAMOE_P2_HD constexpr uint32_t Offset(uint32_t e, bool dw1) const
    {
        const uint32_t order = Order(e);
        return (order < 5U ? 6U * order : 56U - 6U * order) + (dw1 ? 2U : 0U);
    }
};
}  // namespace MegaMoeTrainW8A8
#undef MEGAMOE_P2_HD
