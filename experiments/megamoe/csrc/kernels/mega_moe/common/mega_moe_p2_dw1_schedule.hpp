// Copyright (c) 2026, DeepEP contributors
#pragma once
#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_P2_HD __host_aicore__
#else
#define MEGAMOE_P2_HD
#endif

namespace MegaMoeBF16Impl {
// Only change the starting Cube of each plane. Each job retains its
// original tile coordinates, complete K traversal and output location.
struct P2Dw1Schedule {
    uint32_t cost[8]{};

    MEGAMOE_P2_HD constexpr void Set(uint32_t e, uint32_t rows)
    {
        cost[e] = (rows + 255U) / 256U;
    }

    MEGAMOE_P2_HD constexpr uint32_t Order(uint32_t e) const
    {
        uint32_t order = 0;
        for (uint32_t i = 0; i < 8; ++i)
            order += cost[i] > cost[e] || (cost[i] == cost[e] && i < e);
        return order;
    }

    // 392 jobs per plane give eight extra tiles. Pair the largest
    // and smallest K loads in each group of eight Cubes.
    MEGAMOE_P2_HD constexpr uint32_t Offset(uint32_t e) const
    {
        const uint32_t order = Order(e);
        return 8U * (order < 4U ? order : 7U - order);
    }
};
}  // namespace MegaMoeBF16Impl
#undef MEGAMOE_P2_HD
