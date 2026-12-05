// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>
#include <type_traits>

namespace MegaMoeImpl {
// Byte offsets shared with the host capacity check. The stage is only selected
// for H7168/K8, but reserves aligned H8192 slots for each DMA/vector buffer.
struct W8A8UnpermuteLayout {
    static constexpr uint32_t width = 8192;
    static constexpr uint32_t bf16Bytes = width * 2;
    static constexpr uint32_t fp32Bytes = width * 4;
    static constexpr uint32_t temp = 2 * bf16Bytes;
    static constexpr uint32_t sums = temp + fp32Bytes;
    static constexpr uint32_t outputs = sums + 2 * fp32Bytes;
    static constexpr uint32_t bytes = outputs + 2 * bf16Bytes;
    static constexpr uint32_t eventSlots = 2;
};
static_assert(W8A8UnpermuteLayout::bytes == 163840);
static_assert(7168 * 2 <= W8A8UnpermuteLayout::bf16Bytes);
static_assert(7168 * 4 <= W8A8UnpermuteLayout::fp32Bytes);
static_assert(W8A8UnpermuteLayout::eventSlots <= 8);

// Exact EP16 H7168/K8: eight independent route inputs behind two four-route
// event groups. Keep the historical EP8 allocation above unchanged.
struct W8A8UnpermuteFull8Layout {
    static constexpr uint32_t width = 7168;
    static constexpr uint32_t bf16Bytes = width * 2;
    static constexpr uint32_t fp32Bytes = width * 4;
    static constexpr uint32_t inputSlots = 8;
    static constexpr uint32_t routesPerGroup = 4;
    static constexpr uint32_t eventSlots = 2;
    static constexpr uint32_t temp = inputSlots * bf16Bytes;
    static constexpr uint32_t sums = temp + fp32Bytes;
    static constexpr uint32_t outputs = sums + 2 * fp32Bytes;
    static constexpr uint32_t bytes = outputs + 2 * bf16Bytes;
};
static_assert(W8A8UnpermuteFull8Layout::bytes == 229376);
static_assert(W8A8UnpermuteFull8Layout::inputSlots ==
              W8A8UnpermuteFull8Layout::routesPerGroup * W8A8UnpermuteFull8Layout::eventSlots);
static_assert(W8A8UnpermuteFull8Layout::bf16Bytes % 32 == 0);
static_assert(W8A8UnpermuteFull8Layout::fp32Bytes % 32 == 0);
// Keep every full8 view fixed; a dedicated ninth BF16 input lets the next
// prefix remain live while the current shared result is consumed.
struct W8A8UnpermuteLookaheadLayout : W8A8UnpermuteFull8Layout {
    static constexpr uint32_t shared = W8A8UnpermuteFull8Layout::bytes;
    static constexpr uint32_t bytes = shared + bf16Bytes;
};
static_assert(W8A8UnpermuteLookaheadLayout::shared == 229376);
static_assert(W8A8UnpermuteLookaheadLayout::bytes == 243712);
static_assert(W8A8UnpermuteLookaheadLayout::shared % 32 == 0);
} // namespace MegaMoeImpl
