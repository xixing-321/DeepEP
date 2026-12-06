// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Keep the routed BF16 rounding boundary before adding the shared branch.
#pragma once

#ifndef DEEPEP_MEGAMOE_W8A8_SHARED_ADD_VF
#define DEEPEP_MEGAMOE_W8A8_SHARED_ADD_VF 0
#endif

#if DEEPEP_MEGAMOE_W8A8_SHARED_ADD_VF
#include "kernel_operator.h"

namespace MegaMoeImpl {

// The caller owns two disjoint BF16 UB slots. Its output MTE3 has retired,
// shared MTE2 has completed, and routed already contains BF16_RINT(route_sum).
// Only routed is written; no FP32 sum is carried across either BF16 boundary.
// The EP64 call gate fixes length=7168 (a multiple of 64), so full-vector
// unpack loads do not read past either slot.
__simd_vf__ inline void AddRoundedSharedOutputVF(__ubuf__ bfloat16_t* routed,
                                                __ubuf__ bfloat16_t* shared, uint32_t length)
{
    using namespace AscendC;
    static constexpr Reg::CastTrait widen = {
        Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait narrow = {
        Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    uint32_t remaining = length;
    for (uint16_t i = 0; i < (length + 63U) / 64U; ++i) {
        auto mask = Reg::UpdateMask<float>(remaining);
        Reg::RegTensor<bfloat16_t> routedBf16, sharedBf16, resultBf16;
        Reg::RegTensor<float> routedFp32, sharedFp32, resultFp32;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(routedBf16, routed + i * 64U);
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sharedBf16, shared + i * 64U);
        Reg::Cast<float, bfloat16_t, widen>(routedFp32, routedBf16, mask);
        Reg::Cast<float, bfloat16_t, widen>(sharedFp32, sharedBf16, mask);
        Reg::Add(resultFp32, routedFp32, sharedFp32, mask);
        Reg::Cast<bfloat16_t, float, narrow>(resultBf16, resultFp32, mask);
        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(routed + i * 64U, resultBf16, mask);
    }
}

}  // namespace MegaMoeImpl
#endif
