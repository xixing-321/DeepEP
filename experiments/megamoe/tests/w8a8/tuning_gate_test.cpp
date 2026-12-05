// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#include <cassert>
#include <iostream>
#include "w8a8_tuning_gate.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_unpermute_layout.hpp"

int main()
{
    using Layout = MegaMoeImpl::W8A8UnpermuteLayout;
    static_assert(Layout::temp == 32768 && Layout::sums == 65536 && Layout::outputs == 131072);
    static_assert(Layout::bytes == 163840 && Layout::eventSlots == 2);
    using deepep::megamoe::UseW8A8Tuning;
    assert(UseW8A8Tuning(8, 4096, 7168, 2560, 8, 8, 22, 10, true, true, true, false, false));
    const unsigned baseline[] = {8, 4096, 7168, 2560, 8, 8, 22};
    for (unsigned field = 0; field < 7; ++field) {
        unsigned values[7];
        for (unsigned i = 0; i < 7; ++i) values[i] = baseline[i];
        ++values[field];
        assert(!UseW8A8Tuning(values[0], values[1], values[2], values[3], values[4], values[5],
                              values[6], 10, true, true, true, false, false));
    }
    assert(!UseW8A8Tuning(8, 4096, 7168, 2560, 8, 8, 22, 0, true, true, true, false, false));
    for (unsigned field = 0; field < 5; ++field) {
        bool values[] = {true, true, true, false, false};
        values[field] = !values[field];
        assert(!UseW8A8Tuning(8, 4096, 7168, 2560, 8, 8, 22, 10,
                              values[0], values[1], values[2], values[3], values[4]));
    }
    using deepep::megamoe::UseW8A8Ep16B7Tuning;
    using deepep::megamoe::UseW8A8TrainingTuning;
    assert(UseW8A8TrainingTuning(8, 4096, 7168, 2560, 8, 8, 22, 10, true, true, true, false, false));
    // Compile this test both without flags and with the exact EP16 B7 build flags.
    // An additional build with EP16_B7=0 and B7 flags verifies the independent opt-in.
#if DEEPEP_MEGAMOE_W8A8_EP16_B7
    constexpr bool ep16_enabled = true;
    constexpr unsigned ep16_mask = DEEPEP_MEGAMOE_W8A8_EP16_B7_TRANSPORT_MASK;
#else
    constexpr bool ep16_enabled = false;
    constexpr unsigned ep16_mask = 16;
#endif
    assert(UseW8A8Ep16B7Tuning(16, 4096, 7168, 2560, 8, 8, ep16_mask, 10,
                               true, true, true, false, false) == ep16_enabled);
    assert(UseW8A8TrainingTuning(16, 4096, 7168, 2560, 8, 8, ep16_mask, 10,
                                true, true, true, false, false) == ep16_enabled);
    const unsigned ep16[] = {16, 4096, 7168, 2560, 8, 8, ep16_mask};
    for (unsigned field = 0; field < 7; ++field) {
        unsigned values[7];
        for (unsigned i = 0; i < 7; ++i) values[i] = ep16[i];
        ++values[field];
        assert(!UseW8A8TrainingTuning(values[0], values[1], values[2], values[3], values[4], values[5],
                                      values[6], 10, true, true, true, false, false));
    }
    assert(!UseW8A8TrainingTuning(16, 4096, 7168, 2560, 8, 8, ep16_mask, 0,
                                 true, true, true, false, false));
    for (unsigned field = 0; field < 5; ++field) {
        bool values[] = {true, true, true, false, false};
        values[field] = !values[field];
        assert(!UseW8A8TrainingTuning(16, 4096, 7168, 2560, 8, 8, ep16_mask, 10,
                                     values[0], values[1], values[2], values[3], values[4]));
    }
    using deepep::megamoe::UseW8A8Ep32B7Tuning;
    // Compile this test both without flags and with the exact EP32 B7 build flags.
    // An additional build with EP32_B7=0 and B7 flags verifies the independent opt-in.
#if DEEPEP_MEGAMOE_W8A8_EP32_B7
    constexpr bool ep32_enabled = true;
    constexpr unsigned ep32_mask = DEEPEP_MEGAMOE_W8A8_EP32_B7_TRANSPORT_MASK;
#else
    constexpr bool ep32_enabled = false;
    constexpr unsigned ep32_mask = 16;
#endif
    assert(UseW8A8Ep32B7Tuning(32, 4096, 7168, 2560, 8, 8, ep32_mask, 10,
                               true, true, true, false, false) == ep32_enabled);
    assert(UseW8A8TrainingTuning(32, 4096, 7168, 2560, 8, 8, ep32_mask, 10,
                                true, true, true, false, false) == ep32_enabled);
    const unsigned ep32[] = {32, 4096, 7168, 2560, 8, 8, ep32_mask};
    for (unsigned field = 0; field < 7; ++field) {
        unsigned values[7];
        for (unsigned i = 0; i < 7; ++i) values[i] = ep32[i];
        ++values[field];
        assert(!UseW8A8TrainingTuning(values[0], values[1], values[2], values[3], values[4], values[5],
                                      values[6], 10, true, true, true, false, false));
    }
    assert(!UseW8A8TrainingTuning(32, 4096, 7168, 2560, 8, 8, ep32_mask, 0,
                                 true, true, true, false, false));
    for (unsigned field = 0; field < 5; ++field) {
        bool values[] = {true, true, true, false, false};
        values[field] = !values[field];
        assert(!UseW8A8TrainingTuning(32, 4096, 7168, 2560, 8, 8, ep32_mask, 10,
                                     values[0], values[1], values[2], values[3], values[4]));
    }
    // EP32 never broadens either pre-existing EP gate.
    for (unsigned world : {2U, 4U, 8U, 16U, 31U, 33U, 64U, 128U})
        assert(!UseW8A8Ep32B7Tuning(world, 4096, 7168, 2560, 8, 8, ep32_mask, 10,
                                     true, true, true, false, false));
    assert(!UseW8A8Ep16B7Tuning(32, 4096, 7168, 2560, 8, 8, ep16_mask, 10,
                                true, true, true, false, false));
    std::cout << "PASS exact tuning gate and all individual exclusions\n";
}
