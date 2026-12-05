// CPU-only contract for the production ownership helper and host dispatch gate.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>
#define __aicore__
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_dw1_owner.hpp"
#include "experiments/megamoe/csrc/w8a8_tuning_gate.hpp"
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_w8a8_unpermute_layout.hpp"
using MegaMoeTrainW8A8::Dw1OwnerResidue;
using MegaMoeTrainW8A8::UseDw1OwnerRotation;

#ifndef TEST_WORLD
#define TEST_WORLD 16
#endif
#ifndef TEST_GATE
#define TEST_GATE UseW8A8Ep16B7Tuning
#endif
constexpr uint32_t kWorld = TEST_WORLD;

int main()
{
    using Legacy = MegaMoeImpl::W8A8UnpermuteLayout;
    using Full8 = MegaMoeImpl::W8A8UnpermuteFull8Layout;
    static_assert(Legacy::bytes == 163840 && Legacy::width == 8192);
    static_assert(Full8::bytes == 229376 && Full8::inputSlots == 8 && Full8::eventSlots == 2);
    using Lookahead = MegaMoeImpl::W8A8UnpermuteLookaheadLayout;
    static_assert(Lookahead::shared == Full8::bytes && Lookahead::bytes == 243712);
    static_assert(Lookahead::temp == Full8::temp && Lookahead::sums == Full8::sums &&
                  Lookahead::outputs == Full8::outputs);
    assert(deepep::megamoe::UseW8A8TrainingTuning(8, 4096, 7168, 2560, 8, 8, 22,
                                                 10.0F, true, true, true, false, false));
    assert(UseDw1OwnerRotation(kWorld, 4096, 7168, 2560, 8, 8, 32) == bool(EXPECT_ROTATE));
    std::array<uint32_t, 7> shape{kWorld, 4096, 7168, 2560, 8, 8, 32};
    for (uint32_t field = 0; field < shape.size(); ++field) {
        auto other = shape;
        ++other[field];
        assert(!UseDw1OwnerRotation(other[0], other[1], other[2], other[3], other[4], other[5], other[6]));
    }
    assert(!UseDw1OwnerRotation(8, 4096, 7168, 2560, 8, 8, 32));
    auto gate = [](uint32_t world, uint32_t transport, bool shared, bool saved, bool replay) {
        return deepep::megamoe::TEST_GATE(world, 4096, 7168, 2560, 8, 8, transport,
                                                  10.0F, shared, saved, replay, false, false);
    };
    for (uint32_t world : {2U, 4U, 8U, 16U, 31U, 32U, 33U, 64U, 128U}) {
        if (world == kWorld) continue;
        assert(!UseDw1OwnerRotation(world, 4096, 7168, 2560, 8, 8, 32));
        assert(!gate(world, 22, true, true, true));
    }
    assert(gate(kWorld, 22, true, true, true) == bool(EXPECT_HOST));
    std::array<uint32_t, 7> hostShape{kWorld, 4096, 7168, 2560, 8, 8, 22};
    for (uint32_t field = 0; field < hostShape.size(); ++field) {
        auto other = hostShape;
        ++other[field];
        assert(!deepep::megamoe::TEST_GATE(other[0], other[1], other[2], other[3],
                   other[4], other[5], other[6], 10.0F, true, true, true, false, false));
    }
    assert(!deepep::megamoe::TEST_GATE(kWorld, 4096, 7168, 2560, 8, 8, 22,
                                               9.0F, true, true, true, false, false));
    assert(!gate(kWorld, 17, true, true, true));
    assert(!gate(8, 22, true, true, true));
    assert(!gate(kWorld, 22, false, true, true));
    assert(!gate(kWorld, 22, true, false, true));
    assert(!gate(kWorld, 22, true, true, false));
    assert(!deepep::megamoe::TEST_GATE(kWorld, 4096, 7168, 2560, 8, 8, 22,
                                               10.0F, true, true, true, true, false));
    assert(!deepep::megamoe::TEST_GATE(kWorld, 4096, 7168, 2560, 8, 8, 22,
                                               10.0F, true, true, true, false, true));
    // Every possible remainder, including jobs<cores and exact multiples.
    for (uint32_t cores : {1U, 2U, 7U, 16U, 32U, 33U, 64U}) {
        for (uint32_t jobs = 1; jobs <= 600; ++jobs) {
            for (uint32_t expert = 0; expert < 8; ++expert) {
                std::vector<uint32_t> seen(jobs, 0);
                uint32_t minCount = jobs, maxCount = 0;
                for (uint32_t block = 0; block < cores; ++block) {
                    const uint32_t first = Dw1OwnerResidue(block, cores, expert, jobs);
                    uint32_t count = 0;
                    // The borrow prefix and drain suffix use ONE advancing cursor.
                    uint32_t cursor = first;
                    const uint32_t borrowed = (expert * 7 + block) % 19;
                    for (; count < borrowed && cursor < jobs; cursor += cores, ++count) ++seen[cursor];
                    for (; cursor < jobs; cursor += cores, ++count) ++seen[cursor];
                    minCount = std::min(minCount, count);
                    maxCount = std::max(maxCount, count);
                }
                assert(std::all_of(seen.begin(), seen.end(), [](uint32_t n) { return n == 1; }));
                assert(maxCount - minCount <= 1);
            }
        }
    }
    // Frozen eight nonempty experts have equal padded K4096 and full 256²
    // output tiles: counts are an exact weighted-work proxy for this case.
    std::array<uint32_t, 32> baseline{}, rotated{};
    for (uint32_t e = 0; e < 8; ++e) {
        for (uint32_t b = 0; b < 32; ++b) {
            for (uint32_t j = b; j < 560; j += 32) ++baseline[b];
            for (uint32_t j = Dw1OwnerResidue(b, 32, e, 560); j < 560; j += 32) ++rotated[b];
        }
    }
    assert(*std::min_element(baseline.begin(), baseline.end()) == 136);
    assert(*std::max_element(baseline.begin(), baseline.end()) == 144);
    assert(std::all_of(rotated.begin(), rotated.end(), [](uint32_t n) { return n == 140; }));
    // Logical-grid coverage also covers output tails and either output layout:
    // changing the owner residue never changes the scheduler's job->coordinate
    // bijection. Empty experts issue no tiles; their canonical index is retained.
    for (uint32_t m : {1U, 255U, 256U, 257U, 5119U, 5120U}) {
        for (uint32_t n : {1U, 255U, 256U, 257U, 7167U, 7168U}) {
            const uint32_t mt = (m + 255) / 256, nt = (n + 255) / 256, jobs = mt * nt;
            const std::array<uint32_t, 8> expertRows{0, 1, 63, 64, 65, 4095, 4096, 0};
            uint64_t total = 0;
            for (uint32_t e = 0; e < expertRows.size(); ++e) {
                if (!expertRows[e]) continue;
                const uint32_t paddedK = (expertRows[e] + 63) / 64 * 64;
                uint64_t expertWork = 0;
                std::vector<uint32_t> seen(jobs, 0);
                for (uint32_t b = 0; b < 32; ++b) {
                    for (uint32_t j = Dw1OwnerResidue(b, 32, e, jobs); j < jobs; j += 32) {
                        ++seen[j];
                        const uint32_t row = j / nt, col = j % nt;
                        expertWork += uint64_t(std::min(256U, m - row * 256)) *
                                      std::min(256U, n - col * 256) * paddedK;
                    }
                }
                assert(std::all_of(seen.begin(), seen.end(), [](uint32_t c) { return c == 1; }));
                assert(expertWork == uint64_t(m) * n * paddedK);
                total += expertWork;
            }
            uint64_t expected = 0;
            for (auto rows : expertRows) expected += uint64_t(m) * n * ((rows + 63) / 64 * 64);
            assert(total == expected);
        }
    }
}
