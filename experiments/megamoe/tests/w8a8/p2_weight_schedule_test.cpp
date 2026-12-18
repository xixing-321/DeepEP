// Copyright (c) 2026, DeepEP contributors
// Host only. Compile with -std=c++17 -I experiments/megamoe/csrc.
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include "kernels/mega_moe/common/mega_moe_p2_weight_schedule.hpp"

int main()
{
    std::array<unsigned, 8> rows{1, 63, 64, 256, 257, 4096, 8192, 26841};
    unsigned cases = 0;
    do {
        MegaMoeTrainW8A8::P2WeightSchedule schedule;
        for (unsigned e = 0; e < 8; ++e) schedule.Set(e, rows[e]);
        unsigned seen = 0;
        for (unsigned e = 0; e < 8; ++e) {
            const auto order = schedule.Order(e);
            assert(order < 8);
            seen |= 1U << order;
            for (unsigned tiles : std::array<unsigned, 2>{98, 196}) {
                const auto offset = schedule.Offset(e, tiles == 196);
                assert(offset < 32);
                std::array<unsigned char, 392> hits{};
                for (unsigned cube = 0; cube < 32; ++cube) {
                    auto next = (cube + 32 - offset) % 32;
                    // Partial borrowed work must resume on the same progression.
                    unsigned budget = (cube + e) % 9;
                    while (budget && next < tiles) {
                        ++hits[next];
                        next += 32;
                        --budget;
                    }
                    for (; next < tiles; next += 32) ++hits[next];
                }
                for (unsigned j = 0; j < tiles; ++j) assert(hits[j] == 1);
            }
        }
        assert(seen == 255);
        ++cases;
    } while (std::next_permutation(rows.begin(), rows.end()));
    MegaMoeTrainW8A8::P2WeightSchedule sparse;
    sparse.Set(7, 32768);
    assert(sparse.Order(7) == 0 && sparse.Order(6) == 7);
    std::cout << "PASS P2 weight schedule " << cases << " permutations\n";
}
