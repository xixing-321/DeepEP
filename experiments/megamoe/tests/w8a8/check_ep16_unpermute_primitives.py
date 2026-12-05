"""CPU arithmetic contract check; does not execute or validate device codegen."""

import numpy as np


def expand(raw):
    return (raw.astype(np.uint32) << 16).view(np.float32)


def round_bf16(value):
    bits = np.ascontiguousarray(value, dtype=np.float32).view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def run():
    # All finite BF16 encodings, including both signed zeros, widen exactly.
    raw = np.arange(65536, dtype=np.uint16)
    raw = raw[(raw & 0x7F80) != 0x7F80]
    np.testing.assert_array_equal(round_bf16(expand(raw)), raw)

    rng = np.random.default_rng(20261204)
    routes = expand(rng.integers(0, 65536, (8, 128, 7168), dtype=np.uint16) & 0xBFFF)
    shared = expand(rng.integers(0, 65536, (128, 7168), dtype=np.uint16) & 0xBFFF)
    # Exercise an exact midpoint where the routed BF16 boundary matters:
    # (1 + 2^-8) rounds to 1; then +2^-8 rounds to 1 again.
    routes[:, 0, 0] = np.float32(0)
    routes[0, 0, 0] = np.float32(1)
    routes[1, 0, 0] = np.float32(2**-8)
    shared[0, 0] = np.float32(2**-8)
    # Route order is observable: ((2^24 + 1) - 2^24) == 0,
    # whereas ((2^24 - 2^24) + 1) == 1 in FP32.
    routes[:, 0, 1] = np.float32(0)
    routes[0, 0, 1] = np.float32(2**24)
    routes[1, 0, 1] = np.float32(1)
    routes[2, 0, 1] = np.float32(-(2**24))
    shared[0, 1] = np.float32(0)

    # Cast + first-route copy + ordered FP32 Add model.
    actual = routes[0].copy()
    for route in routes[1:]:
        temp = route.copy()
        np.add(actual, temp, out=actual)
    # Independent pairwise oracle: exact BF16 inputs widened to FP32, then
    # each FP32 pair added in FP64 before rounding at that route boundary.
    expected = routes[0].copy()
    for route in routes[1:]:
        expected = (expected.astype(np.float64) + route.astype(np.float64)).astype(np.float32)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    assert actual[0, 1] == 0
    reordered = np.float32(routes[0, 0, 1] + routes[2, 0, 1]) + routes[1, 0, 1]
    assert reordered == 1

    routed = round_bf16(actual)
    result = round_bf16(expand(routed) + shared)
    oracle = round_bf16((expand(round_bf16(expected)).astype(np.float64)
                         + shared.astype(np.float64)).astype(np.float32))
    np.testing.assert_array_equal(result, oracle)
    assert result[0, 0] == 0x3F80
    assert round_bf16(actual + shared)[0, 0] == 0x3F81
    print(f"PASS: {raw.size} finite BF16 encodings; 128x7168 ordered TopK8; "
          "routed/shared rounding witness. Device codegen/NaN payloads NOT_RUN.")


if __name__ == "__main__":
    run()
