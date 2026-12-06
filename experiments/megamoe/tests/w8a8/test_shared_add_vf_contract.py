"""Host mathematical/range checks, not execution of the Ascend VF.

Run directly with Python's standard library. CANN compilation, MicroAPI special
value behavior, event ordering and all-rank device bitwise checks remain NOT_RUN.
"""

import random
import struct
import unittest


def bf16_float(bits):
    return struct.unpack('<f', struct.pack('<I', bits << 16))[0]


def fp32_bits(value):
    try:
        return struct.unpack('<I', struct.pack('<f', value))[0]
    except OverflowError:
        return 0xFF800000 if value < 0 else 0x7F800000


def bf16_rint(value):
    bits = fp32_bits(value)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def fp32_add_then_bf16(left, right):
    # Inputs have already crossed their separate BF16 rounding boundaries.
    return bf16_rint(bf16_float(left) + bf16_float(right))


def exact_finite_sum(left, right):
    """Independent integer oracle in units of the BF16 minimum subnormal.

    Each finite BF16 number is an integer times 2**-133. Round the exact integer
    sum directly to nearest-even BF16, without FP32 or Python floating addition.
    """
    def units(bits):
        exponent, fraction = (bits >> 7) & 255, bits & 127
        assert exponent != 255
        magnitude = fraction if exponent == 0 else (128 + fraction) << (exponent - 1)
        return -magnitude if bits & 0x8000 else magnitude

    value = units(left) + units(right)
    if value == 0:
        return 0x8000 if left == right == 0x8000 else 0
    sign = 0x8000 if value < 0 else 0
    magnitude = abs(value)
    if magnitude < 128:
        return sign | magnitude
    shift = max(0, magnitude.bit_length() - 8)
    significand, remainder = divmod(magnitude, 1 << shift)
    if shift and (remainder > (1 << (shift - 1)) or
                  (remainder == (1 << (shift - 1)) and significand & 1)):
        significand += 1
    if significand == 256:
        significand = 128
        shift += 1
    exponent = shift + 1
    if exponent >= 255:
        return sign | 0x7F80
    return sign | (exponent << 7) | (significand - 128)


class SharedAddContractTests(unittest.TestCase):
    def test_all_finite_bf16_values_with_zero_and_unit_partners(self):
        # Includes subnormals, both signs, ties, overflow boundaries and zeros.
        for left in range(65536):
            if ((left >> 7) & 255) == 255:
                continue
            for right in (0x0000, 0x3F80, 0xBF80):
                self.assertEqual(fp32_add_then_bf16(left, right), exact_finite_sum(left, right),
                                 (hex(left), hex(right)))

    def test_random_finite_pairs_and_cancellation(self):
        rng = random.Random(20261206)
        for _ in range(20000):
            left, right = rng.randrange(65536), rng.randrange(65536)
            if ((left >> 7) & 255) == 255 or ((right >> 7) & 255) == 255:
                continue
            self.assertEqual(fp32_add_then_bf16(left, right), exact_finite_sum(left, right))
            self.assertEqual(fp32_add_then_bf16(left, left ^ 0x8000), 0)

    def test_separate_routed_rounding_is_observable(self):
        routed_fp32 = 1.0 + 2.0 ** -8
        shared_bf16 = bf16_rint(2.0 ** -8)
        preserved = fp32_add_then_bf16(bf16_rint(routed_fp32), shared_bf16)
        illegally_merged = bf16_rint(routed_fp32 + bf16_float(shared_bf16))
        self.assertEqual(preserved, 0x3F80)
        self.assertEqual(illegally_merged, 0x3F81)

    def test_signed_zero(self):
        for left, right, expected in ((0, 0, 0), (0x8000, 0, 0),
                                      (0, 0x8000, 0), (0x8000, 0x8000, 0x8000)):
            self.assertEqual(fp32_add_then_bf16(left, right), expected)

    def test_enabled_row_has_disjoint_full_vector_slots(self):
        # The device gate permits only H=7168; unpack loads are full 64-lane
        # reads. The generic UB layout's first slot is output, next is shared.
        hidden, vector = 7168, 64
        self.assertEqual(hidden % vector, 0)
        for slot_elements in (hidden, hidden + 256):
            routed_reads, shared_reads, routed_writes = set(), set(), set()
            for start in range(0, hidden, vector):
                routed = set(range(start, start + vector))
                shared = set(range(slot_elements + start, slot_elements + start + vector))
                self.assertTrue(routed.isdisjoint(shared))
                self.assertFalse(routed_writes.intersection(routed))
                routed_reads.update(routed)
                shared_reads.update(shared)
                routed_writes.update(routed)
            self.assertEqual(routed_reads, set(range(hidden)))
            self.assertEqual(routed_writes, set(range(hidden)))
            self.assertEqual(shared_reads, set(range(slot_elements, slot_elements + hidden)))
            self.assertTrue(routed_writes.isdisjoint(shared_reads))


if __name__ == '__main__':
    unittest.main()
