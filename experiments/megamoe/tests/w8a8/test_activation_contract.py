# Copyright (c) 2026, Lu Lu

"""CPU contract tests for the W8A8 SiTU-GLU activation wiring.

Covers the shared resolver contract (same shape as the BF16/W4A8 lines), the
situ math helpers against an autograd oracle, and the saved-plane layout gate
that keeps the SwiGLU clip bit-masks away from SiTU-GLU.
"""

import math

import pytest
import torch

from deep_ep_experimental.megamoe._activation import (
    _KIMI_SITU_BETA_GATE_DEFAULT,
    _KIMI_SITU_BETA_UP_DEFAULT,
    _resolve_activation,
)
from deep_ep_experimental.megamoe._w8a8 import _saved_gate_up_planes
from experiments.megamoe.tests.w8a8.training_reference import (
    _resolve_situ_betas,
    _situ_backward_fp32,
    _situ_forward_fp32,
)


class TestResolveActivation:
    def test_swiglu_unchanged(self):
        assert _resolve_activation("swiglu", None) == ("swiglu", 0.0, 0.0)
        assert _resolve_activation("swiglu", 4.5) == ("swiglu", 4.5, 0.0)

    def test_situ_tuple_and_defaults(self):
        assert _resolve_activation("situglu", None) == ("situglu", 4.0, 25.0)
        assert _KIMI_SITU_BETA_GATE_DEFAULT == 4.0
        assert _KIMI_SITU_BETA_UP_DEFAULT == 25.0
        assert _resolve_activation("situglu", (3.0, 7.5)) == ("situglu", 3.0, 7.5)
        # beta_up None/0 -> linear up sentinel.
        assert _resolve_activation("situglu", (4.0, None)) == ("situglu", 4.0, 0.0)
        assert _resolve_activation("situglu", (4.0, 0)) == ("situglu", 4.0, 0.0)
        # beta_gate None -> K3 default.
        assert _resolve_activation("situglu", (None, 8.0)) == ("situglu", 4.0, 8.0)

    def test_situ_name_normalization(self):
        assert _resolve_activation("SiTU-GLU", (4.0, 25.0)) == ("situglu", 4.0, 25.0)
        assert _resolve_activation("situ_glu", (4.0, 25.0)) == ("situglu", 4.0, 25.0)

    def test_cross_family_type_errors(self):
        with pytest.raises(TypeError, match="tuple"):
            _resolve_activation("swiglu", (4.0, 25.0))
        with pytest.raises(TypeError, match="situglu"):
            _resolve_activation("situglu", 4.0)

    def test_unknown_name_rejected(self):
        with pytest.raises(NotImplementedError):
            _resolve_activation("swigluoai", None)

    def test_beta_validation(self):
        with pytest.raises(ValueError, match="beta_gate"):
            _resolve_activation("situglu", (0.0, 25.0))
        with pytest.raises(ValueError, match="beta_gate"):
            _resolve_activation("situglu", (-1.0, 25.0))
        with pytest.raises(ValueError, match="beta_up"):
            _resolve_activation("situglu", (4.0, -0.5))
        with pytest.raises((TypeError, ValueError)):
            _resolve_activation("situglu", (4.0, (1.0, 2.0)))
        with pytest.raises(ValueError, match="situglu"):
            _resolve_activation("situglu", (4.0, 25.0, 1.0))

    def test_situ_betas_helper_matches_resolver(self):
        assert _resolve_situ_betas(None) == (4.0, 25.0)
        assert _resolve_situ_betas((3.0, None)) == (3.0, 0.0)


class SituContract(torch.autograd.Function):
    """The documented SiTU-GLU value, differentiated by autograd."""

    @staticmethod
    def forward(ctx, gate, up, beta_gate, beta_up):
        ctx.save_for_backward(gate, up)
        ctx.betas = (beta_gate, beta_up)
        t1 = torch.tanh(gate / beta_gate)
        a = beta_gate * t1 * torch.sigmoid(gate)
        b = beta_up * torch.tanh(up / beta_up) if beta_up > 0 else up
        return a * b

    @staticmethod
    def backward(ctx, grad):
        gate, up = ctx.saved_tensors
        beta_gate, beta_up = ctx.betas
        t1 = torch.tanh(gate / beta_gate)
        sig = torch.sigmoid(gate)
        a = beta_gate * t1 * sig
        if beta_up > 0:
            t2 = torch.tanh(up / beta_up)
            b = beta_up * t2
            dup = (grad * a) * (1.0 - t2 * t2)
        else:
            b = up
            dup = grad * a
        a_prime = (1.0 - t1 * t1) * sig + ((t1 * sig) * (1.0 - sig)) * beta_gate
        return grad * b * a_prime, grad * a, None, None


class TestSituMath:
    RNG = torch.Generator().manual_seed(20261225)

    def _inputs(self, scale, n=64):
        # The geometry must sit in the softcap nonlinear region: at |x| << beta
        # tanh(x/beta) ~ x/beta and SiTU-GLU degenerates into SwiGLU (the two
        # families become numerically indistinguishable).
        gate = (torch.rand((n, 32), generator=self.RNG) * 2 - 1) * scale
        up = (torch.rand((n, 32), generator=self.RNG) * 2 - 1) * scale
        return gate, up

    def test_forward_matches_contract(self):
        gate, up = self._inputs(6.0)
        bg, bu = 4.0, 25.0
        expected = SituContract.apply(gate, up, bg, bu)
        got = _situ_forward_fp32(torch.cat((gate, up), dim=-1), (bg, bu))
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)

    def test_softcap_boundedness(self):
        gate, up = self._inputs(40.0)
        bg, bu = 4.0, 25.0
        # A(g) = bg*tanh(g/bg)*sigmoid(g) is bounded by bg; B(u) = bu*tanh(u/bu) by bu.
        gate_act = bg * torch.tanh(gate / bg) * torch.sigmoid(gate)
        up_act = bu * torch.tanh(up / bu)
        assert float(gate_act.abs().max()) <= bg * (1.0 + 1e-6)
        assert float(up_act.abs().max()) <= bu * (1.0 + 1e-6)
        recomputed = SituContract.apply(gate, up, bg, bu)
        assert bool(torch.isfinite(recomputed).all())
        assert float(recomputed.abs().max()) <= bg * bu * (1.0 + 1e-6)

    def test_linear_up_matches_contract(self):
        gate, up = self._inputs(6.0)
        bg, bu = 4.0, 0.0
        expected = SituContract.apply(gate, up, bg, bu)
        got = _situ_forward_fp32(torch.cat((gate, up), dim=-1), (bg, bu))
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)

    def test_backward_matches_autograd(self):
        for betas in ((4.0, 25.0), (4.0, 0.0), (2.0, 8.0)):
            gate, up = self._inputs(6.0)
            gate64 = gate.double().requires_grad_(True)
            up64 = up.double().requires_grad_(True)
            # Plain autograd through the contract value (a custom Function's
            # backward would reintroduce its own formula under test).
            bg, bu = betas
            t1 = torch.tanh(gate64 / bg)
            a = bg * t1 * torch.sigmoid(gate64)
            b = bu * torch.tanh(up64 / bu) if bu > 0 else up64
            value = a * b
            dh = torch.randn(value.shape, generator=self.RNG, dtype=torch.float64)
            dg, du = torch.autograd.grad(value, (gate64, up64), dh)
            _, dg_ref, du_ref = _situ_backward_fp32(dh.float(), torch.cat((gate, up), dim=-1), betas)
            # The reference returns BF16 gradients (the kernel's dZ plane dtype),
            # so the tolerance covers one BF16 quantum, not FP64 exactness.
            torch.testing.assert_close(dg_ref.double(), dg, rtol=2e-2, atol=1e-3)
            torch.testing.assert_close(du_ref.double(), du, rtol=2e-2, atol=1e-3)

    def test_situ_differs_from_swiglu_in_nonlinear_region(self):
        gate, up = self._inputs(8.0)
        situ = _situ_forward_fp32(torch.cat((gate, up), dim=-1), (4.0, 25.0))
        swiglu = torch.nn.functional.silu(gate) * up
        assert float((situ - swiglu).abs().max()) > 1e-2 * float(swiglu.abs().max())


class TestSavedPlaneGate:
    FFN = 64

    def _raw(self, width, rows=32):
        return torch.zeros((rows, width), dtype=torch.uint8)

    def _width(self, situ):
        # gate data + gate scale + up data + up scale (+ 3 clip masks for swiglu).
        return 2 * self.FFN + 2 * (self.FFN // 32) + (0 if situ else 3 * (self.FFN // 8))

    def test_swiglu_planes_include_masks(self):
        planes = _saved_gate_up_planes(self._raw(self._width(situ=False)), 8, self.FFN, 4.0)
        assert len(planes) == 7

    def test_swiglu_without_limit_has_no_masks(self):
        planes = _saved_gate_up_planes(self._raw(self._width(situ=True)), 8, self.FFN, 0.0)
        assert len(planes) == 4

    def test_situ_never_allocates_mask_planes(self):
        # beta_gate > 0 must not open the SwiGLU clip-mask planes.
        planes = _saved_gate_up_planes(self._raw(self._width(situ=True)), 8, self.FFN, 4.0, situ=True)
        assert len(planes) == 4
        assert not any(p.dtype == torch.uint8 and p.dim() == 2 and p.shape[1] == self.FFN // 8 for p in planes)


class TestSharedSavedStateContract:
    """The fused shared expert's persisted state sizes from the normalized
    SwiGLU clamp slot: SiTU-GLU callers pass 0 there (betas travel separately),
    so its byte layout never reserves the three clip-mask planes either."""

    ROWS, FFN = 32, 128

    def _bytes(self, limit):
        from deep_ep_experimental.megamoe._gate_up import shared_buffer

        x = torch.empty((self.ROWS, 64), dtype=torch.bfloat16)
        state = shared_buffer(x, self.FFN, "mxfp8", limit)
        size = self.ROWS * self.FFN
        # Gate, Up, two E8M0 scale planes, plus the three clip masks only when
        # the (normalized) limit is truthy.
        expected = 2 * size + 2 * (size // 32) + (3 * (size // 8) if limit else 0)
        assert state.numel() == expected
        return state

    def test_situ_shared_state_has_no_mask_planes(self):
        # beta_gate > 0 reaches the shared helpers as 0 (ctx.shared_limit).
        self._bytes(0.0)

    def test_swiglu_shared_state_keeps_masks(self):
        self._bytes(4.0)

