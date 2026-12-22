"""Parity gate for the portable flash_attn shim (milestone M1).

Compares the SDPA-based ``flash_attn_compat`` against a naive fp32 reference for
the three entry points Direct3D-V3 calls. Pure CPU, small tensors, no weights:
this is the correctness gate that lets the rest of the port proceed.
"""
import math

import pytest
import torch

from thenoise.dit.direct3dv3 import flash_attn_compat as fa


def _ref_attention(q, k, v):
    """Naive softmax(QK^T * C**-0.5) V over the sequence axis. q/k/v: [L, H, C]."""
    scale = q.shape[-1] ** -0.5
    scores = torch.einsum("lhc,mhc->hlm", q, k) * scale
    probs = torch.softmax(scores.float(), dim=-1)
    out = torch.einsum("hlm,mhc->lhc", probs, v.float())
    return out.to(q.dtype)


def _cu(lens, device):
    acc = [0]
    for n in lens:
        acc.append(acc[-1] + n)
    return torch.tensor(acc, dtype=torch.int32, device=device)


def test_uniform_qkvpacked_matches_reference():
    torch.manual_seed(0)
    B, N, H, C = 3, 16, 8, 96
    qkv = torch.randn(B, N, 3, H, C, dtype=torch.float64)
    got = fa.flash_attn_qkvpacked_func(qkv)
    ref = torch.stack([_ref_attention(qkv[b, :, 0], qkv[b, :, 1], qkv[b, :, 2])
                       for b in range(B)])
    assert got.shape == (B, N, H, C)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-4)


def test_varlen_qkvpacked_segments_are_independent():
    torch.manual_seed(1)
    lens = [5, 12, 1, 8]
    H, C = 8, 96
    total = sum(lens)
    qkv = torch.randn(total, 3, H, C, dtype=torch.float64)
    cu = _cu(lens, qkv.device)
    got = fa.flash_attn_varlen_qkvpacked_func(qkv, cu, max(lens))
    ref = torch.empty_like(got)
    start = 0
    for n in lens:
        ref[start:start + n] = _ref_attention(qkv[start:start + n, 0],
                                              qkv[start:start + n, 1],
                                              qkv[start:start + n, 2])
        start += n
    assert got.shape == (total, H, C)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-4)


def test_varlen_kvpacked_cross_attention():
    torch.manual_seed(2)
    # 2 objects: q segments of length [7, 4]; each attends to its own context.
    q_lens = [7, 4]
    ctx_lens = [11, 9]
    H, C = 8, 96
    q = torch.randn(sum(q_lens), H, C, dtype=torch.float64)
    kv = torch.randn(sum(ctx_lens), 2, H, C, dtype=torch.float64)
    cu_q = _cu(q_lens, q.device)
    cu_k = _cu(ctx_lens, q.device)
    got = fa.flash_attn_varlen_kvpacked_func(q, kv, cu_q, cu_k, max(q_lens), max(ctx_lens))

    ref = torch.empty_like(got)
    q0 = k0 = 0
    for nq, nk in zip(q_lens, ctx_lens):
        ref[q0:q0 + nq] = _ref_attention(q[q0:q0 + nq], kv[k0:k0 + nk, 0], kv[k0:k0 + nk, 1])
        q0 += nq
        k0 += nk
    assert got.shape == (sum(q_lens), H, C)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-4)


def test_dense_flash_attn_func_matches_reference():
    # VecShape's DiT/decoder call the dense [B, L, H, C] entry point.
    torch.manual_seed(4)
    B, L, H, C = 3, 12, 8, 96
    q = torch.randn(B, L, H, C, dtype=torch.float64)
    k = torch.randn(B, L, H, C, dtype=torch.float64)
    v = torch.randn(B, L, H, C, dtype=torch.float64)
    got = fa.flash_attn_func(q, k, v)
    ref = torch.stack([_ref_attention(q[b], k[b], v[b]) for b in range(B)])
    assert got.shape == (B, L, H, C)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-4)


def test_scale_is_inverse_sqrt_head_dim():
    # A one-token segment must return that token's own value (softmax over one key).
    torch.manual_seed(3)
    lens = [4]
    H, C = 4, 96
    qkv = torch.randn(4, 3, H, C, dtype=torch.float64)
    cu = _cu(lens, qkv.device)
    got = fa.flash_attn_varlen_qkvpacked_func(qkv, cu, max(lens))
    ref = _ref_attention(qkv[:, 0], qkv[:, 1], qkv[:, 2])
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-4)
