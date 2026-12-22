"""Portable stand-ins for the ``flash_attn`` entry points Direct3D-V3 and VecShape use.

Direct3D-V3's sparse attention imports ``flash_attn`` directly and calls
``flash_attn_qkvpacked_func``, ``flash_attn_varlen_qkvpacked_func`` and
``flash_attn_varlen_kvpacked_func``; VecShape's dense DiT calls ``flash_attn_func``.
None of those exist on ROCm/gfx1151. This module reimplements each on
``torch.nn.functional.scaled_dot_product_attention`` so a copy of the model runs with
only its ``import flash_attn`` line swapped for
``from thenoise.dit.direct3dv3 import flash_attn_compat as flash_attn`` (or a direct
``from ... import flash_attn_func``).

Layouts (verified against the released model, hidden 1536 / heads 16 / head_dim 96):

* ``flash_attn_func(q, k, v)`` — dense full attention; ``q``/``k``/``v`` are
  ``[B, L, H, C]``, every query attends across its row's whole key sequence; returns
  ``[B, Sq, H, C]``. VecShape's path.
* ``flash_attn_qkvpacked_func(qkv)``  — ``qkv`` is ``[B, N, 3, H, C]``, full
  bidirectional attention across the ``N`` of each row, returns ``[B, N, H, C]``.
  This is the uniform-window fast path (every window exactly ``window_size``).
* ``flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen)`` — ``qkv`` is
  ``[total, 3, H, C]``, ``cu_seqlens`` is ``[S+1]`` segment boundaries; each
  segment attends only to itself; returns ``[total, H, C]``. The ragged tail.
* ``flash_attn_varlen_kvpacked_func(q, kv, cu_q, cu_kv, max_q, max_kv)`` — ``q``
  is ``[total_q, H, C]``, ``kv`` is ``[total_kv, 2, H, C]``; segment ``i`` of
  ``q`` attends to segment ``i`` of ``kv`` (self or a shared context); returns
  ``[total_q, H, C]``.

All are non-causal, dropout-free, with scale ``C**-0.5``. Empty segments never
reach these (the window partition drops zero-length windows upstream).
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

# ``scaled_dot_product_attention`` is the only path implemented today, and every
# entry point below uses it. The env var is a forward hook for a device backend
# (ROCm flash-attn, FlexAttention); a value other than ``sdpa`` fails loudly now
# rather than being silently ignored, so a perf experiment cannot be fooled into
# thinking it exercised a backend that is not wired up.
_BACKEND = os.environ.get("THENOISE_D3V3_ATTN", "sdpa").lower()
if _BACKEND != "sdpa":  # pragma: no cover - only trips once a device backend exists
    raise RuntimeError(
        f"THENOISE_D3V3_ATTN={_BACKEND!r} is not implemented; this build only "
        "supports 'sdpa' attention."
    )


def _pad_flat(x: torch.Tensor, cu_seqlens: torch.Tensor, max_len: int):
    """Scatter a packed ``[total, H, C]`` into ``[S, max_len, H, C]``.

    Returns the padded tensor and the flat ``(segment * max_len + position)``
    index of every real token, in original token order (so ``_unpad_flat`` of a
    same-shaped padded tensor recovers the input order exactly).
    """
    segments = cu_seqlens.shape[0] - 1
    total, H, C = x.shape
    # segment id and start-relative position of each packed token.
    token_ids = torch.arange(total, device=x.device)
    segment = torch.searchsorted(cu_seqlens[1:].contiguous(), token_ids, right=True)
    position = token_ids - cu_seqlens[segment]
    dest = segment * max_len + position
    padded = x.new_zeros((segments * max_len, H, C))
    padded.index_copy_(0, dest, x)
    return padded.view(segments, max_len, H, C), dest


def _unpad_flat(padded: torch.Tensor, dest: torch.Tensor) -> torch.Tensor:
    """Gather the real ``[total, H, C]`` rows out of a ``[S, max_len, H, C]``."""
    flat = padded.reshape(-1, padded.shape[-2], padded.shape[-1])
    return flat.index_select(0, dest)


def _varlen_attention(q, k, v, cu_q, cu_k, max_q, max_k, softmax_scale):
    """Per-segment attention: segment ``i`` of ``q`` attends to segment ``i`` of ``k``/``v``.

    ``q`` is ``[total_q, H, C]``; ``k``/``v`` are ``[total_k, H, C]``. Segments are
    independent and paired by index. Padded query rows compute garbage and are
    discarded on the way out.
    """
    if cu_q.shape[0] != cu_k.shape[0]:
        raise ValueError(
            "varlen attention pairs segment i of q with segment i of k/v; "
            f"got {cu_q.shape[0] - 1} query segments and {cu_k.shape[0] - 1} key segments"
        )
    q_pad, dest_q = _pad_flat(q, cu_q, max_q)          # [S, max_q, H, C]
    k_pad, _ = _pad_flat(k, cu_k, max_k)               # [S, max_k, H, C]
    v_pad, _ = _pad_flat(v, cu_k, max_k)

    lengths_k = cu_k[1:] - cu_k[:-1]                   # [S]
    key_mask = (torch.arange(max_k, device=q.device)[None, :] < lengths_k[:, None])
    key_mask = key_mask[:, None, None, :]              # [S, 1, 1, max_k] bool, True=attend

    q_pad = q_pad.transpose(1, 2)                      # [S, H, max_q, C]
    k_pad = k_pad.transpose(1, 2)
    v_pad = v_pad.transpose(1, 2)

    out = F.scaled_dot_product_attention(
        q_pad, k_pad, v_pad, attn_mask=key_mask, scale=softmax_scale
    )
    out = out.transpose(1, 2)                          # [S, max_q, H, C]
    return _unpad_flat(out, dest_q)


def _segment_bounds(cu_seqlens: torch.Tensor):
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    return int(lengths.max().item()), lengths


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **_ignored):
    """``[B, Sq, H, C]``/``[B, Sk, H, C]`` dense attention -> ``[B, Sq, H, C]``.

    The plain (non-packed, non-varlen) entry point VecShape's DiT and decoder call.
    Every query attends across the whole key sequence of its row; batch and head axes
    are carried straight into scaled-dot-product attention.
    """
    assert dropout_p == 0.0 and not causal, "this shim serves inference: no dropout/causal"
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
    )
    return out.transpose(1, 2).contiguous()


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False, **_ignored):
    """``[B, N, 3, H, C]`` -> ``[B, N, H, C]``; every row attends across its ``N``."""
    assert dropout_p == 0.0 and not causal, "this shim serves inference: no dropout/causal"
    q, k, v = qkv.unbind(dim=2)                        # each [B, N, H, C]
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
    )
    return out.transpose(1, 2).contiguous()            # [B, N, H, C]


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p=0.0,
                                     softmax_scale=None, causal=False, **_ignored):
    """``[total, 3, H, C]`` packed by ``cu_seqlens`` -> ``[total, H, C]`` (segment-local)."""
    assert dropout_p == 0.0 and not causal, "this shim serves inference: no dropout/causal"
    q, k, v = qkv.unbind(dim=1)                        # each [total, H, C]
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    max_len, _ = _segment_bounds(cu_seqlens)
    return _varlen_attention(q, k, v, cu_seqlens, cu_seqlens, max_len, max_len, scale)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                                    max_seqlen_k, dropout_p=0.0, softmax_scale=None,
                                    causal=False, **_ignored):
    """``q`` ``[total_q, H, C]`` and ``kv`` ``[total_kv, 2, H, C]`` packed by their
    ``cu_seqlens``; paired segments attend -> ``[total_q, H, C]``."""
    assert dropout_p == 0.0 and not causal, "this shim serves inference: no dropout/causal"
    k, v = kv.unbind(dim=1)                            # each [total_kv, H, C]
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    max_q, _ = _segment_bounds(cu_seqlens_q)
    max_k, _ = _segment_bounds(cu_seqlens_k)
    return _varlen_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, max_q, max_k, scale)


__all__ = [
    "flash_attn_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_varlen_qkvpacked_func",
    "flash_attn_varlen_kvpacked_func",
]
