# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fp8_ds_mla sparse MLA attention for SM12x (RTX Blackwell sm_120, GB10 sm_121).

FlashMLA ships SM90 and SM100 code only. This is the one entry point
`FlashMLASparseImpl._fp8_flash_mla_kernel` needs on SM12x, for one bank of
explicit KV slots per query row: the 2048-wide DSA top-k, or the 128-token
sliding window of GLM-5.4's second loop pass.

Contract (that of `flash_mla_with_kvcache` with `indices`):
  q        bf16  [b, s, h, 576]   512 NoPE + 64 RoPE
  k_cache  uint8 [pages, page, 1, 656], any page stride
  indices  int32 [b, s, topk]     page * page_size + offset, -1 invalid
  returns  bf16 [b, s, h, 512], fp32 natural-log LSE [b, h, s]
Empty rows give (0, -inf); native FlashMLA gives (0, +inf). GLM-5.4's
`merge_banks` treats both as an empty side.

Credits. The kernel is derived from `_fused_gather_dequant_attn_kernel` in
CosmicRaisins/glm-5.2-gb10 `kernels/sm12x_sparse_mla_attn.py` (Apache-2.0,
Copyright 2026 CosmicRaisins and contributors), itself on the portable sm12x
sparse-MLA lineage of vLLM and jasl; head-padding removal by back199640 and
CosmicRaisins. See licenses/ next to the overlay set. Changes here:
  * normalises, takes the LSE and writes bf16 in the kernel: no fp32
    [T, H, 576] state tensors and no finishing launch;
  * addresses pages by stride, so hybrid KV layouts whose blocks are padded
    apart work without a copy;
  * reads each fp32 scale with one load instead of four byte loads;
  * sums the softmax weights as rounded for the value product, so they
    normalise to one;
  * optional split of the candidate axis across thread blocks for decode.
"""

import os

import torch

from vllm.triton_utils import tl, triton

NOPE_DIM = 512
ROPE_DIM = 64
ENTRY_BYTES = 656  # 512 fp8_e4m3 | 4 fp32 scales | 64 bf16

# The largest tiles that fit SM12x's 99 KB of shared memory (measured by the
# upstream port on sm_120 / sm_121; two stages or 64 candidates overflow it).
_HEAD_BLOCK = 16
_BLOCK_N = 32

# Thread blocks per row for batches of at most _SPLIT_MAX_ROWS rows. 1 = off.
_SPLITS = int(os.environ.get("VLLM_SM12X_SPARSE_MLA_SPLITS", "1"))
_SPLIT_MAX_ROWS = 32


@triton.jit
def _fp8_sparse_mla_kernel(
    q_ptr,
    cache_ptr,
    indices_ptr,
    out_ptr,
    lse_ptr,
    stride_q_t,
    stride_q_h,
    stride_page,
    stride_row,
    stride_idx_t,
    total_slots,
    num_candidates,
    scale,
    NUM_HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    head_mask = heads < NUM_HEADS
    nope = tl.arange(0, 512)
    rope = tl.arange(0, 64)

    q_rows = q_ptr + token * stride_q_t + heads[:, None] * stride_q_h
    q_nope = tl.load(q_rows + nope[None, :], mask=head_mask[:, None], other=0.0)
    q_rope = tl.load(q_rows + 512 + rope[None, :], mask=head_mask[:, None], other=0.0)

    run_max = tl.full((HEAD_BLOCK,), float("-inf"), tl.float32)
    run_sum = tl.zeros((HEAD_BLOCK,), tl.float32)
    run_acc = tl.zeros((HEAD_BLOCK, 512), tl.float32)

    base_cols = tl.arange(0, BLOCK_N)
    for first in range(0, num_candidates, BLOCK_N):
        cols = first + base_cols
        slot = tl.load(
            indices_ptr + token * stride_idx_t + cols,
            mask=cols < num_candidates,
            other=-1,
        )
        live = (slot >= 0) & (slot < total_slots)
        safe = tl.where(live, slot, 0)
        page = safe // PAGE
        row = safe - page * PAGE
        # Byte offsets pass 2^31 on any real cache.
        offset = page.to(tl.int64) * stride_page + row.to(tl.int64) * stride_row
        rows = cache_ptr + offset[:, None]
        live_rows = live[:, None]

        codes = tl.load(rows + nope[None, :], mask=live_rows, other=0)
        vals = codes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale_ptr = (rows + 512).to(tl.pointer_type(tl.float32))
        scales = tl.load(scale_ptr + nope[None, :] // 128, mask=live_rows, other=0.0)
        k_nope = (vals * scales).to(tl.bfloat16)
        rope_ptr = (rows + 528).to(tl.pointer_type(tl.bfloat16))
        k_rope = tl.load(rope_ptr + rope[None, :], mask=live_rows, other=0.0)

        scores = tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(q_rope, tl.trans(k_rope))
        scores = tl.where(live[None, :], scores * scale, float("-inf"))

        new_max = tl.maximum(run_max, tl.max(scores, axis=1))
        ref = tl.where(new_max == float("-inf"), 0.0, new_max)
        decay = tl.exp(run_max - ref)  # 0 while the head has seen no key
        p = tl.exp(scores - ref[:, None]).to(tl.bfloat16)
        run_acc = run_acc * decay[:, None] + tl.dot(p, k_nope)
        run_sum = run_sum * decay + tl.sum(p.to(tl.float32), axis=1)
        run_max = new_max

    seen = run_sum > 0.0
    denom = tl.where(seen, run_sum, 1.0)
    lse = tl.where(seen, tl.log(denom) + run_max, float("-inf"))
    values = (run_acc / denom[:, None]).to(tl.bfloat16)
    row_out = token * NUM_HEADS + heads
    tl.store(lse_ptr + row_out, lse, mask=head_mask)
    tl.store(
        out_ptr + row_out[:, None] * 512 + nope[None, :],
        values,
        mask=head_mask[:, None],
    )


def _attend(
    q: torch.Tensor, cache: torch.Tensor, indices: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """`q` [t, h, 576], `cache` [pages, page, 656], `indices` [t, k] ->
    values [t, h, 512] and LSE [t, h]."""
    tokens, heads, _ = q.shape
    out = torch.empty((tokens, heads, NOPE_DIM), dtype=q.dtype, device=q.device)
    lse = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    if tokens:
        _fp8_sparse_mla_kernel[(tokens, triton.cdiv(heads, _HEAD_BLOCK))](
            q,
            cache,
            indices,
            out,
            lse,
            q.stride(0),
            q.stride(1),
            cache.stride(0),
            cache.stride(1),
            indices.stride(0),
            cache.shape[0] * cache.shape[1],
            indices.shape[1],
            float(scale),
            NUM_HEADS=heads,
            PAGE=cache.shape[1],
            HEAD_BLOCK=_HEAD_BLOCK,
            BLOCK_N=_BLOCK_N,
            num_warps=4,
            num_stages=1,
        )
    return out, lse


def merge_splits(
    out: torch.Tensor, lse: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """One softmax out of disjoint candidate splits: `out` [t, n, h, d] and
    `lse` [t, n, h], -inf where a split is empty."""
    top = lse.amax(1)
    seen = top > float("-inf")
    ref = torch.where(seen, top, 0.0)
    weights = torch.exp(lse - ref[:, None])
    denom = torch.where(seen, weights.sum(1), 1.0)
    merged = (weights[..., None] * out.float()).sum(1) / denom[..., None]
    total = torch.where(seen, torch.log(denom) + ref, float("-inf"))
    return merged.to(out.dtype), total


def flash_mla_with_kvcache_sm12x(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    topk_length: torch.Tensor | None = None,
    splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """See the module docstring. `topk_length` [b] keeps the first entries of
    every row of its batch."""
    if q.dim() != 4 or q.shape[-1] != NOPE_DIM + ROPE_DIM or q.dtype != torch.bfloat16:
        raise ValueError(f"expected bf16 q [b, s, h, 576], got {q.dtype} {q.shape}")
    if (
        k_cache.dim() != 4
        or k_cache.shape[2:] != (1, ENTRY_BYTES)
        or k_cache.dtype != torch.uint8
        or k_cache.stride(-1) != 1
    ):
        raise ValueError(
            "SM12x sparse MLA reads the 656-byte fp8_ds_mla cache only, got "
            f"{k_cache.dtype} {tuple(k_cache.shape)}"
        )
    # The scales are read as fp32 and the RoPE tail as bf16.
    if k_cache.stride(0) % 4 or k_cache.stride(1) % 4 or k_cache.storage_offset() % 4:
        raise ValueError("fp8_ds_mla rows must be 4-byte aligned")
    b, s, h, _ = q.shape
    topk = indices.shape[-1]
    if indices.shape != (b, s, topk) or indices.dtype != torch.int32:
        raise ValueError(f"expected int32 indices [{b}, {s}, topk]")
    if q.stride(-1) != 1:
        q = q.contiguous()
    q = q.reshape(b * s, h, NOPE_DIM + ROPE_DIM)
    cache = k_cache.squeeze(2)
    if topk_length is not None:
        cols = torch.arange(topk, device=indices.device)
        indices = torch.where(cols < topk_length.view(b, 1, 1), indices, -1)
    rows = indices.reshape(b * s, topk)
    if rows.stride(-1) != 1:
        rows = rows.contiguous()

    n = _SPLITS if splits is None else splits
    if n > 1 and b * s <= _SPLIT_MAX_ROWS and topk > _BLOCK_N:
        width = -(-topk // (n * _BLOCK_N)) * _BLOCK_N
        n = -(-topk // width)
        if n * width != topk:
            rows = torch.nn.functional.pad(rows, (0, n * width - topk), value=-1)
        out, lse = _attend(
            q.repeat_interleave(n, 0),
            cache,
            rows.reshape(b * s * n, width),
            softmax_scale,
        )
        out, lse = merge_splits(
            out.view(b * s, n, h, NOPE_DIM), lse.view(b * s, n, h)
        )
    else:
        out, lse = _attend(q, cache, rows, softmax_scale)
    return out.view(b, s, h, NOPE_DIM), lse.view(b, s, h).transpose(1, 2)
