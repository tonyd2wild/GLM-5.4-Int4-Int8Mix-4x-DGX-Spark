# SPDX-License-Identifier: Apache-2.0
"""The per_row indexer top-k on SM12x against torch.topk: same score multiset."""
import sys
import time

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk

m = SparseIndexerTopk("auto")
bad = 0
for rows, width in ((1, 4096), (6, 65536), (12, 131072), (6, 262144)):
    x = torch.randn(rows, width, device="cuda")
    lens = torch.randint(2048, width + 1, (rows,), device="cuda", dtype=torch.int32)
    lens[0] = 100  # shorter than k
    x[torch.arange(width, device="cuda")[None] >= lens[:, None]] = float("-inf")
    choice = m._resolve_auto(x, 2048, rows)
    out = torch.empty(rows, 2048, dtype=torch.int32, device="cuda")
    ops.top_k_per_row_decode(x, 1, lens, out, rows, x.stride(0), x.stride(1), 2048)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(20):
        ops.top_k_per_row_decode(x, 1, lens, out, rows, x.stride(0), x.stride(1), 2048)
    torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 50
    ok = choice == "per_row"
    for r in range(rows):
        n = min(2048, int(lens[r]))
        got = out[r][out[r] >= 0].long()
        ok &= got.numel() == n and got.unique().numel() == n and int(got.max()) < int(lens[r])
        ok &= torch.equal(x[r, got].sort().values, x[r, : int(lens[r])].topk(n).values.sort().values)
    bad += not ok
    print("PASS" if ok else "FAIL", rows, width, choice, f"{ms:.3f} ms")
sys.exit(bool(bad))
