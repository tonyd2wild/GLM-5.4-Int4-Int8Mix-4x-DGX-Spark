# SPDX-License-Identifier: Apache-2.0
"""SM12x two-bank kernel against the fp64 reference.

  CPU (kernel source through tl_cpu_shim):  python test_sm12x_kernel.py --cpu
  Spark, inside the image with the overlays: python test_sm12x_kernel.py
"""
import argparse
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--module", default=HERE + "/../overlays/vllm/v1/attention/ops/sm12x_sparse_mla.py")
a = ap.parse_args()
import torch  # noqa: E402

if a.cpu:
    import tl_cpu_shim
    tl_cpu_shim.install()
    spec = importlib.util.spec_from_file_location("sm12x", a.module)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    dev = "cpu"
else:
    from vllm.v1.attention.ops import sm12x_sparse_mla as M
    dev = "cuda"
import reference as R  # noqa: E402

torch.manual_seed(0)
SCALE = 256 ** -0.5
fails = 0


def cache(pages, page, pad=0):
    """Pages `pad` bytes apart, as a hybrid KV layout may place them."""
    rows = R.encode(torch.randn(pages * page, 576) * 0.7).view(pages, page, 656)
    raw = torch.full((pages * (page * 656 + pad),), 255, dtype=torch.uint8)
    view = raw.as_strided((pages, page, 656), (page * 656 + pad, 656, 1))
    view.copy_(rows)
    return raw.to(dev).as_strided(view.shape, view.stride()), rows


def pick(t, k, slots, valid):
    """`valid` distinct slots per row, scattered between -1 entries."""
    idx = torch.full((t, k), -1, dtype=torch.int32)
    for i in range(t):
        n = min(valid[i], k, slots)
        idx[i, torch.randperm(k)[:n]] = torch.randperm(slots)[:n].int()
    return idx


def check(name, got, want, tol):
    global fails
    err = float((got.double().cpu() - want).abs().max()) if want.numel() else 0.0
    ok = err <= tol
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}: max err {err:.2e} (tol {tol:.0e})")


def run(q, c, idx, **kw):
    out, lse = M.flash_mla_with_kvcache_sm12x(
        q[None].to(dev), c.unsqueeze(-2), idx[None].to(dev), SCALE, **kw)
    return out[0], lse[0].T


big = not a.cpu
cases = [  # tokens, heads, topk, pages, page, pad, valid per row, splits
    ("prefix 16 heads", 3, 16, 2048 if big else 256, 80 if big else 8, 64, 0, [2048, 700, 1], 1),
    ("window 128", 4, 16, 128, 6, 64, 0, [128, 127, 33, 2], 1),
    ("empty rows", 3, 16, 128, 4, 64, 0, [0, 5, 0], 1),
    ("padded pages", 2, 16, 128, 5, 64, 4096, [128, 40], 1),
    ("256-token pages", 2, 16, 128, 3, 256, 0, [128, 90], 1),
    ("24 heads", 2, 24, 96, 4, 64, 0, [96, 10], 1),
    ("split x4", 3, 16, 256, 8, 64, 0, [256, 30, 0], 4),
    ("split x3 uneven", 2, 16, 200, 8, 64, 0, [200, 1], 3),
]
for name, t, h, k, pages, page, pad, valid, splits in cases:
    c, rows = cache(pages, page, pad)
    q = (torch.randn(t, h, 576) * 1.5).bfloat16()
    idx = pick(t, k, pages * page, valid)
    out, lse = run(q, c, idx, splits=splits)
    want, wlse = R.bank(q, rows, idx, SCALE)
    check(name + " values", out, want, 2e-2)
    seen = wlse > float("-inf")
    assert torch.equal(lse.cpu() > float("-inf"), seen), name
    check(name + " lse", lse.cpu()[seen], wlse[seen], 2e-2)

# topk_length and out-of-range slots
c, rows = cache(4, 64)
q = torch.randn(2, 16, 576).bfloat16()
idx = pick(2, 128, 256, [128, 128])
cut = idx.clone()
cut[:, 50:] = -1
out, _ = run(q, c, idx, topk_length=torch.tensor([50], dtype=torch.int32, device=dev))
check("topk_length", out, R.bank(q, rows, cut, SCALE)[0], 2e-2)
idx[:, 7] = 256
out, _ = run(q, c, idx)
check("slot past the cache", out, R.bank(q, rows, idx, SCALE)[0], 2e-2)

# The GLM-5.4 rule: two calls merged by LSE equal one softmax over both banks.
kp = 2048 if big else 256
cp, rp = cache(80 if big else 8, 64)
cw, rw = cache(6, 64)
q = (torch.randn(4, 16, 576) * 1.5).bfloat16()
ip, iw = pick(4, kp, rp.shape[0] * 64, [kp, 300, 0, 0]), pick(4, 128, 384, [128, 3, 9, 0])
(po, pl), (wo, wl) = run(q, cp, ip), run(q, cw, iw)
if a.cpu:  # merge_banks imports the whole model package; same formula
    merged, _ = M.merge_splits(torch.stack([po, wo], 1), torch.stack([pl, wl], 1))
else:
    from vllm.models.glm_loop.common.ops.kernels import merge_banks
    merged = merge_banks(po, pl, wo, wl)
check("two-bank merge", merged, R.two_bank(q, (rp, ip), (rw, iw), SCALE), 3e-2)

if big:  # serving shapes: compile fits shared memory, addresses past 2^31 bytes, timing
    slots = 3_400_000 // 64
    c = torch.zeros(slots, 64, 656, dtype=torch.uint8, device=dev)  # 2.1 GiB
    tail = R.encode(torch.randn(64, 576)).to(dev)
    c[-1] = tail
    for t, k, n in ((1, 2048, 1), (1, 2048, 4), (1, 2048, 8), (4, 2048, 1), (4, 2048, 8), (2048, 2048, 1), (2048, 128, 1)):
        idx = torch.randint(0, slots * 64, (t, k), dtype=torch.int32)
        idx[:, :64] = torch.arange(slots * 64 - 64, slots * 64)
        q = torch.randn(t, 16, 576).bfloat16()
        run(q, c, idx, splits=n)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            out, _ = run(q, c, idx, splits=n)
        torch.cuda.synchronize()
        print(f"TIME tokens={t} topk={k} splits={n}: {(time.perf_counter() - t0) * 100:.3f} ms")
        if t <= 4:
            s = idx.long()
            kv = R.decode(c[(s // 64).to(dev), (s % 64).to(dev)].cpu().view(-1, 656)).view(t, k, 576)
            w = torch.softmax(torch.einsum("thd,tkd->thk", q.double(), kv) * SCALE, -1)
            check("far slots", out, torch.einsum("thk,tkd->thd", w, kv[..., :512]), 2e-2)
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(bool(fails))
