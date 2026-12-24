"""4-node correctness, CUDA-graph wrap, and NCCL-vs-ROCE_1SHOT latency test for AR, AG, and RS."""
import os, statistics, sys, torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from roce_1shot_all_reduce import Roce1ShotAllReduce

def bench_cg(fn, warmup=10, batches=80, inner=10):
    bg = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(bg):
        for _ in range(inner): fn()
    for _ in range(warmup): bg.replay()
    torch.cuda.synchronize()
    dist.barrier()
    gs = [torch.cuda.Event(enable_timing=True) for _ in range(batches)]
    ge = [torch.cuda.Event(enable_timing=True) for _ in range(batches)]
    for i in range(batches):
        gs[i].record(); bg.replay(); ge[i].record()
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1000.0 / inner for a, b in zip(gs, ge))

def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(0)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        rank=rank, world_size=world,
    )
    gloo = dist.new_group(backend="gloo")
    comm = Roce1ShotAllReduce(gloo, torch.device("cuda:0"))
    assert not comm.disabled
    if rank == 0:
        print("=== ROCE_1SHOT v2 (AR + AG + RS) 4-Node Verification ===", flush=True)

    # 1. ALL_REDUCE BF16
    for m, h in [(1, 6144), (4, 6144), (16, 6144)]:
        max_e = 0.0
        for step in range(50):
            torch.manual_seed(100 + step * 7 + rank)
            x = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.25
            got = comm.all_reduce(x)
            ref = x.clone(); dist.all_reduce(ref)
            torch.cuda.synchronize()
            max_e = max(max_e, float((got.float() - ref.float()).abs().max().item()))
        assert max_e <= 0.02, f"AR eager err={max_e}"
        sx = torch.zeros((m, h), dtype=torch.bfloat16, device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): sy = comm.all_reduce(sx)
        max_cg = 0.0
        for rep in range(200):
            torch.manual_seed(500 + rep * 13 + rank)
            fx = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.25
            sx.copy_(fx); g.replay()
            if rep % 25 == 0 or rep == 199:
                ref = fx.clone(); dist.all_reduce(ref); torch.cuda.synchronize()
                max_cg = max(max_cg, float((sy.float() - ref.float()).abs().max().item()))
        assert max_cg <= 0.02, f"AR cg err={max_cg}"
        bx = torch.randn((m, h), dtype=torch.bfloat16, device="cuda") * 0.25
        roce_us = bench_cg(lambda: comm.all_reduce(bx))
        nccl_us = bench_cg(lambda: dist.all_reduce(bx))
        if rank == 0:
            kb = m * h * 2 / 1024.0
            print(f"[AR BF16] {m:2d}x{h} ({kb:5.1f} KiB) | err=({max_e:.4f},{max_cg:.4f}) | ROCE={roce_us:6.1f} us vs NCCL={nccl_us:6.1f} us ({nccl_us/roce_us:.2f}x)", flush=True)
        dist.barrier()

    # 2. ALL_GATHER (FP32 LSE + BF16 Q)
    for shape, dtype in [((4, 64), torch.float32), ((16, 64), torch.float32), ((4, 16, 576), torch.bfloat16), ((16, 16, 576), torch.bfloat16)]:
        max_e = 0.0
        for step in range(50):
            torch.manual_seed(2000 + step * 11 + rank)
            x = torch.randn(shape, dtype=dtype, device="cuda")
            got = comm.all_gather(x, dim=0)
            ref = torch.empty((4 * shape[0],) + shape[1:], dtype=dtype, device="cuda")
            dist.all_gather_into_tensor(ref, x)
            torch.cuda.synchronize()
            max_e = max(max_e, float((got.float() - ref.float()).abs().max().item()))
        assert max_e == 0.0, f"AG eager err={max_e}"
        sx = torch.zeros(shape, dtype=dtype, device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): sy = comm.all_gather(sx, dim=0)
        max_cg = 0.0
        for rep in range(200):
            torch.manual_seed(6000 + rep * 17 + rank)
            fx = torch.randn(shape, dtype=dtype, device="cuda")
            sx.copy_(fx); g.replay()
            if rep % 25 == 0 or rep == 199:
                ref = torch.empty((4 * shape[0],) + shape[1:], dtype=dtype, device="cuda")
                dist.all_gather_into_tensor(ref, fx); torch.cuda.synchronize()
                max_cg = max(max_cg, float((sy.float() - ref.float()).abs().max().item()))
        assert max_cg == 0.0, f"AG cg err={max_cg}"
        bx = torch.randn(shape, dtype=dtype, device="cuda")
        ro = torch.empty((4 * shape[0],) + shape[1:], dtype=dtype, device="cuda")
        roce_us = bench_cg(lambda: comm.all_gather(bx, dim=0))
        nccl_us = bench_cg(lambda: dist.all_gather_into_tensor(ro, bx))
        if rank == 0:
            kb = bx.nbytes / 1024.0
            dt = "FP32" if dtype == torch.float32 else "BF16"
            print(f"[AG {dt}] {str(shape):14s} ({kb:5.1f} KiB/r) | err=({max_e:.4f},{max_cg:.4f}) | ROCE={roce_us:6.1f} us vs NCCL={nccl_us:6.1f} us ({nccl_us/roce_us:.2f}x)", flush=True)
        dist.barrier()

    # 3. REDUCE_SCATTER BF16 (DCP cp_attn_out: movedim(0,1) -> [64, B, 512]!)
    for B, H, D in [(4, 64, 512), (16, 64, 512), (32, 64, 512)]:
        shape = (H, B, D)
        out_shape = (H // 4, B, D)
        max_e = 0.0
        for step in range(50):
            torch.manual_seed(3000 + step * 19 + rank)
            x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
            got = torch.empty(out_shape, dtype=torch.bfloat16, device="cuda")
            comm.reduce_scatter_bf16(got, x)
            ref = torch.empty(out_shape, dtype=torch.bfloat16, device="cuda")
            dist.reduce_scatter_tensor(ref, x)
            torch.cuda.synchronize()
            max_e = max(max_e, float((got.float() - ref.float()).abs().max().item()))
        assert max_e <= 0.02, f"RS eager err={max_e}"
        sx = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
        sy = torch.empty(out_shape, dtype=torch.bfloat16, device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): comm.reduce_scatter_bf16(sy, sx)
        max_cg = 0.0
        for rep in range(200):
            torch.manual_seed(7000 + rep * 23 + rank)
            fx = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
            sx.copy_(fx); g.replay()
            if rep % 25 == 0 or rep == 199:
                ref = torch.empty(out_shape, dtype=torch.bfloat16, device="cuda")
                dist.reduce_scatter_tensor(ref, fx); torch.cuda.synchronize()
                max_cg = max(max_cg, float((sy.float() - ref.float()).abs().max().item()))
        assert max_cg <= 0.02, f"RS cg err={max_cg}"
        bx = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
        bo = torch.empty(out_shape, dtype=torch.bfloat16, device="cuda")
        roce_us = bench_cg(lambda: comm.reduce_scatter_bf16(bo, bx))
        nccl_us = bench_cg(lambda: dist.reduce_scatter_tensor(bo, bx))
        if rank == 0:
            kb = bx.nbytes / 1024.0
            print(f"[RS BF16] {str(shape):14s} ({kb:6.1f} KiB tot) | err=({max_e:.4f},{max_cg:.4f}) | ROCE={roce_us:6.1f} us vs NCCL={nccl_us:6.1f} us ({nccl_us/roce_us:.2f}x)", flush=True)
        dist.barrier()

    if rank == 0:
        print("ALL ROCE_1SHOT v2 CHECKS PASSED!", flush=True)
    comm.close()
    dist.destroy_process_group(gloo)
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
