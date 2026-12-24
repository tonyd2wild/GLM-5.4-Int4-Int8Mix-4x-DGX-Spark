# SPDX-License-Identifier: Apache-2.0
"""Just enough of `triton.language` in torch to run one kernel's source on a CPU,
program by program. It checks the algorithm, addressing and masks. It does not
check Triton compilation, shared memory, speed or GPU rounding of `tl.dot`.
Every load/store is bounds-checked: an active out-of-range lane raises."""
import itertools
import sys
import types

import torch


class Ptr:
    def __init__(self, raw, off, dtype):
        self.raw, self.off, self.dtype = raw, off, dtype  # off: bytes, int64

    def __add__(self, n):
        n = torch.as_tensor(n)
        return Ptr(self.raw, self.off + n.to(torch.int64) * self.dtype.itemsize, self.dtype)

    def __getitem__(self, i):
        return Ptr(self.raw, self.off[i], self.dtype)

    def to(self, t):
        assert isinstance(t, tuple) and t[0] == "ptr"
        assert bool((self.off % t[1].itemsize == 0).all()), "misaligned pointer cast"
        return Ptr(self.raw, self.off, t[1])


def ptr(t):
    raw = torch.tensor([], dtype=torch.uint8).set_(t.untyped_storage())
    return Ptr(raw, torch.tensor(t.storage_offset() * t.element_size()), t.dtype)


def _lanes(p, mask):
    shape = p.off.shape if mask is None else torch.broadcast_shapes(p.off.shape, mask.shape)
    off = p.off.expand(shape)
    m = torch.ones(shape, dtype=torch.bool) if mask is None else mask.expand(shape)
    act = off[m]
    if act.numel():
        assert int(act.min()) >= 0 and int(act.max()) + p.dtype.itemsize <= p.raw.numel(), "OOB"
    return off, m


def load(p, mask=None, other=0):
    off, m = _lanes(p, mask)
    out = torch.full(off.shape, other, dtype=p.dtype)
    idx = off[m][:, None] + torch.arange(p.dtype.itemsize)
    out[m] = p.raw[idx].contiguous().view(p.dtype).view(-1)
    return out


def store(p, v, mask=None):
    off, m = _lanes(p, mask)
    v = v.expand(off.shape).to(p.dtype)[m].contiguous()
    idx = off[m][:, None] + torch.arange(p.dtype.itemsize)
    assert idx.unique().numel() == idx.numel(), "two lanes store to one address"
    p.raw[idx] = v.view(torch.uint8).view(idx.shape)


_to = torch.Tensor.to


def _tensor_to(self, *a, bitcast=False, **k):
    return self.view(a[0]) if bitcast else _to(self, *a, **k)


def install():
    torch.Tensor.to = _tensor_to
    pid = [0, 0, 0]
    tl = types.SimpleNamespace(
        constexpr=object, float32=torch.float32, bfloat16=torch.bfloat16, int32=torch.int32,
        int64=torch.int64, float8e4nv=torch.float8_e4m3fn, pointer_type=lambda d: ("ptr", d),
        program_id=lambda i: torch.tensor(pid[i], dtype=torch.int32),
        arange=lambda a, b: torch.arange(a, b, dtype=torch.int32),
        load=load, store=store, trans=lambda x: x.transpose(0, 1),
        dot=lambda a, b: a.float() @ b.float(),
        full=lambda s, v, d: torch.full(s, v, dtype=d), zeros=lambda s, d: torch.zeros(s, dtype=d),
        where=torch.where, maximum=torch.maximum, max=lambda x, axis: x.amax(axis),
        sum=lambda x, axis: x.sum(axis), exp=torch.exp, log=torch.log,
    )

    class Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def run(*args, num_warps=None, num_stages=None, **kw):
                args = [ptr(a) if isinstance(a, torch.Tensor) else a for a in args]
                for p in itertools.product(*map(range, grid)):
                    pid[: len(p)] = p
                    self.fn(*args, **kw)
            return run

    triton = types.SimpleNamespace(jit=Kernel, cdiv=lambda a, b: -(-a // b))
    mod = types.ModuleType("vllm.triton_utils")
    mod.tl, mod.triton = tl, triton
    sys.modules.setdefault("vllm", types.ModuleType("vllm"))
    sys.modules["vllm.triton_utils"] = mod
