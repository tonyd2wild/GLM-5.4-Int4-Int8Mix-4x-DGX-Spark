# SPDX-License-Identifier: Apache-2.0
"""fp64 reference for the fp8_ds_mla bank attention and GLM-5.4's two-bank rule."""
import torch


def encode(kv):
    """fp32 [n, 576] -> uint8 [n, 656] with power-of-two scales per 128 values."""
    n = kv.shape[0]
    nope = kv[:, :512].float().view(n, 4, 128)
    amax = nope.abs().amax(-1).clamp_min(1e-10)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    codes = (nope / scale[..., None]).to(torch.float8_e4m3fn).view(n, 512)
    out = torch.empty(n, 656, dtype=torch.uint8)
    out[:, :512] = codes.view(torch.uint8)
    out[:, 512:528] = scale.contiguous().view(torch.uint8)
    out[:, 528:] = kv[:, 512:].bfloat16().contiguous().view(torch.uint8)
    return out


def decode(rows):
    """uint8 [n, 656] -> fp64 [n, 576]."""
    n = rows.shape[0]
    codes = rows[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(n, 4, 128)
    scale = rows[:, 512:528].contiguous().view(torch.float32)
    rope = rows[:, 528:].contiguous().view(torch.bfloat16)
    return torch.cat([(codes.double() * scale.double()[..., None]).view(n, 512), rope.double()], 1)


def bank(q, cache, idx, scale):
    """q [t,h,576], cache uint8 [pages,page,656], idx [t,k] -> fp64 values and LSE."""
    page = cache.shape[1]
    t, h, _ = q.shape
    out, lse = torch.zeros(t, h, 512).double(), torch.full((t, h), float("-inf")).double()
    for i in range(t):
        s = idx[i][(idx[i] >= 0) & (idx[i] < cache.shape[0] * page)].long()
        if s.numel():
            kv = decode(cache[s // page, s % page])
            score = q[i].double() @ kv.T * scale
            lse[i] = torch.logsumexp(score, -1)
            out[i] = torch.softmax(score, -1) @ kv[:, :512]
    return out, lse


def two_bank(q, prefix, window, scale):
    """One softmax over both banks' keys; a token in both banks counts twice."""
    kv, t, h = [], *q.shape[:2]
    out = torch.zeros(t, h, 512).double()
    for i in range(t):
        rows = []
        for cache, idx in (prefix, window):
            s = idx[i][idx[i] >= 0].long()
            rows.append(decode(cache[s // cache.shape[1], s % cache.shape[1]]))
        kv = torch.cat(rows)
        if kv.shape[0]:
            out[i] = torch.softmax(q[i].double() @ kv.T * scale, -1) @ kv[:, :512]
    return out
