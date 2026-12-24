# SPDX-License-Identifier: Apache-2.0
"""Every slot's MLP output against the checkpoint evaluated in plain torch.
  probe_mlp.py MODEL [n ...]"""
import json, os, random, re, sys
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
from safetensors import safe_open
from vllm import LLM, SamplingParams

D = sys.argv[1]
S = safe_open(D + "/model.safetensors", "pt", device="cuda")
cfg = json.load(open(D + "/config.json"))["text_config"]
names = set(S.keys())
shift = cfg["loop_layers"] * (cfg["loop_cycles"] - 1)
first_coda = cfg["loop_prelude_layers"] + cfg["loop_layers"] + shift


def weight(base):
    if base + ".weight" in names:
        return S.get_tensor(base + ".weight").float()
    sc, shape = S.get_tensor(base + ".weight_scale").float(), S.get_tensor(base + ".weight_shape").tolist()
    pk = S.get_tensor(base + ".weight_packed")
    bits = 32 * pk.shape[1] // shape[1]
    q = unpack_from_int32(pk, bits, torch.Size(shape), packed_dim=1).float()
    return (q.view(shape[0], sc.shape[1], -1) * sc[..., None]).view(shape)


def mlp(base, x):
    g, u, d = (weight(f"{base}.{k}_proj") for k in ("gate", "up", "down"))
    return (torch.nn.functional.silu(x @ g.T) * (x @ u.T)) @ d.T


def reference(phys, x):
    b = f"model.language_model.layers.{phys}.mlp"
    x = x.float()
    if phys < cfg["first_k_dense_replace"]:
        return mlp(b, x)
    s = torch.sigmoid(x @ weight(b + ".gate").T)
    top = (s + S.get_tensor(b + ".gate.e_score_correction_bias").float()).topk(cfg["num_experts_per_tok"], -1).indices
    w = torch.zeros_like(s).scatter(1, top, s.gather(1, top))
    w = w / w.sum(-1, keepdim=True) * cfg["routed_scaling_factor"]
    return sum(mlp(f"{b}.experts.{e}", x) * w[:, e:e + 1] for e in range(cfg["n_routed_experts"])) + mlp(b + ".shared_experts", x)


llm = LLM(D, skip_tokenizer_init=True, language_model_only=True, attention_backend="FLASHMLA_SPARSE", kv_cache_dtype="fp8_ds_mla",
          block_size=64, max_model_len=16384, max_num_seqs=4, max_num_batched_tokens=2048, kv_cache_memory_bytes=2 * 2**30,
          enforce_eager=True, enable_prefix_caching=False)
CALLS = None


def hook(model):
    for n, m in model.named_modules():
        r = re.search(r"layers\.(\d+)\.mlp$", n)
        if r:
            def h(mod, a, out, i=int(r[1])):
                if CALLS is not None: CALLS.append((i, a[0].clone(), out.clone(), type(out).__name__))
            m.register_forward_hook(h)
    return {n: (type(m).__name__, type(getattr(getattr(m, "experts", None), "quant_method", None)).__name__) for n, m in model.named_modules() if n.endswith(".mlp")}


print("PROBE modules", llm.apply_model(hook))
rng = random.Random(0)
for n in [int(v) for v in sys.argv[2:]] or [60, 2000, 2500]:
    CALLS = []
    llm.generate([{"prompt_token_ids": [rng.randrange(100, 150000) for _ in range(n)]}], SamplingParams(temperature=0, max_tokens=3, detokenize=False, ignore_eos=True), use_tqdm=False)
    calls, CALLS = CALLS, None
    for i, x, y, kind in calls:
        phys = i if i < first_coda else i - shift
        ref = reference(phys, x); e = (y.float() - ref).norm(dim=-1) / ref.norm(dim=-1)
        print(f"PROBE n={n} rows={x.shape[0]} module {i} in-rms {float(x.float().pow(2).mean().sqrt()):.3g} out-norm max {float(y.float().norm(dim=-1).max()):.3g} ref-norm max {float(ref.norm(dim=-1).max()):.3g} rel err median {float(e.median()):.2e} max {float(e.max()):.2e} bad rows {int((e > .05).sum())}", flush=True)
