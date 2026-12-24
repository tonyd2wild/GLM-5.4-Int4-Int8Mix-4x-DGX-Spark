#!/usr/bin/env python3
"""Random GLM-5.4 checkpoint with 9 physical layers + MTP, real tensor names,
real widths and our quant's packing, for the loader and the first forward pass.

16 heads, so one GPU sees the per-rank shape of TP4 (16 heads: mixed-batch fp8
attention). `--bf16` writes the same values dequantized: both must generate alike.

  python make_tiny_checkpoint.py --root <glm54_int4int8_1223> --out DIR [--bf16]"""
import argparse
import importlib.util
import json
import os
import sys

import torch
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--bf16", action="store_true")
ap.add_argument("--vocab", type=int, default=154880)
ap.add_argument("--experts", type=int, default=16)
a = ap.parse_args()
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("q", a.root + "/quant/glm53_quant_stream.py")
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)

P, L, C = 4, 3, 2
N = P + L + C  # the MTP layer's id
# The quant config names the MTP layer by number, and the engine renumbers the
# coda to effective slots. As in the real layout (24 < 28), slot N must be a
# later-cycle slot, which has no experts of its own; were it a coda slot, its
# int4 experts would match the MTP layer's int8 rule and load as garbage.
assert P + L <= N < P + 2 * L, "slot N must be a later-cycle slot"
cfg = json.load(open(a.root + "/config_bf16.json"))
t = cfg["text_config"]
t.update(loop_prelude_layers=P, loop_layers=L, loop_coda_layers=C, num_hidden_layers=N,
         num_attention_heads=16, num_key_value_heads=16, n_routed_experts=a.experts, vocab_size=a.vocab,
         indexer_types=["full", "full", "full", "shared", "full", "shared", "shared", "full", "shared"],
         layer_types=t["layer_types"][:N], mlp_layer_types=t["mlp_layer_types"][:N])
if a.vocab != 154880:
    cfg["eos_token_id"] = t["eos_token_id"] = [1]
    t["pad_token_id"] = 0
H, h, D, M = 16, t["hidden_size"], t["intermediate_size"], t["moe_intermediate_size"]


def layer(i):
    s = {"input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,),
         "self_attn.q_a_proj.weight": (2048, h), "self_attn.q_a_layernorm.weight": (2048,),
         "self_attn.q_b_proj.weight": (H * 256, 2048), "self_attn.kv_a_proj_with_mqa.weight": (576, h),
         "self_attn.kv_a_layernorm.weight": (512,), "self_attn.kv_b_proj.weight": (H * 448, 512),
         "self_attn.o_proj.weight": (h, H * 256)}
    if i == N or t["indexer_types"][i] == "full":
        s |= {"self_attn.indexer.k_norm.weight": (128,), "self_attn.indexer.k_norm.bias": (128,),
              "self_attn.indexer.wk.weight": (128, h), "self_attn.indexer.wq_b.weight": (4096, 2048),
              "self_attn.indexer.weights_proj.weight": (32, h)}
    mlps = [("mlp.", D)] if i < 3 else [("mlp.shared_experts.", M)] + [(f"mlp.experts.{e}.", M) for e in range(a.experts)]
    for p, w in mlps:
        s |= {p + "gate_proj.weight": (w, h), p + "up_proj.weight": (w, h), p + "down_proj.weight": (h, w)}
    if i >= 3:
        s |= {"mlp.gate.weight": (a.experts, h), "mlp.gate.e_score_correction_bias": (a.experts,)}
    if i == N:
        s |= {"eh_proj.weight": (h, 2 * h), "enorm.weight": (h,), "hnorm.weight": (h,), "shared_head.norm.weight": (h,)}
    return s


def as_real(name):
    """The physical name whose quant rule this tiny layer follows."""
    parts = name.split(".")
    if "layers" in parts:
        i = parts.index("layers") + 1
        parts[i] = "78" if int(parts[i]) == N else parts[i]
    return ".".join(parts)


shapes = {f"model.language_model.layers.{i}.{k}": v for i in range(N + 1) for k, v in layer(i).items()}
shapes |= {"model.language_model.embed_tokens.weight": (a.vocab, h), "lm_head.weight": (a.vocab, h),
           "model.language_model.norm.weight": (h,)}
for g in (0, 1):
    shapes |= {f"loop_region_gate_1_{g}.weight": (1, h), f"loop_region_gate_1_{g}.bias": (1,)}
real = json.load(open(a.root + "/index.json"))["weight_map"]
unknown = [n for n in shapes if as_real(n) not in real and ".indexer." not in n]
assert not unknown, unknown[:4]

os.makedirs(a.out, exist_ok=True)
torch.manual_seed(0)
out, nq = {}, 0
for name, shape in shapes.items():
    if "norm" in name and name.endswith(".weight"):
        w = torch.ones(shape)
    elif name.endswith("bias"):
        w = torch.zeros(shape)
    else:
        w = torch.randn(shape) / shape[-1] ** 0.5
    module = Q.module_of(as_real(name))
    group, args = Q.scheme_for(module)
    if group == "w8a16_mtp_channel":
        args = Q.W8_GROUP  # as glm54_stream.py: group 128
    if group is None or not name.endswith(".weight"):
        out[name] = w.to(torch.float32 if ".mlp.gate." in name else torch.bfloat16)
        continue
    nq += 1
    packed, scale, shp = Q.quantize_weight(w.bfloat16(), args)
    base = name[: -len(".weight")]
    if a.bf16:
        out[name] = Q.dequantize(packed, scale, shp, args).bfloat16()
    else:
        out |= {base + ".weight_packed": packed, base + ".weight_scale": scale, base + ".weight_shape": shp}
save_file({k: v.contiguous() for k, v in out.items()}, a.out + "/model.safetensors", metadata={"format": "pt"})
if not a.bf16:
    # The MTP id in the quant config is the only name that moves.
    qc = open(os.path.dirname(os.path.abspath(__file__)) + "/../quantization_config.json").read()
    cfg["quantization_config"] = json.loads(qc.replace("78[.]", f"{N}[.]"))
json.dump(cfg, open(a.out + "/config.json", "w"), indent=1)
print(f"{len(out)} tensors, {nq} quantized modules, {sum(v.numel() * v.element_size() for v in out.values()) / 2**30:.2f} GiB -> {a.out}")
