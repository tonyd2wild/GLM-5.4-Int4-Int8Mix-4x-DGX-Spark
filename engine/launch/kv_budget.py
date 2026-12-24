#!/usr/bin/env python3
"""Per-rank memory for GLM-5.4 Int4-Int8Mix at TP4, from config_bf16.json.
Weights and KV are computed from shapes. Lines marked (est) are guesses to be
replaced with the numbers of the first boot.
  kv_budget.py <config_bf16.json> [context tokens] [sequences] [mtp 0|1]"""
import json
import sys

t = json.load(open(sys.argv[1]))["text_config"]
ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 131072
seqs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
mtp = int(sys.argv[4]) if len(sys.argv) > 4 else 1
G, TP = 2**30, 4
h, M, D, V, H = t["hidden_size"], t["moe_intermediate_size"], t["intermediate_size"], t["vocab_size"], t["num_attention_heads"]
w4, w8 = 0.5 + 2 / 128, 1 + 2 / 128  # bytes per weight with bf16 scales
q, kv, nope, rope, v = t["q_lora_rank"], t["kv_lora_rank"], t["qk_nope_head_dim"], t["qk_rope_head_dim"], t["v_head_dim"]
E = t["n_routed_experts"]
rep = h * (q + kv + rope)  # q_a + kv_a are replicated on every rank
shard = (q * H * (nope + rope) + kv * H * (nope + v) + H * v * h) / TP
layers = t["num_hidden_layers"]
moe = layers - t["first_k_dense_replace"]
full = t["indexer_types"].count("full")
W = {
    "experts int4": moe * E * 3 * h * M * w4 / TP,
    "attention int8, layers 1-77": (layers - 1) * (rep + shard) * w8,
    "shared experts + dense MLP int8": (moe * 3 * h * M + 2 * 3 * h * D) * w8 / TP,
    "layer 0 bf16": (rep + shard + 3 * h * D / TP) * 2,
    "embedding + lm_head": 2 * V * h * 2 / TP,
    "router gates fp32 + indexer bf16": moe * E * h * 4 + full * (q * 4096 + h * 160) * 2,
    "W_UK / W_UV bf16 copies": (layers + mtp) * kv * H * (nope + v) * 2 / TP,
}
if mtp:
    W["MTP layer 78"] = E * 3 * h * M * w8 / TP + (rep + shard + 3 * h * M / TP) * w8 + 2 * h * h * 2 + (q * 4096 + h * 160) * 2
per_token = layers * 656 + (full + mtp) * 132 + mtp * 656
window = t["loop_layers"] * (t["loop_cycles"] - 1) * 656 * 256 * seqs
other = {
    "CUDA context, NCCL buffers (est)": 2.0 * G,
    "step tensors, CUDA graphs, 256 MiB indexer logits (est)": 2.5 * G,
    "host processes + OS on the same memory (est)": 5.0 * G,
}
tot = sum(W.values())
for k, x in W.items():
    print(f"{x / G:8.2f} GiB  {k}")
print(f"{tot / G:8.2f} GiB  WEIGHTS per rank (vision tower not loaded)")
print(f"{per_token * ctx / G:8.2f} GiB  prefix KV: {ctx} tokens x {per_token} B (replicated per rank, no DCP)")
print(f"{window / G:8.2f} GiB  second-pass window KV: {seqs} sequences")
for k, x in other.items():
    print(f"{x / G:8.2f} GiB  {k}")
used = tot + per_token * ctx + window + sum(other.values())
print(f"{121 - used / G:8.2f} GiB  left of 121")
print(f"KV_CACHE_BYTES >= {int((per_token * ctx + window) * 1.03)}")
