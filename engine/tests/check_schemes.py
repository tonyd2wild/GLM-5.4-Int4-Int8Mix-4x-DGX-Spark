# SPDX-License-Identifier: Apache-2.0
"""Bit width the engine builds for every expert against the one stored, over
the engine's own renumbering. CPU only.  check_schemes.py CHECKPOINT_DIR"""
import copy, json, struct, sys, glob
import torch
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
from vllm.model_executor.model_loader.utils import configure_quant_config
from vllm.models.glm_loop.common.layout import remap_glm_loop_weight_name, resolve_glm_loop_layout
from vllm.models.glm_loop.common.multimodal import GlmLoopForConditionalGeneration as Top
import types
D = sys.argv[1]; c = json.load(open(D + "/config.json")); t = types.SimpleNamespace(**c["text_config"]); lay = resolve_glm_loop_layout(t)
q = CompressedTensorsConfig.from_config(copy.deepcopy(c["quantization_config"])); configure_quant_config(q, Top)
bad, n = [], 0
for f in glob.glob(D + "/*.safetensors"):
    with open(f, "rb") as h: head = json.loads(h.read(struct.unpack("<Q", h.read(8))[0]))
    for k, v in head.items():
        if ".mlp.experts." not in k or not k.endswith("weight_packed"): continue
        width = t.hidden_size if "down_proj" not in k else t.moe_intermediate_size
        stored = 32 * v["shape"][1] // width
        m = Top.hf_to_vllm_mapper._map_name(k).removeprefix("language_model."); r = remap_glm_loop_weight_name(m, lay)
        if r is None: r = m.replace(f"layers.{t.num_hidden_layers}.", f"layers.{t.num_hidden_layers}.mtp_block.")
        built = q.get_scheme_dict(torch.nn.Module(), "language_model." + r.removesuffix(".weight_packed"))["weights"].num_bits; n += 1
        if built != stored: bad.append((k, r, f"stored int{stored} built int{built}"))
print(n, "expert tensors,", len(bad), "with the wrong bit width", bad[:2]); sys.exit(bool(bad))
