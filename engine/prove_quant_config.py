#!/usr/bin/env python3
"""Prove quantization_config.json against the image's own source, on a CPU.

For every tensor name in index.json: expand it to what the quantizer writes,
run the image's loader renames, fuse names with the image's packed mapping, ask
the image's CompressedTensorsConfig for the scheme, and compare with the scheme
the quantizer (quant/glm54_stream.py rules) stored it in.

  PYTHONPATH=engine/image_src python prove_quant_config.py --root <glm54_int4int8_1223>
Real source used: CompressedTensorsConfig (from_config, apply_vllm_mapper,
get_scheme_dict), WeightsMapper, GlmLoopForConditionalGeneration's mapper and
packed mapping, resolve_glm_loop_layout, remap_glm_loop_weight_name, and the
draft's _rewrite_spec_layer_name (taken from the file by AST: importing it needs
CUDA). NOT covered: building the modules, tensor shapes, the GPU repack."""
import argparse
import ast
import collections
import copy
import importlib.util
import json
import os
import re
import sys
import types

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--config", default=os.path.dirname(os.path.abspath(__file__)) + "/quantization_config.json")
ap.add_argument("--stock-mtp", action="store_true", help="draft without the packed mapping patch: must fail")
a = ap.parse_args()
E = a.root + "/engine"

import torch  # noqa: E402
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig  # noqa: E402
from vllm.model_executor.model_loader.utils import configure_quant_config  # noqa: E402
from vllm.models.glm_loop.common.layout import remap_glm_loop_weight_name, resolve_glm_loop_layout  # noqa: E402
from vllm.models.glm_loop.common.multimodal import GlmLoopForConditionalGeneration as Top  # noqa: E402

spec = importlib.util.spec_from_file_location("glm53_quant_stream", a.root + "/quant/glm53_quant_stream.py")
Q = importlib.util.module_from_spec(spec)
sys.dont_write_bytecode = True
spec.loader.exec_module(Q)
wm = json.load(open(a.root + "/index.json"))["weight_map"]
text = types.SimpleNamespace(**json.load(open(a.root + "/config_bf16.json"))["text_config"])
layout = resolve_glm_loop_layout(text)
raw = json.load(open(a.config))


def class_attr(path, cls, name):
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.Assign) and item.targets[0].id == name:
                    return ast.literal_eval(item.value)
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    ns = {}
                    exec(compile(ast.Module([item], []), path, "exec"), ns)
                    return ns[name]
    return None


mtp_file = ("/image_src" if a.stock_mtp else "/overlays") + "/vllm/models/glm_loop/nvidia/mtp.py"
draft_map = class_attr(E + mtp_file, "GlmLoopMTP", "packed_modules_mapping")
rewrite = class_attr(E + "/image_src/vllm/models/deepseek_v32/nvidia/mtp.py", "DeepseekV32MTP", "_rewrite_spec_layer_name")

target = CompressedTensorsConfig.from_config(copy.deepcopy(raw))
configure_quant_config(target, Top)
draft = CompressedTensorsConfig.from_config(copy.deepcopy(raw))
configure_quant_config(draft, type("Draft", (torch.nn.Module,), {"packed_modules_mapping": draft_map} if draft_map else {}))

FUSED = {"gate_proj": "gate_up_proj", "up_proj": "gate_up_proj", "q_a_proj": "fused_qkv_a_proj", "kv_a_proj_with_mqa": "fused_qkv_a_proj"}


def fuse(mod):
    head, _, leaf = mod.rpartition(".")
    if ".mlp.experts." in mod or "visual." in mod or leaf not in FUSED:
        return mod
    return f"{head}.{FUSED[leaf]}"


def got(cfg, mod):
    d = cfg.get_scheme_dict(torch.nn.Module(), mod)
    if not d or d["weights"] is None:
        return "bf16"
    w = d["weights"]
    # What get_scheme needs to pick the weight-only packed-int scheme.
    assert cfg._is_wNa16_group_channel(w, d.get("input_activations")) and d["format"] == "pack-quantized", mod
    return f"int{w.num_bits}g{w.group_size}"


def want(name):
    if not name.endswith(".weight") or "visual" in name:
        return "bf16"
    g, args = Q.scheme_for(Q.module_of(name))
    return "bf16" if g is None else f"int{args.num_bits}g128"  # MTP is group 128 too


bad, count, seen = [], collections.Counter(), collections.defaultdict(set)
for name in wm:
    w = want(name)
    base = Q.module_of(name)
    names = [name] if w == "bf16" else [base + s for s in (".weight_packed", ".weight_scale", ".weight_shape")]
    for n in names:
        mapped = Top.hf_to_vllm_mapper._map_name(n)
        cfg, where = target, "target"
        if mapped.startswith("visual."):
            count["visual", w, "bf16"] += 1  # built with quant_config=None
            if got(target, mapped.rpartition(".")[0]) != "bf16":
                bad.append((n, "visual matched"))
            continue
        inner = mapped.removeprefix("language_model.")
        final = remap_glm_loop_weight_name(inner, layout)
        if final is None:  # the target drops layer 78; the draft loads it
            m = re.match(r"model\.layers\.(\d+)\.", n.replace("model.language_model.", "model.", 1))
            final = rewrite(None, int(m[1]), n.replace("model.language_model.", "model.", 1))
            cfg, where = draft, "draft"
        mod = final[: -len(n[len(base):])] if final.endswith(n[len(base):]) else final
        full = ("language_model." if where == "target" else "") + fuse(mod)
        g = got(cfg, full)
        count[where, w, g] += 1
        seen[where, g].add(full)
        if g != w:
            bad.append((n, full, "stored " + w, "built " + g))

# Later-cycle slots build their own projections before sharing cycle 0's, so the
# config must give both the same scheme; and no slot may be missed.
slots = 0
for slot, phys in enumerate(layout.effective_to_physical):
    for leaf in ("self_attn.fused_qkv_a_proj", "self_attn.q_b_proj", "self_attn.kv_b_proj", "self_attn.o_proj"):
        g = got(target, f"language_model.model.layers.{slot}.{leaf}")
        w = "bf16" if phys == 0 else "int8g128"
        slots += 1
        if g != w:
            bad.append((slot, phys, leaf, g))

# The MTP layer's number is also a target slot. Its int8 expert rule is harmless
# only while that slot is a later-cycle one, which shares cycle 0's int4 MoE.
if layout.physical_layers not in dict(layout.alias_pairs):
    bad.append(("slot", layout.physical_layers, "builds its own MoE under the MTP layer's rule"))

print("layout: physical", layout.physical_layers, "effective", layout.effective_layers, "coda shift", layout.coda_shift)
print("names in index.json:", len(wm))
for k, v in sorted(count.items()):
    print(f"  {k[0]:7} stored {k[1]:9} built {k[2]:9} tensors {v}")
for k, v in sorted(seen.items()):
    print(f"  {k[0]:7} {k[1]:9} built modules {len(v)}")
print("attention projections checked over effective slots:", slots)
print("RESULT:", "PASS, every tensor lands in its scheme" if not bad else f"FAIL {len(bad)}")
for b in bad[:6]:
    print("   ", b)
sys.exit(bool(bad))
