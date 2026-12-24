# GLM-5.4 on 4x DGX Spark (sm_121): engine report, 2026-12-23

Tags: **[read]** = seen in code, config or an API response. **[infer]** = my conclusion, not run. **[unconfirmed]** = could not check.
Nothing was run on any machine. No image was pulled (only registry manifests and config blobs were read).

Code referenced:
- vLLM PR head `2f98c38c50381499e16c0cde6c2a3528cc8362a1` (PR 77220), main `febe10dddae5`
- SGLang PR head `d02244e9373bc948a5e4ae218b7f9c2c0b087240` (PR 60922), main `34a2721af9f3`
- Local clones: `/private/tmp/claude-501/s/606897311448/scratchpad/glm54_engine/{vllm,sglang,cr,eugr}`

## Verdict

Try **vLLM first**. **Neither engine will serve this on GB10 as shipped** [infer, from code].

The blocker is sparse attention, not the quant. glm_loop accepts only `FLASHMLA_SPARSE` (SM90/100) or `FLASHINFER_MLA_SPARSE` (SM100). vLLM's SM120 sparse-MLA backend exists, but glm_loop rejects it and it lacks the methods the two-bank loop attention calls.

Shortest patch list (items 1-3 are engine code):
1. `vllm/model_executor/models/config.py` (GlmLoopForCausalLMConfig, about lines 209-416): admit an SM12x backend and fp8 KV.
2. Two-bank sparse MLA on SM12x. Either extend `FlashInferMLASparseSM120Impl`, or port the Triton kernels (CosmicRaisins) to a bank call that returns natural-log LSE. Also guard FlashMLA/FlashInfer-specific calls in `vllm/models/glm_loop/nvidia/attention.py`.
3. Indexer top-k: do not pass `flashinfer_gvr2` (SM100 only). Check the default path and the overflow fix used on GLM-5.x.
4. Quant config with layer-index-free regex targets (section 2). No engine patch needed for this if done that way [infer].
5. Patch against the vLLM installed in the image, after diffing it with PR 77220 (the image commit is not public).

## 1. vLLM support and images

- [read] Support is in **PR 77220** "[Model Support] GLM-5.4" (https://github.com/vllm-project/vllm/pull/77220), opened 2026-12-23, OPEN, one commit, currently CONFLICTING. It is not in main or any release (latest v0.35.0, 2026-12-08). Its base is 2026-11-27.
- [read] Recipe **PR 77221** is merged (65e3fb3084): `min_vllm_version` 0.37.0, "model support lands separately". Also PR 77252 (ROCm) and issue 77269 (DFlash2).
- [read] Images: `vllm/vllm-openai:glm54` (also `glm54-arm64-cu132`). Manifest list `sha256:bde579c2...`; **arm64 `sha256:81ec2fad27c3...`** (about 11.5 GB), amd64 `sha256:494d0449...`.
- [read] arm64 image labels: build commit `3f71d086c0cc738fdf319daf211d961b1b7f9c48`, tag `inferactinc/dev:glm54-day0-arm64-cu132-3f71d08`, Python 3.14, CUDA 13.2.1, `TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9 9.0 10.0 11.0 12.0"` (no 12.1).
- [read] `git fetch` of 3f71d086 fails ("not our ref"), so **the image source cannot be compared to the PR**.
- [infer] sm_120 binaries load on sm_121 (same major, higher minor), but kernels gated on `major == 10` or on a specific arch check will not.
- Recipe (https://recipes.vllm.ai/zai-org/GLM-5.4), written for GB300:

```
VLLM_USE_RUST_FRONTEND=1 vllm serve zai-org/GLM-5.4 --tensor-parallel-size 4 \
  --attention-backend FLASHINFER_MLA_SPARSE --kv-cache-dtype nvfp4_ds_mla \
  --kernel-config '{"sparse_indexer_topk_backend":"flashinfer_gvr2"}' \
  --tool-call-parser glm47 --enable-auto-tool-choice --reasoning-parser glm47
```
MTP: `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`. Vision needs the Rust frontend; `--language-model-only` is optional.
The first three hardware flags (backend, nvfp4 KV, gvr2) are SM100-only. Do not copy them to Spark.

## 2. Compressed-tensors on vLLM glm_loop

**Yes, through the stock path. No glm_loop test covers it** [read: no CT tests in `tests/models/glm_loop` except NVFP4 MegaMoE].

### Mapping code [read] `vllm/models/glm_loop/common/multimodal.py` (~45-56)
```python
packed_modules_mapping = {
    "gate_up_proj": ["gate_proj", "up_proj"],
    "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
}
hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={
    "model.visual.": "visual.",
    "model.language_model.": "language_model.model.",
    "model.": "language_model.model.",
    "lm_head.": "language_model.lm_head.",
    "loop_region_gate_": "language_model.loop_region_gate_",
})
```
- Fused name is **`fused_qkv_a_proj`** (SGLang uses `fused_qkv_a_proj_with_mqa`). Both `q_a_proj` and `kv_a_proj_with_mqa` must get the same scheme or both be ignored, else ValueError. Same for `gate_proj` + `up_proj`.
- `DeepseekV2ForCausalLM.__init__` (`deepseek_v2.py` ~1827-1846) merges these into `quant_config.packed_modules_mapping`; the nvidia subclass adds `wk_weights_proj: [wk, weights_proj]`.
- Vision is built with `quant_config=None` (~line 74): must be BF16.

### Weight remap [read] `vllm/models/glm_loop/common/layout.py` (~193-206)
```python
layer_id >= physical_layers (78)  -> None   # MTP dropped from the target
layer_id >= first_loop_end (54)   -> model.layers.{layer_id + coda_shift}   # 54..77 -> 82..105
loop_region_gate_1_{i}.{p}        -> model.loop_damp_gates.{i}.{p}
```
**Trap:** quantization lookup uses the effective slot names. `_expand_quantization_exclusions` (~170-191) expands only `ignored_layers` / `modules_to_not_convert`, **not** compressed-tensors `ignore` or `targets`. So explicit per-layer names (as in RadixArk/GLM-5.4-INT8) would miss coda layers 54..77. Use `re:` rules with no layer ranges.

### MTP layer 78
- [read] Draft = `GlmLoopMTPModel` (`glm_loop_mtp`), copies `quantization_config`. Module names are `model.layers.78.mtp_block.{self_attn,mlp}...`, while `enorm, hnorm, eh_proj, shared_head, embed_tokens` sit outside `mtp_block` (`deepseek_v32/nvidia/mtp.py:335`).
- [infer] The draft has no `hf_to_vllm_mapper`, so rules written as `model.layers.78...` mapped to `language_model.model...` will not match it. Use `.*` prefixes.

### Proposed rules (all `type:int`, symmetric, static weights, no input_activations, `format: pack-quantized`)
| group | bits / strategy | target |
|---|---|---|
| experts | 4, group 128 | `re:(?!.*mtp_block).*layers[.][0-9]+[.]mlp[.]experts[.][0-9]+[.](?:gate_proj\|up_proj\|down_proj)$` |
| linears | 8, group 128 | `re:(?!.*mtp_block).*layers[.][0-9]+[.](?:self_attn[.](?:q_a_proj\|kv_a_proj_with_mqa\|q_b_proj\|kv_b_proj\|o_proj)\|mlp[.]shared_experts[.](?:gate_proj\|up_proj\|down_proj)\|mlp[.](?:gate_proj\|up_proj\|down_proj))$` |
| mtp | 8, channel | `re:.*layers[.]78[.]mtp_block[.](?:self_attn[.](?:q_a_proj\|kv_a_proj_with_mqa\|q_b_proj\|kv_b_proj\|o_proj)\|mlp[.]shared_experts[.](?:gate_proj\|up_proj\|down_proj)\|mlp[.]experts[.][0-9]+[.](?:gate_proj\|up_proj\|down_proj))$` |

(`\|` is table escaping; write `|` in JSON.)

Ignore: `re:.*lm_head$`, `re:.*indexer[.].*`, `re:.*mlp[.]gate$`, `re:.*eh_proj$`, `re:.*shared_head[.].*`, `re:.*loop_(region|damp)_gate.*`, `re:.*visual[.].*`, `re:.*embed_tokens$`.

I checked the three target regexes against `index.json`, with names translated to vLLM module names by a script (not by vLLM): 57,600 expert tensors int4, 624 int8 group, 776 MTP int8, no overlaps. The remainder is norms, routers, indexer, gates, embed, lm_head, MTP extras and vision.

### Must stay BF16
- `indexer.wk`: built with `bf16_linear` (`dequant_linear.py:87-99`), rebuilt unquantized for CT.
- `indexer.weights_proj`, `mlp.gate`, `eh_proj`, `loop_region_gate_*`, visual: modules get no quant_config or are plain `nn.Linear`.
- `indexer.wq_b` could be quantized, but your plan keeps it BF16.

### Kernel notes
- [read] MoE scheme lookup is by `...mlp.experts.0.{gate,up,down}_proj`; all three must match one scheme. W4A16 goes to `CompressedTensorsWNA16MoEMethod`; int8 linears to `CompressedTensorsWNA16`. All dims divide by 128 per TP rank.
- **Risk, MTP channel experts:** [read] non-Marlin WNA16 MoE backends assert `strategy == "group"` (`compressed_tensors_moe_wna16.py` ~128). [infer] If SM12x auto-selects a non-Marlin backend, the draft fails to load. Int8 **group 128 for MTP too** is the safer choice.
- [read] int8 `kv_b_proj` dequantizes through the generic identity-matrix path (`quant_utils.py` ~620-632). [infer] It works, as int8 `kv_b_proj` did on your GLM-5.3 lane, but on a different code base.
- [infer] glm_loop's FP8 fast paths (fused gemv heads, MegaMoE, prologue) fall back to stock forward for int weights, so expect less than the MXFP8 speed.
- [read] main now prefers Humming over Marlin for int4 g128 on SM12x (aeed514c39, PR 65676). The PR 77220 base predates it; the image content is unknown.
- Also [read]: PR 63473 reports flashinfer_cutlass MoE silently corrupt on SM12x. Check which MoE backend the log picks.

## 3. Sparse attention on sm_121

| backend | accepts | allowed by glm_loop |
|---|---|---|
| FlashMLASparseBackend | major 9, 10 (`flashmla_sparse.py:266`) | yes |
| FlashInferMLASparseBackend (TRTLLM) | major 10 (`flashinfer_mla_sparse.py:138`) | yes |
| FlashInferMLASparseSM120Backend | major 12 (`:242`), fp8/auto only | **no** |

- [read] `platforms/cuda.py:131-135` offers TRITON_MLA and FLASHINFER_MLA_SPARSE_SM120 on major 12; an explicit unsupported backend raises.
- [read] Loop attention calls `prepare_sparse_bank` / `forward_sparse_bank` (attention.py ~950, ~1990, ~2071, ~2128, ~2281) plus `_forward_fp8_kv_*`, `_forward_bf16_kv`, `_convert_logical_to_physical_topk`. The SM120 impl does not provide the loop-specific ones.
- Upstream since GLM-5.2: there is now a stock SM120 sparse-MLA backend (for DeepSeek-style layers). Related open work: PR 73563 (SM12x DSA via Triton fallback), PR 66897 (Jetson sm_110), issue 75012.
- Community [read]: CosmicRaisins/glm-5.2-gb10 last pushed 2026-08-20 (GLM-5.2 only). eugr/spark-vllm-docker pushed today; a grep of its HEAD found no GLM-5.4 or glm_loop, though it carries SM120 sparse-MLA patches under `docker/patches/qwen3.8/` (PRs 66906/66909) that are worth reading for item 2. No GLM-5.4 GB10 repo found on GitHub or web search. NVIDIA forum topic 389904 (2026-11-23) is pre-release chat with no port. The `ciprianveg/mods` URL gave 404 [unconfirmed].

## 4. KV cache

- [read] docs/models/glm_loop.md (~70-83): prelude, cycle-0 and coda layers keep **full KV**; later cycles keep a **sliding window** (`loop_kv_cache_swa` default true, window 128, plus in-flight prefill tokens). So 78 full slots and 28 windowed ones, not 106 full.
- [read] Indexer K cache exists only for "full" indexer layers: 21 in the target plus 1 in MTP (22 in the checkpoint).
- [infer] Per token per rank (KV is not sharded across TP): fp8_ds_mla 656 B per layer, so about **54 KB/token** (about 53 GiB per 1M). bf16 about 93 KB (91 GiB per 1M). nvfp4_ds_mla (400 B) about 34 KB, but that is SM100-only upstream. MTP adds under 1 KB.
- [infer] With a pool like your GLM-5.3 lane (10.95 GB) that is about 200K tokens at fp8. Weights of about 95 GiB per node plus replicated BF16 parts leave little more than that. Measure after load.
- FP8 KV: `fp8_ds_mla` (FlashMLA), `fp8_e4m3` (FlashInfer), and the SM120 backend takes fp8. Start with fp8.
- [infer] DCP with glm_loop's two KV banks was not checked. Do not assume your GLM-5.x DCP patches apply.

## 5. Speculative decoding

- **MTP:** [read] supported, and the only method accepted at the PR head. Docs example uses 1 token, recipe 3 (AMD note: mean accept length 2.56 at K=3). Start without speculation, then MTP=3.
- **DFlash2:** [read] the recipe lists `Inferact/GLM-5.4-DFlash2-NVFP4`, K=5, FLASH_ATTN, probabilistic draft, block rejection, and says it was verified on GB300 with the day-0 image. The PR head rejects any non-MTP method and its docs say so, and prototype support for issue 77269 is at github.com/lcz479/vllm commit 5a201a69 with GPU validation pending. [infer] The image carries code that the PR does not.
- [read] `Inferact/GLM-5.4-DFlash2`: block 8, 7 speculative tokens, aux layers [82,88,94,100,106], verifier listed as `zai-org/GLM-5.4-OPD-MXFP8`. The NVFP4 repo was not publicly readable by API at check time.

## 6. SGLang (brief)

1. [read] PR 60922 OPEN and mergeable (505 files); docs PR 60943 merged. Image `lmsysorg/sglang:glm-5.4`: **arm64 `sha256:220cc7a976af...`** (about 22.5 GB), amd64 `sha256:6c4fadbd0115...`; built from nightly 2e64d25d with overlay `SGLANG_PUBLIC_COMMIT=4d20da00`. Cookbook (https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.4) has GB300 recipes (TP4, DEP4, TP4+PCP4, TP8), verified on 4x GB300.
2. [read] Fused name `fused_qkv_a_proj_with_mqa`. `expand_glm_loop_quantization` (glm_loop.py ~117) remaps only ModelOpt mixed-precision configs, so CT per-layer names are not remapped either. [unconfirmed] CT int4 group-128 MoE support on sm_121.
3. [read] `glm_loop_hook.py` restricts two-bank backends to flashmla_sparse / trtllm / prims_ts (+flashmla_kv). On SM120 the defaults would resolve to bf16 KV + flashmla_sparse. [infer] That will not run on GB10.
4. [read] Later cycles use a 128-token window sub-pool; `swa_full_tokens_ratio` defaults to 0.1. KV auto is fp8_e4m3 on SM90/100, bf16 elsewhere.
5. [read] MTP: `--speculative-algorithm EAGLE --speculative-eagle-topk 1`, TP default 3 steps. DFlash2 [unconfirmed].

Footprints in the SGLang cookbook: MXFP8 about 727 GiB, NVFP4 about 434, INT8 about 705, MXFP4-FP8 about 384.

## Not confirmed
- What is inside either day-0 image (patched kernels, DFlash2, SM120 work). Cheapest next step: pull the vLLM arm64 image on one Spark and diff `site-packages/vllm` against PR 2f98c38.
- That stock code really fails on GB10 (read from code, never run).
- The quant config loading end to end. A small test is a config-only or dummy-weights load before quantizing 380 GiB.
