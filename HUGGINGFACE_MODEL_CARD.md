---
base_model: zai-org/GLM-5.4-BF16
tags:
  - glm-5.4
  - glm_loop
  - compressed-tensors
  - int4
  - int8
  - mixed-precision
  - fp8-kv
  - mtp
  - dcp
  - dgx-spark
  - gb10
  - sm121
  - vllm
library_name: vllm
quantized_by: Tech2wild
---

# Tech2wild/GLM-5.4-Int4-Int8Mix

Mixed-precision `compressed-tensors` (`pack-quantized`) quantization of **`zai-org/GLM-5.4-BF16`** — **v3 verified release** on **4× NVIDIA DGX Spark (`sm_121` / GB10, 128 GB unified memory each)** with **native SM121 NVFP4 KV cache (`nvfp4_ds_mla`, 352 B/tok)**, **FP8 KV (`fp8_ds_mla`)**, **custom 1-shot RoCE RDMA Verbs (`ROCE_1SHOT v2`)**, **CUDA graphs**, **Int8 MTP speculative decoding (`k=1..5`)**, and up to **1M context (`1,059,987–1,089,128` KV pool at `DCP=4`)**.

> **Serving overlays & charts:** Stock `vllm/vllm-openai:glm54` (`arm64`) does not include `sm_121` sparse-MLA / NVFP4 KV kernels for GLM-5.4's two-bank loop attention. Serve with the 11 read-only bind-mounted overlay files, `ROCE_1SHOT v2` RDMA library, and turnkey `MODE=...` launcher in [`tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark`](https://github.com/tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark).

---

## Quantization Specification

- **Method:** `compressed-tensors` (`format: "pack-quantized"`, `quantization_status: "compressed"`)
- **Total checkpoint size:** **406.7 GB** (`378.77 GiB` safetensors payload)
- **Files:** **282 safetensors shards**, **177,920 tensors**
- **Scheme verification:** `check_schemes.py` passed — **58,368 expert tensors, 0 with the wrong bit width**

| Module Group | Precision | Strategy | Group Size | Backend |
|---|---|---|---:|---|
| Routed MoE experts (layers 3–77; 75 MoE layers) | **INT4** symmetric | group | 128 | `MarlinExperts [w=int4, a=none]` |
| MTP layer 78 routed experts | **INT8** symmetric | group | 128 | `MarlinExperts [w=int8, a=none]` |
| Attention projections (`q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`), dense MLPs, shared experts (layers 1–78) | **INT8** symmetric | group | 128 | `MarlinLinearKernel` |
| Layer 0 (dense), vision tower, `embed_tokens`, `lm_head`, router `mlp.gate`, indexer, `eh_proj`, `shared_head`, `loop_region_gate` / `loop_damp_gates` | **BF16** (ignored / unquantized) | — | — | Preserved at full BF16 |

```json
{
  "quant_method": "compressed-tensors",
  "format": "pack-quantized",
  "quantization_status": "compressed",
  "config_groups": {
    "w4a16_experts": {
      "targets": ["re:.*layers[.](?!78[.])[0-9]+[.]mlp[.]experts[.][0-9]+[.](?:gate_proj|up_proj|down_proj)$"],
      "weights": { "num_bits": 4, "type": "int", "symmetric": true, "strategy": "group", "group_size": 128, "dynamic": false },
      "input_activations": null,
      "output_activations": null,
      "format": "pack-quantized"
    },
    "w8a16_mtp_experts": {
      "targets": ["re:.*layers[.]78[.](?:mtp_block[.])?mlp[.]experts[.][0-9]+[.](?:gate_proj|up_proj|down_proj)$"],
      "weights": { "num_bits": 8, "type": "int", "symmetric": true, "strategy": "group", "group_size": 128, "dynamic": false },
      "input_activations": null,
      "output_activations": null,
      "format": "pack-quantized"
    },
    "w8a16_linears": {
      "targets": ["re:.*layers[.][1-9][0-9]*[.](?:mtp_block[.])?(?:self_attn[.](?:q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)|mlp[.](?:shared_experts[.])?(?:gate_proj|up_proj|down_proj))$"],
      "weights": { "num_bits": 8, "type": "int", "symmetric": true, "strategy": "group", "group_size": 128, "dynamic": false },
      "input_activations": null,
      "output_activations": null,
      "format": "pack-quantized"
    }
  },
  "ignore": [
    "lm_head",
    "re:.*visual[.].*",
    "re:.*embed_tokens$",
    "re:.*layers[.]0[.].*",
    "re:.*[.]mlp[.]gate$",
    "re:.*[.]self_attn[.]indexer[.].*",
    "re:.*[.]eh_proj$",
    "re:.*[.]shared_head[.].*",
    "re:.*loop_(?:region_gate|damp_gates).*"
  ]
}
```

---

## Measured Performance (4× NVIDIA DGX Spark, TP4 over RoCE, v3 Final)

Tested on `vllm/vllm-openai:glm54` (`arm64`, manifest `sha256:bde579c2994540ae6b205f1fa139b0323893f207f5499236687dd7e4652e4238`) with the 11-file `sm12x` overlay, native SM121 `v2_hoist` `nvfp4_ds_mla` / FlashInfer `fp8_ds_mla`, and `ROCE_1SHOT v2` RDMA Verbs (`AR` up to **9.36×**, `AG` up to **11.02×**, `RS` up to **4.37×** vs NCCL 2.31).

| Preset (`MODE=`) | Context / KV Pool | `c=1` Decode (Prose / Code / Math / JSON) | `c=4` Agg | `c=16` Agg | Cold Prefill | Sanity / Needles |
|---|---|---|---:|---:|---:|---|
| **`speed_256k`** (`nvfp4`, `MTP=2`) | **262K / `264,996`** | **21.65 / 23.92** / 25.70 / 25.86 | 44.62 | **86.50** | **585.5** (`4K`) | **10/10**, 4K/16K PASS |
| **`speed_256k_mtp3`** (`nvfp4`, `MTP=3`) | **262K / `264,996`** | 20.72 / 22.80 / **27.84** / 27.17 | **45.70** | 85.17 | 577.4 (`16K`), 480.3 (`250K`) | **10/10**, **6/6 PASS (`4K..250K`)** |
| **`fp8_131k`** (`fp8`, `MTP=3`) | 131K / `135,643`–`140,816` | 21.03 / 23.07 / 26.54 / **28.16** | 43.05 | **86.55** | **633.3** (`60K`), **611.1** (`100K`) | **10/10**, 4K/16K/60K/100K PASS |
| **`dcp2_512k`** (`nvfp4`, `DCP=2`, `MTP=3`) | **524K / `536,319`** | 20.22 / 20.59 *(w3b)* | 40.16 | — | 396–422 | **10/10**, 16K/60K/200K PASS |
| **`dcp4_1m`** (`nvfp4`, `DCP=4`, `RDMA DCP`) | **1M / `1,059,987`–`1,089,128`** | 17.70 / 19.82 / **25.59** / 23.23 | 38.13 | **69.61** | **325.9** (`60K`) | **10/10**, 4K/16K/60K/200K PASS |

- **16K Prefix-Cache Warm Hit (`NVFP4 262K`):** `24.031 s →` **`0.209 s`** (**`114.98×` speedup**).
- **Zero swap growth** across all `DCP=1` runs; full `c=1..c=16` scaling charts and raw JSONs in [`tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark`](https://github.com/tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark).

---

## Evaluation & Needle-in-a-Haystack (`temp=0`, `fp8_ds_mla`)

- **10/10 factual & coding prompts:** passed cleanly, zero repetition loops.
- **Prefix cache repeat (`2,722` tok):** exact output match (`19.34 s → 13.52 s`).

| Needle | Mode | Actual `prompt_tokens` | Elapsed | Result |
|---|---|---:|---:|---|
| 1K | 65K Baseline | `1,087` | 13.34 s | **PASS** |
| 4K | 65K Baseline | `4,263` | 25.24 s | **PASS** |
| 16K | 65K Baseline | `16,839` | 56.67 s | **PASS** |
| 16K | 262K `DCP=4, MTP=3` | `16,862` | 132.06 s | **PASS** |
| 60K | 65K Baseline | `63,724` | 173.47 s | **PASS** |
| 60K | 262K `DCP=4, MTP=3` | `63,635` | 506.95 s | **PASS** |
| 60K | 131K `MTP=4` | `63,675` | 177.45 s | **PASS** |
| 100K | 131K `MTP=1` | `107,303` | 308.36 s | **PASS** |

---

## Launch Snippets (4× DGX Spark)

With Bluey hosting `/var/tmp/models/GLM-5.4-Int4-Int8Mix` over NFS (`sudo rpc.nfsd 32`) mounted at `/mnt/bluey-models` on ranks 0–2, drop caches and start `cache_flusher.sh` on all 4 nodes, then launch `launch-glm54-tp4.sh` in order **1, 2, 3, 0**:

```bash
# Speed Mode (131K ctx, MTP=4, best c=1):
COMMON="PORT=8010 MASTER_PORT=29500 DCP=1 SPLITS=8 EAGER=0 MTP_TOKENS=4 MAX_MODEL_LEN=131072 KV_CACHE_BYTES=7800000000"

# Long-Context Mode (262K ctx, DCP=4, MTP=3, 288K FP8 KV pool):
# COMMON="PORT=8010 MASTER_PORT=29500 DCP=4 SPLITS=8 EAGER=0 MTP_TOKENS=3 MAX_MODEL_LEN=262144 KV_CACHE_BYTES=4200000000"

env $COMMON WEIGHTS_ROOT=/mnt/bluey-models bash engine/launch/launch-glm54-tp4.sh 1  # Spark 4
env $COMMON WEIGHTS_ROOT=/mnt/bluey-models bash engine/launch/launch-glm54-tp4.sh 2  # Asusi
env $COMMON WEIGHTS_ROOT=/var/tmp/models   bash engine/launch/launch-glm54-tp4.sh 3  # Bluey
env $COMMON WEIGHTS_ROOT=/mnt/bluey-models bash engine/launch/launch-glm54-tp4.sh 0  # Reddie (head)
```

---

## Notes & v2 Roadmap

- Vision weights are preserved in BF16; the tested serving recipe uses `--language-model-only`.
- GLM-5.4 is a LoopLM with **106 effective layers** (78 + 28 loop pass) vs GLM-5.2's 78 (`+36%` compute/step). Per layer, `MTP=4` on 4× Spark runs at `1.42 ms/layer` (vs `1.51 ms/layer` on GLM-5.2).
- Future v2 wins not yet enabled in this v1 checkpoint: `--async-scheduling`, `torch.compile`, native SM12x CUDA sparse-MLA kernels (B12X-style), DFlash2 (`k=7`), and `DCP=2` + `--dcp-comm-backend ag_rs`.

---

## License & Attribution

- Quantized weights inherit the upstream license terms of **`zai-org/GLM-5.4-BF16`**.
- Companion overlay patches, scripts, and tooling are licensed under **Apache License 2.0**, incorporating and building upon Apache-2.0 work from **vLLM**, **CosmicRaisins**, **jasl**, **Aiden Le (`aidendle94`) / local-inference-lab**, and **back199640**.
