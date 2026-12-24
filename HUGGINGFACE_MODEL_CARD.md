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

Mixed-precision `compressed-tensors` (`pack-quantized`) quantization of **`zai-org/GLM-5.4-BF16`** — **v1 working checkpoint**, verified end-to-end on **4× NVIDIA DGX Spark (`sm_121` / GB10, 128 GB unified memory each)** with **FP8 KV cache (`fp8_ds_mla`)**, **CUDA graphs**, **Int8 MTP speculative decoding (`k=1` to `k=4`)**, and up to **262K context (`DCP=4`)**.

> **Serving overlays:** Stock `vllm/vllm-openai:glm54` (`arm64`) does not include `sm_121` sparse-MLA kernels for GLM-5.4's two-bank loop attention. Serve with the 7 read-only bind-mounted overlay files and launcher in [`tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark`](https://github.com/tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark).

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

## Measured Performance (4× NVIDIA DGX Spark, TP4 over RoCE, FP8 KV `fp8_ds_mla`)

Tested on `vllm/vllm-openai:glm54` (`arm64`, manifest `sha256:bde579c2994540ae6b205f1fa139b0323893f207f5499236687dd7e4652e4238`) with the 7-file `sm12x` overlay.

| Configuration | Context / FP8 KV Pool | `c=1` Decode | `c=4` Agg Decode | Cold Prefill | MTP Acceptance | Weights / Rank |
|---|---|---:|---:|---:|---|---:|
| Baseline (`DCP=1`, `SPLITS=1`, eager, `MTP=0`) | 65K / `69,560` tok (`3.73 GiB`) | 5.56 e2e | 17.30 e2e | ~367 tok/s | n/a | 94.81 GiB |
| High-Batch (`DCP=1`, `SPLITS=8`, graphs, `MTP=1`) | 131K / `137,950` tok (`7.26 GiB`) | 17.87 tok/s | **39.73 tok/s** | ~348 tok/s | `p0=83.5%` (1.83 tok/step) | 97.34 GiB |
| **Speed (`DCP=1`, `SPLITS=8`, graphs, `MTP=4`)** | 131K / `137,950` tok (`7.26 GiB`) | **18.53–18.71 tok/s** *(22.1 code)* | 33.07 tok/s | **~359 tok/s** | `p0=79.3%, p1=54.7%, p2=37.8%, p3=24.2%` (**2.96 tok/step**) | 97.34 GiB |
| Long-Ctx (`DCP=4`, `SPLITS=8`, graphs, `MTP=3`) | **262K / `288,094` tok** (`3.91 GiB`)¹ | 15.31 tok/s | 26.32 tok/s | ~126 tok/s | `p0=83.1%, p1=55.6%, p2=40.6%` (**2.79 tok/step**) | 99.05 GiB |

¹ *At `KV_CACHE_BYTES=6500000000` (`6.05 GiB/rank`), `DCP=4` yields **`445,716` tokens** (`1.70×` at 262,144), though tighter RAM causes swapping under heavy prefill. `KV_CACHE_BYTES=4200000000` (`3.91 GiB/rank`) gives `288,094` tokens with `4.6–6.2 GiB` idle `MemAvailable`.*

- **Missing / unexpected tensors:** `0 / 0` across every boot.
- **TTFT (Speed Mode `MTP=4`):** `0.44–0.48 s` (`c=1`), `0.96 s` avg (`c=4`).
- **Idle `MemAvailable` (Reddie / Spark 4 / Asusi / Bluey):**
  - 65K baseline: `11.7 / 13.3 / 13.3 / 13.3 GiB`
  - 131K `MTP=1`: `4.7 / 6.3 / 6.3 / 6.3 GiB`
  - 131K `MTP=4`: `4.1 / 5.7 / 5.7 / 5.8 GiB` *(after 63.7K needle: `1.3 / 2.9 / 2.8 / 2.8 GiB`)*
  - 262K `DCP=4, MTP=3` (4.2 GB KV): `4.6 / 6.2 / 6.1 / 5.6 GiB` *(after 63.6K needle: `1.6 / 3.5 / 3.4 / 3.6 GiB`)*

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
