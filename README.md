# GLM-5.4 Int4-Int8Mix on 4× NVIDIA DGX Spark (`sm_121` / GB10)

> **v3 Final Release (2026-12-24)** — Full overnight optimization campaign on **4× NVIDIA DGX Spark (`sm_121` / GB10, 128 GB unified memory each)** over RoCE.
>
> - **Peak `c=1` decode:** **`28.16 tok/s`** JSON (`FP8 131K`), **`27.84 tok/s`** math reasoning (`NVFP4 262K`, `MTP=3`), **`23.92 tok/s`** coding (`NVFP4 262K`, `MTP=2`), **`25.59 tok/s`** math **at full 1M context**!
> - **Peak `c=16` aggregate decode:** **`86.55 tok/s`** (`FP8 131K`), **`86.50 tok/s`** (`NVFP4 262K`, `MTP=2`), **`85.17 tok/s`** (`NVFP4 262K`, `MTP=3`, **`max_ttft = 1.23 s`**!), **`69.61 tok/s`** **at full 1M context (`DCP=4`)**!
> - **GPU KV cache pool (up to `7.9×` vs v1!):** **`135,643–140,816`** (`FP8 DCP=1`) → **`264,996–268,159`** (`NVFP4 DCP=1`) → **`536,319`** (`NVFP4 DCP=2`) → **`1,059,987–1,089,128` tokens (full 1M context!)** (`NVFP4 DCP=4`).
> - **Cold prefill:** **`633.3–659.2 tok/s`** (`FP8 131K`), **`585.5 tok/s`** (`NVFP4 262K`), **`325.9 tok/s`** (**`2.59×`** vs v1 `DCP=4`!) **at 1M context** — **`100%` needle-in-a-haystack recall** across `4K, 16K, 60K, 100K, 200K, 250K`!
> - **16K prefix-cache warm hit:** `24.031 s →` **`0.209 s` (`114.98×` speedup!)**.
> - **Custom 1-shot RoCE RDMA Verbs (`ROCE_1SHOT v2`):** **`10.3 µs` FP32 `all_gather` (`11.02×` vs NCCL)**, **`13.4 µs` BF16 `all_reduce` (`9.36×`)**, **`37.8 µs` BF16 `reduce_scatter` (`4.37×`)** — **0.0000 max error** on `AG`, `0.0156` on `AR`/`RS` across 200 CUDA-graph replays!
> - **Weights:** [`Tech2wild/GLM-5.4-Int4-Int8Mix`](https://huggingface.co/Tech2wild/GLM-5.4-Int4-Int8Mix) (`406.7 GB`, 282 shards, 177,920 tensors, Int4 g128 experts + Int8 g128 linears/MTP + BF16 dense layer 0 / vision / router / indexer / gates / `lm_head`).

This repository layers **11 read-only bind-mounted overlay files** over the stock `vllm/vllm-openai:glm54` arm64 image plus `libroce_1shot_verbs.so` (built cleanly inside the container via [`engine/roce_1shot/build.sh`](engine/roce_1shot/build.sh)). **Nothing inside the Docker image is modified.**

---

## Turnkey Modes at a Glance (`MODE=... bash engine/launch/launch-glm54-v2.sh <0|1|2|3>`)

| Preset (`MODE=`) | KV Dtype | Context / KV Pool | MTP | `c=1` Prose / Code / Math / JSON | `c=4` Agg | `c=16` Agg | Cold Prefill | Sanity & Needles |
|---|---|---:|---:|---|---:|---:|---:|---|
| **`speed_256k`** *(default Champ)* | `nvfp4_ds_mla` | **262K / `264,996`** | **2** | **21.65 / 23.92** / 25.70 / 25.86 | 44.62 | **86.50** | **585.5** (`4K`), 571.5 (`16K`) | **10/10**, 4K/16K PASS |
| **`speed_256k_mtp3`** | `nvfp4_ds_mla` | **262K / `264,996`** | **3** | 20.72 / 22.80 / **27.84** / 27.17 | **45.70** | 85.17 | 577.4 (`16K`), **480.3 (`250K`)** | **10/10**, **6/6 PASS (`4K..250K`)** |
| **`fp8_131k`** | `fp8_ds_mla` | 131K / `135,643`–`140,816` | **3** | 21.03 / 23.07 / 26.54 / **28.16** | 43.05 | **86.55** | **633.3 (`60K`)**, **611.1 (`100K`)** | **10/10**, 4K/16K/60K/100K PASS |
| **`dcp2_512k`** | `nvfp4_ds_mla` | **524K / `536,319`** | **3** | 20.22 / 20.59 *(w3b)* | 40.16 | — | 396–422 | **10/10**, 16K/60K/200K PASS |
| **`dcp4_1m`** *(Full 1M!)* | `nvfp4_ds_mla` | **1M / `1,059,987`**¹ | **3** | 17.70 / 19.82 / **25.59** / 23.23 | 38.13 | **69.61** | **325.9 (`60K`)** | **10/10**, 4K/16K/60K PASS¹ |

¹ *`MAX_NUM_SEQS=4` (`wave3c`, `KV_CACHE_BYTES=8500000000`) gives **`1,089,128` KV tokens** (`1.04×` at 1,048,576), `20.93` prose `c=1`, `38.98` `c=4`, and passed **`16K / 60K / 200K` needles** (`178,315` tokens at `291.6 tok/s`). `MODE=dcp4_1m` enables **`ROCE_1SHOT_DCP=1` + `v2_hoist` + `MAX_NUM_SEQS=16`**, cutting `c=1` step time from `138.1 → 130.6 ms/step` (**only 11% slower than 262K!**) and lifting `60K` prefill to **`325.9 tok/s`** (**`2.59×`** vs v1 `DCP=4`).*

---

## Performance Charts

### 1. Concurrency Scaling (`c=1` to `c=16`, 256 tok/req, `temp=0`)
![Concurrency Scaling c=1 to c=16](assets/c1_to_c16_scaling.png)

### 2. Single-User (`c=1`) Speed Across All 5 Prompt Types (512 tok, `temp=0`)
![Single-User Decode Speed by Prompt Type](assets/prompt_types_c1.png)

### 3. KV Pool Scaling (`7.9×`!) & Cold Prefill / Needles (`4K..250K`)
![KV Pool Capacity and Long-Context Cold Prefill](assets/kv_pool_and_prefill.png)

### 4. Custom 1-Shot RoCE RDMA Verbs (`ROCE_1SHOT v2`) vs Stock NCCL 2.31
![ROCE_1SHOT v2 RDMA Verbs vs Stock NCCL 2.31](assets/roce_1shot_v2.png)

### 5. Full Overnight Campaign Progression (`v1 Baseline → v3 Champion & 1M`)
![Overnight Optimization Progression v1 to v3](assets/v1_vs_v3_evolution.png)

---

## Detailed Verified Benchmark Tables

### A. Prompt-Type Sweep (`c=1`, 512 output tokens, `temp=0`)

| Prompt Type | `speed_256k` (`MTP=2`) | `speed_256k_mtp3` (`MTP=3`) | `NVFP4 262K` (`MTP=1`) | `fp8_131k` (`MTP=3`) | `dcp4_1m` (`1M`, `RDMA DCP`) |
|---|---:|---:|---:|---:|---:|
| **Math Reasoning** | 25.70 (`2.65×`, 0.53s) | **27.84** (`3.36×`, 0.55s) | 21.58 (`1.90×`, 0.51s) | 26.54 (`3.16×`, 0.60s) | **25.59** (`3.40×`, 0.72s) |
| **JSON Structured** | 25.86 (`2.66×`, 0.57s) | 27.17 (`3.21×`, 0.56s) | 21.77 (`1.91×`, 0.49s) | **28.16** (`3.35×`, 0.52s) | 23.23 (`3.08×`, 0.60s) |
| **Coding** *(worker pool)* | **23.92** (`2.48×`, 0.49s) | 22.80 (`2.75×`, 0.49s) | 20.83 (`1.82×`, 0.39s) | 23.07 (`2.74×`, 0.51s) | 19.82 (`2.61×`, 0.59s) |
| **Summary & Analysis** | 23.01 (`2.33×`, 0.50s) | 21.45 (`2.53×`, 0.53s) | 20.52 (`1.79×`, 0.51s) | **23.22** (`2.73×`, 0.60s) | 20.05 (`2.62×`, 0.70s) |
| **Technical Prose** | **21.65** (`2.20×`, 0.53s) | 20.72 (`2.41×`, 0.50s) | 20.55 (`1.79×`, 0.42s) | 21.03 (`2.47×`, 0.48s) | 17.70 (`2.31×`, 0.52s) |

*Parentheses show `(MTP mean tok/step, TTFT)`. Raw JSONs live in [`results/v2/`](results/v2/).*

### B. Full `c=1..c=16` Concurrency Sweep (256 output tok/req, `temp=0`)

| `c` | `NVFP4 262K MTP=2` (agg / user / max TTFT) | `NVFP4 262K MTP=3` (agg / user / max TTFT) | `NVFP4 262K MTP=1` (agg / user / max TTFT) | `FP8 131K MTP=3` (agg / user / max TTFT) | `Turbo 1M DCP=4` (agg / user / max TTFT) |
|---:|---|---|---|---|---|
| **1** | **21.15** / 21.16 / 0.46s | 20.36 / 20.37 / 0.44s | 20.66 / 20.67 / **0.43s** | 19.92 / 19.93 / 0.52s | 18.25 / 18.27 / 0.50s |
| **2** | **33.60** / 17.99 / 0.55s | 31.00 / 18.44 / 0.56s | 30.52 / 15.63 / 0.86s | 33.25 / **19.06** / 0.59s | 29.25 / 15.87 / 0.68s |
| **4** | 44.62 / 11.96 / 1.12s | **45.70** / **12.47** / 1.15s | 42.78 / 11.01 / **0.71s** | 43.05 / 12.03 / 1.14s | 38.13 / 10.64 / 0.88s |
| **6** | **53.15** / **9.54** / 1.22s | 51.75 / 9.50 / 1.24s | 50.98 / 8.67 / **1.12s** | 51.67 / 9.47 / 1.25s | 44.71 / 8.27 / 1.10s |
| **8** | **63.10** / **8.29** / **0.88s** | 60.23 / 8.08 / 0.91s | 57.90 / 7.44 / 0.89s | 60.87 / **8.29** / 1.36s | 51.45 / 7.21 / 1.31s |
| **12** | 73.36 / 6.43 / **1.07s** | 73.35 / **6.64** / 1.08s | 68.40 / 5.84 / 1.39s | **73.70** / 6.62 / 1.49s | 63.00 / 5.67 / 2.19s |
| **16** | **86.50** / 5.71 / 1.94s | 85.17 / 5.81 / **1.23s** | 78.38 / 5.04 / 1.23s | **86.55** / **5.90** / 1.71s | **69.61** / 4.77 / 2.15s |

*All `DCP=1` modes ran with **0.00 GiB swap growth** across all 4 Sparks.*

### C. Long-Context Cold Prefill, Needles (`100%` Recall), & Prefix Cache

| Target | Actual Tokens | `FP8 131K` (`MTP=3`) | `NVFP4 262K` (`MTP=3`) | `NVFP4 262K` (`MTP=2`) | `Turbo 1M` (`DCP=4`) | Result |
|---:|---:|---:|---:|---:|---:|---|
| **4K** | `3,606` | **609.1 tok/s** (5.9s) | 546.6 tok/s (6.6s) | 585.5 tok/s (6.2s) | 203.7 tok/s (17.7s) | **PASS** |
| **16K** | `14,216` | 555.9 tok/s (25.6s) | **577.4 tok/s** (24.6s) | 571.5 tok/s (24.9s) | 300.9 tok/s (47.2s) | **PASS** |
| **60K** | `53,607` | **633.3 tok/s** (84.7s) | 560.2 tok/s (95.7s) | — | **325.9 tok/s** (164.5s) | **PASS** |
| **100K** | `89,202` | **611.1 tok/s** (146.0s) | 527.9 tok/s (169.0s) | — | — | **PASS** |
| **200K** | `178,460` | *(>131K)* | **502.9 tok/s** (354.9s) | — | 291.6 tok/s *(w3c)* | **PASS** |
| **250K** | `223,369` | *(>131K)* | **480.3 tok/s** (465.1s) | — | — | **PASS** |

- **16K Prefix-Cache Warm Hit (`NVFP4 262K`, `14,216` tokens):** cold `24.031 s` (`591.6 tok/s`) → warm **`0.209 s`** (**`114.98×` speedup**!).

---

## Core Engineering Breakthroughs (`v1 → v3`)

### 1. Custom 1-Shot RoCE RDMA Verbs (`engine/roce_1shot/`, `ROCE_1SHOT v2`)
Pure C++ `libibverbs` + inline NVRTC/PTX `sm_121` CUDA kernels over `rocep1s0f0` (GID 3), bypassing NCCL launch overhead on `tp:0` (`all_reduce`) **and** `dcp:0` (`all_gather` + `reduce_scatter` via scatter bit `0x80000000`):

| Collective | Shape | Payload | Max Err (eager / 200 CG) | `ROCE_1SHOT v2` | Stock NCCL 2.31 | Speedup |
|---|---|---:|---|---:|---:|---:|
| **`AR BF16`** | `1×6144` | 12 KiB | `0.0156 / 0.0156` | **13.4 µs** | 125.8 µs | **9.36×** |
| **`AR BF16`** | `4×6144` | 48 KiB | `0.0156 / 0.0156` | **28.6 µs** | 134.6 µs | **4.71×** |
| **`AR BF16`** | `16×6144` | 192 KiB | `0.0156 / 0.0156` | **80.0 µs** | 199.5 µs | **2.49×** |
| **`AG FP32`** *(LSE)* | `(4, 64)` | 1 KiB/rank | **`0.0000 / 0.0000`** | **10.3 µs** | 113.9 µs | **11.02×** |
| **`AG FP32`** *(LSE)* | `(16, 64)` | 4 KiB/rank | **`0.0000 / 0.0000`** | **11.2 µs** | 114.5 µs | **10.24×** |
| **`AG BF16`** *(Q)* | `(4, 16, 576)` | 72 KiB/rank | **`0.0000 / 0.0000`** | **46.1 µs** | 166.1 µs | **3.60×** |
| **`AG BF16`** *(Q)* | `(16, 16, 576)` | 288 KiB/rank | **`0.0000 / 0.0000`** | **145.0 µs** | 491.8 µs | **3.39×** |
| **`RS BF16`** *(DCP out)* | `(64, 4, 512)` | 256 KiB tot | `0.0156 / 0.0156` | **37.8 µs** | 165.2 µs | **4.37×** |
| **`RS BF16`** *(DCP out)* | `(64, 16, 512)` | 1024 KiB tot | `0.0156 / 0.0156` | **109.9 µs** | 441.8 µs | **4.02×** |
| **`RS BF16`** *(DCP out)* | `(64, 32, 512)` | 2048 KiB tot | `0.0156 / 0.0156` | **207.5 µs** | 525.9 µs | **2.53×** |

### 2. Native SM121 Blackwell PTX `nvfp4_ds_mla` (`sm12x_nvfp4_mla.py` v2_hoist)
vLLM's `_C_cache_ops.concat_and_cache_mla(..., "nvfp4_ds_mla")` rejects `sm_121`. We implemented the exact upstream **352 B/tok** layout (`256B` packed E2M1 NoPE + `64B` E4M3 RoPE + `32B` permuted E4M3 scales `8*(s&3)+(s>>2)`, **1.864× more KV/GiB** than `656B` FP8) using native Blackwell inline PTX (`cvt.rn.satfinite.e2m1x2.f32`, `cvt.rn.f16x2.e2m1x2`, `cvt.rn.f16x2.e4m3x2`, `mul.rn.f16x2`):
- **Hoisted scale conversion (`v2_hoist`)**: converts 32 E4M3 scales once into packed `f16x2` before broadcasting (`8×` fewer scale conversions), bit-for-bit identical to `v1` (`diff = 0.000000`).
- **Direct `topk_length` loop bound**: eliminates per-layer `[t, 2048]` `torch.where` allocations across 107 layers/step.
- **Adaptive piecewise tile/split dispatch**:
  - `M=1`: `b32/w4/s16` (`45.5 →` **`33.1–34.5 µs`**, **-26%**)
  - `M=4`: `b64/w8/s8` (`45.0 →` **`42.8 µs`**)
  - `M=16`: `b64/w8/s8` (`97.2 →` **`85.9 µs`**, **-12%**)
  - `M=64`: `b64/w8/s2` (`432.4 →` **`324.8 µs`**, **-25%**)
  - Prefill `M=512` ramp: `1629 →` **`1206 µs`** (**1.35×**); `M=2048` ramp: `7125 →` **`5507 µs`** (**1.29×**)
  - DCP `H=32 M=4 tl=512`: `64.5 →` **`47.0 µs`** (**1.37×**); `H=64 M=4`: `66.4 →` **`46.3 µs`** (**1.43×**)

### 3. Hybrid SM120 FP8 Sparse MLA + DCP Fixes
- **Triton v2 FP8 decode (`sm12x_sparse_mla.py`)**: `3.15–5.39×` faster (`M=1: 120.0 → 34.8 µs`, `M=20 H=32: 693.4 → 132.4 µs`), plus fused single-launch split merge.
- **Native FlashInfer `SparseMLASm120Wrapper` (`glm_nsa`, `arbitrary_fp32`, `lse_scale=log(2)`)**: `4.00×` faster `DCP=1` prefill, **`29.2×` faster** compacted `DCP=4` prefill!
- **`--no-dcp-q-replicate`**: eliminates the `+1.74 GiB/rank` DCP weight bloat (`99.05 → 97.31–97.52 GiB/rank`).
- **Runtime tuning**: `indexer_topk.py` canonicalize gated on `VLLM_BATCH_INVARIANT`, `prompt_logprob.py` `CHUNK_SIZE = 128`, `--async-scheduling`, `--disable-custom-all-reduce`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and pruned `cudagraph_capture_sizes`.

---

## Overnight Campaign Ablation Log (Complete)

| Wave | Config | KV Pool | `c=1` | `c=4` | `c=16` | Prefill | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| v1 Base | FP8, `MTP=4`, NCCL, Triton v1 | `137,950` | 18.71 | 33.07 | — | ~359 | Baseline |
| v1 Long | FP8, `DCP=4`, `MTP=3`, NCCL | `288,094` | 15.31 | 26.32 | — | ~126 | Baseline long-ctx |
| W1B | FP8, `MTP=5`, `ROCE_1SHOT`, Hyb | `137,387` | 21.80 | 37.61 | — | 611 | Kept MTP=2/3 over 5 |
| W1A | FP8, `MTP=4`, `ROCE_1SHOT`, Hyb | `140,816` | 22.45 | 39.69 | — | 652 | 16K/60K/100K PASS |
| W1C | FP8, `MTP=3`, `ROCE_1SHOT`, Hyb | `140,816` | 25.34 | 45.84 | — | **659** | FP8 peak prose/pf |
| W1D | FP8, `MTP=2`, `ROCE_1SHOT`, Hyb | `140,816` | 23.24 | **46.47** | — | 571 | FP8 peak c=4 |
| *W2A* | *FP8, `MTP=3`, Humming MoE* | *`140,816`* | *20.41* | *41.62* | *—* | *647* | ***Dropped*** *(trailed Marlin)* |
| W3A2 | NVFP4 v1, `DCP=1`, `MTP=3` | `268,159` | 23.62 | 42.76 | — | 567 | 5/5 PASS to 250K |
| W3B2 | NVFP4 v1, `DCP=2`, `MTP=3` | `536,319` | 20.22 | 40.16 | — | 422 | 16K/60K/200K PASS |
| W3C | NVFP4 v1, `DCP=4`, `MTP=3` | **`1,089,128`** | 20.93 | 38.98 | — | 295 | **First 1M**, 200K PASS |
| W4A | NVFP4 `v2h`, `DCP=1`, `MTP=3` | `264,996` | **27.84** *(math)* | 45.70 | 85.17 | 577 | **6/6 PASS to 250K**, 115× prefix |
| W5A | NVFP4 `v2h`, `DCP=4`, `RDMA DCP` | `1,059,987` | **25.59** *(math)* | 38.13 | **69.61** | **326** | **Turbo 1M** (`130.6 ms/step`!) |
| **W5B** | **NVFP4 `v2h`, `DCP=1`, `MTP=2`** | **`264,996`** | **23.92** *(code)* | 44.62 | **86.50** | **586** | **Default All-Around Champ** |
| **W5C** | **FP8, `DCP=1`, `MTP=3`** | `135,643` | **28.16** *(JSON)* | 43.05 | **86.55** | **633** | Peak FP8 prefill & JSON |
| W5D | NVFP4 `v2h`, `DCP=1`, `MTP=1` | `264,996` | 21.77 *(JSON)* | 42.78 | 78.38 | — | Confirms `MTP=2/3` win |

*Humming MoE/linear ablation (`W2A`) ran cleanly (`10/10`, `0.42 GiB` graphs) but trailed Marlin (`20.41/41.62` vs `25.34/45.84`), and vectorized `uint32` NVFP4 loads (`v3_u32`) trailed `v2_hoist` on prefill due to register pressure — both were cleanly dropped.*

---

## All 11 Overlays ([`engine/mounts.txt`](engine/mounts.txt))

| Overlay Path (`site-packages/...`) | Role |
|---|---|
| `vllm/v1/attention/ops/sm12x_nvfp4_mla.py` | Native SM121 Blackwell PTX + Triton `nvfp4_ds_mla` store & `v2_hoist` sparse MLA attention (352 B/tok) |
| `vllm/v1/attention/ops/sm12x_sparse_mla.py` | Hybrid SM12x dispatch (adaptive `v2_hoist` NVFP4 + Triton v2 FP8 + FlashInfer `SparseMLASm120Wrapper`) |
| `vllm/v1/attention/backends/mla/flashmla_sparse.py` | Routes SM12x `FLASHMLA_SPARSE`, enables `nvfp4_ds_mla` store & `fp8_supports_topk_length=True` DCP compaction |
| `vllm/distributed/device_communicators/roce_1shot_all_reduce.py` | Python/NVRTC launcher for `AR`, `AG`, and `RS` 1-shot RoCE RDMA Verbs kernels |
| `vllm/distributed/device_communicators/cuda_communicator.py` | Hooks `ROCE_1SHOT` ahead of `PYNCCL` on `tp:0` and (when `VLLM_ROCE_1SHOT_DCP=1`) on `dcp:0` |
| `vllm/model_executor/models/config.py` | Enables `FLASHMLA_SPARSE` with `fp8_ds_mla` and `nvfp4_ds_mla` on SM12x |
| `vllm/model_executor/layers/indexer_topk.py` | Uses `per_row` top-k on SM12x and gates `_canonicalize_topk_rows` on `VLLM_BATCH_INVARIANT` |
| `vllm/models/glm_loop/nvidia/attention.py` | Bypasses SM90/SM100-only CuteDSL path & skips wasted `loop_window_bank` on `dcp_rank != 0` |
| `vllm/models/deepseek_v32/nvidia/ops/fused_q_cutedsl.py` | Routes SM12x `fused_q` to Triton |
| `vllm/models/glm_loop/nvidia/mtp.py` | Propagates `packed_modules_mapping` into quantized MTP layer 78 |
| `vllm/v1/worker/gpu/sample/prompt_logprob.py` | Sets `CHUNK_SIZE = 128` to avoid prompt logprob memory spikes |

---

## Quantization: `Tech2wild/GLM-5.4-Int4-Int8Mix`

Custom mixed-precision `compressed-tensors` (`pack-quantized`) quantization of **`zai-org/GLM-5.4-BF16`** (`406.7 GB`, `378.77 GiB`, 282 shards, 177,920 tensors; verified 0 bad bit-widths across 58,368 expert tensors via `engine/tests/check_schemes.py`):

| Module Group | Precision | Group Size | Backend |
|---|---|---:|---|
| Routed MoE experts (layers 3–77; 75 MoE layers) | **INT4** symmetric | 128 | `MarlinExperts [w=int4, a=none]` |
| MTP layer 78 routed experts | **INT8** symmetric | 128 | `MarlinExperts [w=int8, a=none]` |
| Linears (layers 1–78 attn, dense MLPs, shared experts) | **INT8** symmetric | 128 | `MarlinLinearKernel` |
| Layer 0, vision, `embed_tokens`, `lm_head`, routers, indexer, gates | **BF16** | — | Unquantized BF16 |

---

## Quick Start (4× DGX Spark over RoCE + Single-Copy NFS)

1. **Pull stock arm64 image on all 4 Sparks** (manifest `sha256:bde579c2994540ae6b205f1fa139b0323893f207f5499236687dd7e4652e4238`):
   ```bash
   docker pull vllm/vllm-openai:glm54
   ```
2. **Build `libroce_1shot_verbs.so` once and copy `engine/` to all 4 Sparks:**
   ```bash
   bash engine/roce_1shot/build.sh
   (cd engine/overlays && sha256sum --quiet -c ../SHA256SUMS)
   ```
3. **Launch all 4 ranks (start ranks 3, 2, 1, then head rank 0):**
   ```bash
   # Default All-Around Champion: NVFP4 262K, MTP=2, c=16 -> 86.50 agg, 23.92 code, 585.5 prefill
   MODE=speed_256k WEIGHTS_ROOT=/var/tmp/models   bash engine/launch/launch-glm54-v2.sh 3   # Bluey (NFS host)
   MODE=speed_256k WEIGHTS_ROOT=/mnt/bluey-models bash engine/launch/launch-glm54-v2.sh 2   # Asusi
   MODE=speed_256k WEIGHTS_ROOT=/mnt/bluey-models bash engine/launch/launch-glm54-v2.sh 1   # Spark 4
   MODE=speed_256k WEIGHTS_ROOT=/mnt/bluey-models bash engine/launch/launch-glm54-v2.sh 0   # Reddie (API :8010)

   # Swap MODE=speed_256k_mtp3 (27.84 math), MODE=fp8_131k (633 prefill), MODE=dcp2_512k (536K KV), or MODE=dcp4_1m (1.06M KV!)
   ```
4. **Reproduce benchmarks:** [`results/v2/full_prompt_sweep.py`](results/v2/full_prompt_sweep.py) runs the exact 5-prompt `c=1`, `c=1..c=16`, and needle sweep used for all charts above.

---

## License & Attribution

See [`LICENSE`](LICENSE) and [`engine/licenses/`](engine/licenses/) (including Apache-2.0 attribution for adapted `sm12x` sparse-MLA scaffolding). All `roce_1shot` RDMA verbs code and `sm12x_nvfp4_mla.py` Blackwell PTX kernels are built for 4× DGX Spark (`sm_121`).
