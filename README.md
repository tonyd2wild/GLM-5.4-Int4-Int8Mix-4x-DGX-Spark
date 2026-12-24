# GLM-5.4 Int4-Int8Mix on 4× NVIDIA DGX Spark (`sm_121` / GB10)

> **v2 Milestone Update (2026-12-24 overnight campaign, in progress)** — added custom **1-shot RoCE RDMA Verbs all-reduce (`ROCE_1SHOT`)**, **hybrid SM120 sparse MLA** (optimized Triton v2 decode + native FlashInfer `SparseMLASm120Wrapper` CUDA prefill/`c=4`/DCP), **`--async-scheduling`**, **indexer canonicalize skip**, **trimmed CUDA graphs (`0.58–0.84 GiB`)**, and **`prompt_logprob` chunk 128**.
> - **`c=1` decode:** `18.71` → **`25.34 tok/s`** (**+35.4%**) at `MTP=3` (`23.24` / `24.01` at `MTP=2`)
> - **`c=4` agg decode:** `33.07` → **`46.47 tok/s`** (**+40.5%**) at `MTP=2` (`45.84` at `MTP=3`)
> - **Cold prefill:** `~359` → **`659.2 tok/s`** (**1.84×**)
> - **FP8 KV pool (`DCP=1`):** `137,950` → **`140,816` tokens** (`0.00 GiB` swap growth, `10/10` sanity, needles `16K/60K/100K` PASS)
> - **Next running now:** Native SM121 **`nvfp4_ds_mla`** (`352 B/tok`, **1.86× more KV/GiB** → target ~270K at `DCP=1`, ~520K at `DCP=2`, ~1M at `DCP=4`)!
>
> **Weights:** [`Tech2wild/GLM-5.4-Int4-Int8Mix`](https://huggingface.co/Tech2wild/GLM-5.4-Int4-Int8Mix) (`406.7 GB`, 282 shards, 177,920 tensors, Int4 g128 experts + Int8 g128 linears/MTP + BF16 dense layer 0 / vision / router / indexer / gates / `lm_head`).

This repository layers **read-only bind-mounted overlay files** over the stock `vllm/vllm-openai:glm54` arm64 image (plus `libroce_1shot_verbs.so` compiled inside the container). **Nothing inside the Docker image is modified.**

### v2 Milestone #1 Results (FP8 KV `fp8_ds_mla`, `ROCE_1SHOT` + Hybrid SM120 + `--async-scheduling`)

| Config | Backend | `c=1` prose 256 | `c=1` prose 512 | `c=1` code 512 | `c=4` agg decode | Cold Prefill | CUDA Graphs | Sanity / Needles |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **v1 baseline (`MTP=4`, NCCL, Triton v1)** | Marlin | 18.53 | 18.71 | — *(22.1 fib)* | 33.07 | ~359 tok/s | 1.23 GiB | 10/10, 60K PASS |
| **v2 Wave 1B (`MTP=5`)** | Marlin | 18.86 | 21.80 | 22.91 | 37.61 | 609.7–611.0 | 0.71 GiB | 10/10, 16K/60K PASS |
| **v2 Wave 1A (`MTP=4`)** | Marlin | 20.53 | 22.45 | 22.59 | 39.69 | 613.6–652.0 | 0.84 GiB | 10/10, **16K/60K/100K PASS** |
| **v2 Wave 1C (`MTP=3`)** | Marlin | 21.98 | **25.34** | 23.59 | 45.84 | **659.2** | **0.60 GiB** | 10/10, 16K PASS |
| **v2 Wave 1D (`MTP=2`)** | Marlin | **23.24** | 23.08 | **24.01** | **46.47** | 571.2 | **0.58 GiB** | 16K PASS |
| *v2 Wave 2A (`MTP=3`, ablation)* | *Humming* | *19.53* | *20.41* | *23.24* | *41.62* | *647.0* | *0.42 GiB* | *10/10, 16K PASS (dropped)* |

**1-Shot RoCE RDMA Verbs All-Reduce (`engine/roce_1shot/`, BF16, 4× DGX Spark over `rocep1s0f0`, GID 3):**
- `1×6144` (12 KiB): **13.4 µs** CG (`17.5 µs` eager) — **~9.0× vs NCCL**
- `4×6144` (48 KiB): **28.8 µs** CG — **~5.3× vs NCCL**
- `5×6144` (60 KiB): **34.1 µs** CG — **~4.7× vs NCCL**
- `6×6144` (72 KiB): **37.6 µs** CG — `16×6144`: **78.8 µs**, `20×6144`: **94.4 µs**, `32×6144`: **140.2 µs**
- `max_err = 0.0156` vs NCCL across 50 eager calls and 200 CUDA-graph replays on every shape (`results/v2/roce_r0.log`).

### v1 Headline Results (measured 2026-12-23/24 on 4× DGX Spark, FP8 KV `fp8_ds_mla`)

| Mode | Best For | Context / FP8 KV Pool | `c=1` Decode | `c=4` Agg Decode | Cold Prefill | MTP Acceptance |
|---|---|---|---:|---:|---:|---|
| **Speed (`TP4`, `DCP=1`, `MTP=4`)** | Single-user latency | 131K / `137,950` tok (`7.26 GiB`) | **18.53–18.71 tok/s** *(22.1 code)* | 33.07 tok/s | **~359 tok/s** | `p0=79.3%, p1=54.7%, p2=37.8%, p3=24.2%` (**2.96 tok/step**) |
| **High-Batch (`TP4`, `DCP=1`, `MTP=1`)** | Multi-agent throughput | 131K / `137,950` tok (`7.26 GiB`) | 17.87 tok/s | **39.73 tok/s** | ~348 tok/s | `p0=83.5%` (`c=1`), `82.0%` (`c=4`) (**1.83 tok/step**) |
| **Long-Context (`TP4`, `DCP=4`, `MTP=3`)** | 200K–262K prompts | **262K / `288,094` tok** (`3.91 GiB`)² | 15.31 tok/s | 26.32 tok/s | ~126 tok/s | `p0=80.5%, p1=48%, p2=33%` (**2.63–2.80 tok/step**) |
| **Baseline (`TP4`, `DCP=1`, eager, `MTP=0`)** | Reference bring-up | 65K / `69,560` tok (`3.73 GiB`) | 5.56 e2e¹ | 17.30 e2e¹ | ~367 tok/s | n/a |

¹ *Baseline bench script read `delta.reasoning_content` while the `glm47` parser streams `delta.reasoning`, so only end-to-end throughput (`total_out / wall_s`) was recorded for baseline; later runs read both fields.*
² *At `KV_CACHE_BYTES=6500000000` (`6.05 GiB/rank`), `DCP=4` yields **`445,716` tokens** (`1.70×` concurrency at 262,144), though tighter RAM (`2.3 GiB` idle on head) caused swapping under heavy prefill. `KV_CACHE_BYTES=4200000000` (`3.91 GiB/rank`) gives **`288,094` tokens** (`1.10×` at 262,144) with `4.6–6.2 GiB` idle headroom.*

- **10/10 short factual & coding prompts** (`temp=0`): PASS, zero repetition loops
- **100% needle-in-a-haystack recall:** **1K, 4K, 16K, 60K** *(baseline, DCP4, and MTP4)*, and **100K (`107,303` tokens)** — all PASS
- **Prefix cache repeat (`2,722` tok):** exact match (`19.34 s → 13.52 s`)

---

## Why Stock `vllm/vllm-openai:glm54` Needs Overlays on DGX Spark (`sm_121`)

In the stock arm64 image `vllm/vllm-openai:glm54` (manifest digest `sha256:bde579c2994540ae6b205f1fa139b0323893f207f5499236687dd7e4652e4238`, arm64 build digest starting `81ec2fad27c3`, `vllm 0.1.dev26450+g3f71d086c`, Python 3.14, PyTorch 2.14.0+cu130, CUDA 13.2.1):

- `_flashmla_C` ships only **`sm_90` / `sm_100`** cubins (no `sm_121`), and `FLASHINFER_MLA_SPARSE` (TRTLLM) is SM100-only.
- `_C` and `_moe_C` stop at `sm_120` (load on `sm_121`), while `deep_gemm` JIT-compiles via `nvcc` and ships `sm_120` MQA sources.
- GLM-5.4's `glm_loop` uses **two-bank sparse MLA attention** (78 full KV slots + 28 windowed loop slots + 21 indexer layers) and requires FP8 KV support plus quantized MTP `packed_modules_mapping` propagation.

All **7 overlay files** in [`engine/overlays/`](engine/overlays/) are untouched from the verified port (`engine/SHA256SUMS` and `engine/STOCK_SHA256SUMS` enforced on every launch):

| Overlay path (`site-packages/...`) | What it fixes on SM12x / GB10 |
|---|---|
| `vllm/v1/attention/ops/sm12x_sparse_mla.py` | Portable Triton sparse-MLA kernel reading `fp8_ds_mla` (656 B/entry: 512 `fp8_e4m3` + 4 `fp32` scales + 64 `bf16` RoPE). Fits SM12x's **99 KB** shared memory, uses **int64** byte offsets (prevents `2^31` overflow), and supports split-KV (`VLLM_SM12X_SPARSE_MLA_SPLITS`). |
| `vllm/v1/attention/backends/mla/flashmla_sparse.py` | Routes SM12x `FLASHMLA_SPARSE` through `sm12x_sparse_mla.py`, removes unnecessary head padding (upper bound 64-head chunk), keeps `fp8_ds_mla` prefill on SM12x, and implements two-bank loop calls (including DCP-only rank-0 window merging). |
| `vllm/model_executor/models/config.py` | Permits `FLASHMLA_SPARSE` with `fp8_ds_mla` on SM12x for `GlmLoopForCausalLMConfig`. |
| `vllm/model_executor/layers/indexer_topk.py` | Selects `top_k_per_row_decode` (`per_row`) on SM12x instead of `persistent_topk` (which requests more blocks than GB10's 48 SMs and requires 128 KB shared memory vs SM12x's 99 KB). |
| `vllm/models/glm_loop/nvidia/attention.py` | Bypasses the SM90/SM100-only CuteDSL kernel path on SM12x. |
| `vllm/models/deepseek_v32/nvidia/ops/fused_q_cutedsl.py` | Routes SM12x `fused_q` to the Triton kernel instead of CuteDSL. |
| `vllm/models/glm_loop/nvidia/mtp.py` | Copies `packed_modules_mapping` into the MTP draft's own `quant_config` so compressed-tensors MTP projections (`layer 78`) build as quantized `MarlinLinearKernel` / `MarlinExperts` instead of unquantized tensors. |

Unified diffs for all 7 files live in [`engine/patches/`](engine/patches/). The only edit outside `overlays/` is a 2-line optional `DCP="${DCP:-1}"` env var added to [`engine/launch/launch-glm54-tp4.sh`](engine/launch/launch-glm54-tp4.sh) to pass `--decode-context-parallel-size "$DCP"` when `DCP > 1`.

---

## Quantization: `Tech2wild/GLM-5.4-Int4-Int8Mix`

Custom mixed-precision `compressed-tensors` (`pack-quantized`) quantization of **`zai-org/GLM-5.4-BF16`**:

- **Total size:** `406.7 GB` (`378.77 GiB` safetensors payload, **282 shards**, **177,920 tensors**)
- **Verified with `engine/tests/check_schemes.py`:** **58,368 expert tensors, 0 with the wrong bit width**

| Module Group | Precision | Group Size | vLLM Backend Selected |
|---|---|---:|---|
| Routed MoE experts (layers 3–77; 75 MoE layers) | **INT4** symmetric | 128 | `MarlinExperts [w=int4, a=none]` (75 layers) |
| MTP layer 78 routed experts | **INT8** symmetric | 128 | `MarlinExperts [w=int8, a=none]` (1 layer) |
| Linears (layers 1–78 attn `q_a`/`q_b`/`kv_a`/`kv_b`/`o_proj`, dense MLPs, shared experts) | **INT8** symmetric | 128 | `MarlinLinearKernel` (462 target + 6 MTP) |
| Layer 0 (dense), vision tower, `embed_tokens`, `lm_head`, router `mlp.gate`, indexer, `eh_proj`, `shared_head`, loop gates | **BF16** (ignored / unquantized) | — | unquantized `[w=bfloat16]` (167 target + 7 MTP) |

Full `quantization_config`: [`engine/quantization_config.json`](engine/quantization_config.json).

---

## Cluster Layout (4× DGX Spark over RoCE + Single-Copy NFS)

One copy of the weights lives on Bluey (`/var/tmp/models/GLM-5.4-Int4-Int8Mix`); the other three nodes mount it read-only over the RoCE fabric at `/mnt/bluey-models/GLM-5.4-Int4-Int8Mix`.

| TP Rank | Host | Fabric IP (`enp1s0f0np0`) | Weights Root | Notes |
|---|---|---|---|---|
| 0 (head) | Reddie (`spark-9de7`) | `192.168.192.2` | `/mnt/bluey-models` | Serves HTTP API |
| 1 | Spark 4 (`gx10-25b7`) | `192.168.192.4` | `/mnt/bluey-models` | `--headless` |
| 2 | Asusi (`gx10-2f59`) | `192.168.192.3` | `/mnt/bluey-models` | `--headless` |
| 3 | Bluey (`spark-3977`) | `192.168.192.1` | `/var/tmp/models` | Local NVMe + NFS export |

---

## Setup & Launch

### 1. Prerequisites
1. **Pull the exact arm64 image on all 4 nodes** (~25–26 GB disk per node unpacked):
   ```bash
   docker pull vllm/vllm-openai:glm54
   ```
   Verify `arm64` and digest `sha256:bde579c2994540ae6b205f1fa139b0323893f207f5499236687dd7e4652e4238`.
2. **Stage `engine/` and `repo53/launch/cache_flusher.sh` on all 4 nodes** (e.g. `/var/tmp/glm54_work`).
3. **Verify overlay and stock checksums** (also enforced by the launcher):
   ```bash
   (cd engine/overlays && sha256sum --quiet -c ../SHA256SUMS)
   docker run --rm -i --entrypoint bash vllm/vllm-openai:glm54 \
     -c "cd /usr/local/lib/python3.14/dist-packages && sha256sum --quiet -c -" \
     < engine/STOCK_SHA256SUMS
   ```
4. **NFS threads & read-only mount** (especially after a reboot, when `nfsd` resets to 8 threads):
   ```bash
   # On Bluey (rank 3, host of weights):
   sudo rpc.nfsd 32

   # On ranks 0, 1, 2:
   sudo mount -t nfs -o ro,rsize=1048576,wsize=1048576 \
     192.168.192.1:/var/tmp/models /mnt/bluey-models
   ```
5. **Verify quantization schemes (CPU-only, fastest on Bluey):**
   ```bash
   SITE=/usr/local/lib/python3.14/dist-packages
   ENGINE=/var/tmp/glm54_work/engine
   M=()
   while read -r f; do M+=(-v "$ENGINE/overlays/$f:$SITE/$f:ro"); done < "$ENGINE/mounts.txt"
   docker run --rm --network none "${M[@]}" \
     -v /var/tmp/models/GLM-5.4-Int4-Int8Mix:/models/glm-5.4:ro \
     -v "$ENGINE/tests:/tests:ro" \
     --entrypoint python3 vllm/vllm-openai:glm54 /tests/check_schemes.py /models/glm-5.4
   # Expected: 58368 expert tensors, 0 with the wrong bit width []
   ```

### 2. Pre-load cache flush & launch (exact order: **1 → 2 → 3 → 0**)

On **all 4 nodes**, drop page caches (`MemAvailable >= 112 GiB`) and run [`repo53/launch/cache_flusher.sh`](repo53/launch/cache_flusher.sh) during weight loading:

```bash
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
setsid nohup bash /var/tmp/glm54_work/repo53/launch/cache_flusher.sh \
  >/var/tmp/cache_flusher.log 2>&1 < /dev/null &
echo $! > /var/tmp/cache_flusher.pid
```

Pick one mode and run ranks in order **1, 2, 3, 0**:

```bash
# Speed Mode (best single-user tok/s, 131K ctx, 137,950 FP8 KV tokens):
COMMON="PORT=8010 MASTER_PORT=29500 DCP=1 SPLITS=8 EAGER=0 MTP_TOKENS=4 MAX_MODEL_LEN=131072 KV_CACHE_BYTES=7800000000"

# High-Batch Mode (best 4-request agg tok/s, 131K ctx, 137,950 FP8 KV tokens):
# COMMON="PORT=8010 MASTER_PORT=29500 DCP=1 SPLITS=8 EAGER=0 MTP_TOKENS=1 MAX_MODEL_LEN=131072 KV_CACHE_BYTES=7800000000"

# Long-Context Mode (262K ctx, 288,094 FP8 KV tokens in 3.91 GiB/rank):
# COMMON="PORT=8010 MASTER_PORT=29500 DCP=4 SPLITS=8 EAGER=0 MTP_TOKENS=3 MAX_MODEL_LEN=262144 KV_CACHE_BYTES=4200000000"

# Run on each node in order 1 -> 2 -> 3 -> 0:
env $COMMON WEIGHTS_ROOT=/mnt/bluey-models bash /var/tmp/glm54_work/engine/launch/launch-glm54-tp4.sh 1  # Spark 4
env $COMMON WEIGHTS_ROOT=/mnt/bluey-models bash /var/tmp/glm54_work/engine/launch/launch-glm54-tp4.sh 2  # Asusi
env $COMMON WEIGHTS_ROOT=/var/tmp/models       bash /var/tmp/glm54_work/engine/launch/launch-glm54-tp4.sh 3  # Bluey
env $COMMON WEIGHTS_ROOT=/mnt/bluey-models bash /var/tmp/glm54_work/engine/launch/launch-glm54-tp4.sh 0  # Reddie (head)
```

Once `curl -sf http://127.0.0.1:8010/health` returns `200`, stop `cache_flusher.sh` on all 4 nodes.

> **65K First-Boot Note:** The default `KV_CACHE_BYTES=3700000000` (3.44 GiB) in `launch-glm54-tp4.sh` is **0.07 GiB short** of vLLM's exact `65,536`-token requirement (`3.51 GiB`, max est. `64,192` tokens). Pass **`KV_CACHE_BYTES=4000000000`** (`3.73 GiB` → `69,560` FP8 tokens).

---

## Detailed Measured Results

### Throughput & Speculative Decoding (`fp8_ds_mla`, `temperature=0`)

| Config | `c=1` Decode (256 / 512) | `c=1` E2E | `c=1` TTFT | `c=4` Agg Decode | `c=4` Agg E2E | `c=4` Per-Req | `c=4` Avg TTFT | Cold Prefill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`DCP=1`, `SPLITS=1`, eager, `MTP=0`, 65K) | — | 5.56 tok/s | — | — | 17.30 tok/s | ~4.33 tok/s | — | ~367 tok/s |
| High-Batch (`DCP=1`, `SPLITS=8`, graphs, `MTP=1`, 131K) | 17.87 / — tok/s | 17.39 tok/s | 0.45 s | **39.73 tok/s** | **38.48 tok/s** | **9.98 tok/s** | **0.941 s** | ~348 tok/s |
| **Speed (`DCP=1`, `SPLITS=8`, graphs, `MTP=4`, 131K)** | **18.53 / 18.71 tok/s** | **17.98 / 18.45 tok/s** | **0.44–0.48 s** | 33.07 tok/s | 32.19 tok/s | 8.82 tok/s | 0.960 s | **~359 tok/s** |
| Long-Ctx (`DCP=4`, `SPLITS=8`, graphs, `MTP=3`, 262K) | 15.31 / — tok/s | 14.66 tok/s | 0.805 s | 26.32 tok/s | 25.23 tok/s | 6.65 tok/s | 1.834 s | ~126 tok/s |

**MTP Acceptance (measured via Prometheus `/metrics`):**
- **`MTP=1` (`DCP=1`):** `c=1` **116/139 (83.5%, 1.83 tok/step)** · `c=4` **460/561 (82.0%, 1.82 tok/step)** · cumulative **888/1,042 (85.2%)**
- **`MTP=3` (`DCP=4`, clean idle, 628 drafts):** `p0=83.1%`, `p1=55.6%`, `p2=40.6%` (**2.79 tok/step** cumulative; `c=1` bench `2.63`, `c=4` bench `2.62`)
- **`MTP=4` (`DCP=1`, 825 drafts):** `p0=79.3%`, `p1=54.7%`, `p2=37.8%`, `p3=24.2%` (**2.96 tok/step** cumulative; `c=1` 512 tok `2.82`, `python_fib` code reached **22.1 tok/s e2e**)

### Memory Footprint per Node (~121 GiB visible unified memory)

| Config | Weights / Rank | FP8 KV Reserved | KV Pool Capacity | CUDA Graphs | `MemAvail` Idle (R/S4/A/B) | `MemAvail` Post-Needle (R/S4/A/B) |
|---|---:|---:|---|---:|---|---|
| 65K Baseline (`EAGER=1`, `MTP=0`) | **94.81 GiB** | 3.73 GiB | `69,560` tok (1.06×) | off | 11.7 / 13.3 / 13.3 / 13.3 GiB | 11.3 / 12.9 / 12.9 / 12.9 GiB *(63.7K)* |
| 131K High-Batch (`MTP=1`) | **97.34 GiB** | 7.26 GiB | `137,950` tok (1.05×) | 0.57 GiB (11 s) | 4.7 / 6.3 / 6.3 / 6.3 GiB | 1.8 / 3.4 / 3.4 / 3.5 GiB *(107.3K)* |
| **131K Speed (`MTP=4`)** | **97.34 GiB** | 7.26 GiB | `137,950` tok (1.05×) | 1.23 GiB (12 s) | 4.1 / 5.7 / 5.7 / 5.8 GiB | 1.3 / 2.9 / 2.8 / 2.8 GiB *(63.7K)* |
| 262K Long-Ctx (`DCP=4`, `MTP=3`, 4.2 GB) | **99.05 GiB** | 3.91 GiB | **`288,094` tok (1.10×)** | 1.12 GiB (12 s) | 4.6 / 6.2 / 6.1 / 5.6 GiB | 1.6 / 3.5 / 3.4 / 3.6 GiB *(63.6K)* |
| 262K Long-Ctx (`DCP=4`, `MTP=3`, 6.5 GB) | **99.05 GiB** | 6.05 GiB | **`445,716` tok (1.70×)** | 0.90 GiB (11 s) | 2.3 / 3.9 / 3.9 / 4.0 GiB | swapped under load |

- **Missing / unexpected tensors:** **0 / 0** across every boot.
- **Shard load time (282 shards):** ~345–358 s (~5.8 min over NFS; ~158 s local NVMe on Bluey).

### Correctness & Needle-in-a-Haystack (`temperature=0`, `fp8_ds_mla`)

- **10/10 short factual & coding prompts** (65K baseline): all accurate, coherent, no repetition loops (`capital_france`, `math_mul=1591`, `physics_light=8m20s`, `history_moon=1969`, `python_fib`, `sql_groupby`, `logic_riddle=No`, `cs_bigo=O(log n)`, `chem_water=H₂O / 18.02 g/mol`, `python_pal`).
- **Prefix cache repeat (`2,722` tok):** exact match (`HARBOR-5510-PRISM`), `19.34 s → 13.52 s`.
- **Parity check (`MTP=1`, `MTP=4`, `DCP=4` vs eager baseline):** consistent accurate outputs across `capital_france`, `math_mul`, and `python_fib`.

| Needle Test | Mode | Actual `prompt_tokens` | Output | Elapsed | Result |
|---|---|---:|---|---:|---|
| 1K | 65K Baseline | `1,087` | `KESTREL-4829-ORBIT` | 13.34 s | **PASS** |
| 4K | 65K Baseline | `4,263` | `FJORD-7315-COMET` | 25.24 s | **PASS** |
| 16K | 65K Baseline | `16,839` | `TUNDRA-9042-QUARTZ` | 56.67 s | **PASS** |
| 16K | 262K `DCP=4, MTP=3` | `16,862` | `CANYON-3847-COPPER` | 132.06 s | **PASS** |
| 60K | 65K Baseline | `63,724` | `SOLSTICE-6184-BASALT` | 173.47 s | **PASS** |
| 60K | 262K `DCP=4, MTP=3` | `63,635` | `LANTERN-8291-SILVER` | 506.95 s | **PASS** |
| 60K | **131K `MTP=4`** | `63,675` | `FALCON-6294-OBSIDIAN` | 177.45 s | **PASS** |
| 100K | 131K `MTP=1` | `107,303` | `MERIDIAN-2759-GLACIER` | 308.36 s | **PASS** |

---

## Why GLM-5.4 Is ~18.7 tok/s vs GLM-5.2's ~28.8 tok/s (And v2 Roadmap)

Per forward layer, GLM-5.4 is actually **slightly faster** than GLM-5.2 was on 4× DGX Spark:
1. **106 effective layers vs 78 (+36% compute/step):** GLM-5.4 loops 28 layers twice (`78 + 28 = 106`). At `MTP=4`, step time is **`151 ms/step` = `1.42 ms/layer`** (vs GLM-5.2's `~118 ms/step` = `1.51 ms/layer`). The extra 28 layers alone scale `28.8 tok/s` down to `~21.2 tok/s`.
2. **MTP acceptance:** GLM-5.2 averaged `~3.4 tok/step` on its bench; GLM-5.4 `MTP=4` averaged **`2.80–2.96 tok/step`** on prose (and hit **22.1 tok/s** on code), accounting for the rest (`21.2 × 2.88/3.4 ≈ 18.0 tok/s`).
3. **Why `DCP=4` slowed down (`15.31 tok/s` decode, `126 tok/s` prefill):** Under `DCP=4`, every rank gathers **64 heads** (4× the `sm12x_sparse_mla.py` attention work of `DCP=1`'s 16 heads/rank) plus 106 extra RoCE all-to-all merges per step.

### v2 Optimization Roadmap
1. **`--async-scheduling` & `torch.compile`:** currently running `CompilationMode.NONE` with synchronous scheduling.
2. **Native SM12x CUDA sparse-MLA kernel (B12X-style)** replacing the portable Triton kernel (`sm12x_sparse_mla.py`).
3. **DFlash2 speculative decoding (`k=7`)** once supported upstream in vLLM (tracked in vLLM issue #77269).
4. **`DCP=2` + `--dcp-comm-backend ag_rs`:** halves head-gather work (`32` vs `64` heads) and avoids `a2a`/`q_replicate`'s `+1.71 GiB` weight overhead while targeting **200K+ context**.
5. **Tune `max_num_batched_tokens`** (vLLM warns `2048` may be suboptimal when speculative draft slots are enabled).

---

## Repository Structure

```text
engine/
  mounts.txt                    # Exact 7 files bind-mounted into site-packages
  SHA256SUMS                    # Checksums for overlays/
  STOCK_SHA256SUMS              # Checksums for stock vllm/vllm-openai:glm54 files
  quantization_config.json      # compressed-tensors config placed in checkpoint config.json
  overlays/vllm/...             # The 7 patched/new files mounted read-only (unmodified)
  patches/*.patch               # Unified diffs against the stock image
  launch/
    launch-glm54-tp4.sh         # Multi-node TP4 (+ optional DCP) RoCE launcher with safety guards
    kv_budget.py                # Analytical per-rank memory/KV budget calculator
    spark-test.sh               # Single-Spark import/kernel/topk tests
    spark5-probe.sh             # Single-Spark tiny-checkpoint probe wrapper
  tests/
    check_schemes.py            # Verifies built vs stored expert bit widths across all shards
    test_sm12x_kernel.py        # fp64 reference tests for sm12x_sparse_mla.py
    test_topk_gpu.py            # Indexer per_row top-k validation
    run_tiny.py, probe.py, ...  # Tiny checkpoint int4/int8, BF16, and MTP checks
  evidence/                     # Fatbin arch inspection & image metadata
  licenses/                     # Apache-2.0, NOTICE, ATTRIBUTION, CHANGES
repo53/
  launch/cache_flusher.sh       # Periodic drop_caches helper during weight loading
ENGINE_REPORT.md                # Pre-port upstream analysis report
```

---

## Licenses & Attribution

- **Source code, overlays, patches, and launch scripts:** [Apache License 2.0](engine/licenses/LICENSE-CosmicRaisins-Apache-2.0). See [`engine/licenses/NOTICE-CosmicRaisins`](engine/licenses/NOTICE-CosmicRaisins), [`engine/licenses/ATTRIBUTION-CosmicRaisins.md`](engine/licenses/ATTRIBUTION-CosmicRaisins.md), and [`engine/licenses/CHANGES-CosmicRaisins.md`](engine/licenses/CHANGES-CosmicRaisins.md).
- **Model weights:** Not relicensed by this repository; [`Tech2wild/GLM-5.4-Int4-Int8Mix`](https://huggingface.co/Tech2wild/GLM-5.4-Int4-Int8Mix) derives from `zai-org/GLM-5.4-BF16` and remains subject to Z.ai's upstream model license terms.
- **Credits:**
  - **vLLM project** (Apache-2.0) — base engine, `GlmMoeDsa`, `glm_loop`, Marlin WNA16, `glm47` parsers
  - **CosmicRaisins** (Apache-2.0) — `sm12x` sparse-MLA kernel lineage, int64 overflow fix, indexer bounds guards, quantized-draft `packed_modules_mapping` fix
  - **jasl** — portable `sm12x` sparse-MLA and DeepGEMM-fallback kernel lineage
  - **Aiden Le (`aidendle94`) / local-inference-lab** — B12X & adaptive-MTP foundation
  - **back199640** — FP8 decode head-padding reduction
  - **NVIDIA** — CUDA, FlashInfer, CUTLASS, NCCL, DGX Spark / GB10
