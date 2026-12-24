# GLM-5.4 on 4x DGX Spark: test plan

Smallest step first. Stop at the first failure. Every step needs a Spark GPU that is
**idle** (the scripts refuse otherwise), so DeepSeek has to be down on that node, with the
owner's yes. Steps 1 to 5 need one Spark; steps 6 to 8 need all four.

Nothing here has run on a GPU. Thresholds marked * are chosen, not measured.

## 0. On a Mac or any CPU (done 12-23, all pass)
Needs Python 3.14, torch 2.14, compressed-tensors 0.20.1, transformers 5.24.1. For the guards
test, `MERGED` is a copy of `image_src` with `overlays/vllm` copied over it.

| Command | Pass |
|---|---|
| `python tests/test_sm12x_kernel.py --cpu` | `ALL PASS` |
| `PYTHONPATH=MERGED python tests/test_guards_cpu.py` | `ALL PASS` (stock source fails) |
| `PYTHONPATH=image_src python prove_quant_config.py --root ..` | `RESULT: PASS` |
| the same with `--stock-mtp` | FAIL on 12 tensors: the draft bug is real |

## Before step 1
- Copy `engine/` without `image_src/` to every node. Pull the arm64 image (digest starts `81ec2fad27c3`).
- Driver: the CUDA 13.0 driver on Spark 5 runs this image (steps 1 to 5, 12-23). No update needed.
- The image has to be on all four nodes; compressed layers are about 9.5 GB.

## 1. Import (one Spark, 2 minutes, no weights)
`launch/spark-test.sh import`
Pass: `IMPORT OK`, capability 12.1, `deep_gemm True`.
If `deep_gemm` is False: nvcc was not found. The inspected layers hold it only as the pip package
`nvidia/cu13/bin/nvcc`; point `CUDA_HOME` at a full toolkit. The indexer cannot run without it.

## 2. Attention kernel against the fp64 reference (one Spark, 5 minutes, ~3 GB)
`launch/spark-test.sh kernel`
Pass: `ALL PASS`. This compiles the Triton kernel for sm_121, checks both bank widths, empty rows,
padded pages, slots past 2^31 bytes and the real `merge_banks`.
Record the `TIME` lines. One 2048-key call runs once per slot (106 slots), so
ms x 106 is the attention cost per token. Use the fastest `splits` value as `SPLITS` later.
If Triton reports shared memory overflow: lower `_BLOCK_N` to 16.

## 3. Indexer top-k (one Spark, 1 minute)
`launch/spark-test.sh topk`
Pass: four `PASS` lines, choice `per_row`.

## 4. Tiny checkpoint, no MTP (one Spark, ~10 minutes, ~40 GB disk, ~20 GB memory)
`tests/make_pair.sh` builds the checkpoints inside the image. Use the **8-expert** pair: with 8 of 8
experts chosen, no routing near-tie can flip an expert.
1. `check_schemes.py v2_e8`: 0 experts with the wrong bit width.
2. `probe_mlp.py v2_e8`: every line `bad rows 0` (each MoE against the checkpoint in plain torch).
3. `run_tiny.py run v2_e8`, `run v2_e8_bf16`, then `cmp`: all PASS.
4. `probe.py v2_e8 OUT '{"n":[60,500,2000,3000,9000],"steps":32,"fixed":true}'`: PASS (< 0.15). Every
   route attends the same evenly spaced tokens, so this tests five prefill chunks, both banks and the
   fp8 KV without the top-k choice. Measured 12-23: 0.063 at 60 tokens and at 9000.

`launch/spark5-probe.sh <log> <command>` runs any of these with the overlays mounted.
Past 2048 tokens decode and prefill may pick a few different tokens at the top-k cut, because a
random indexer has hundreds of scores within rounding noise of it; run_tiny allows for that.
Limit: there is no independent GLM-5.4 implementation to compare with. A mistake in the attention
shared by prefill and decode shows up only in step 7.

First version of this step failed with logprob jumps up to 9: the tiny layout put a coda layer on the
MTP layer's number, so its int4 experts were built as int8 and loaded half-filled without an error.
`make_tiny_checkpoint.py` now refuses such a layout. The real layout is not affected.

## 5. Tiny checkpoint with MTP (one Spark, ~3 minutes)
`run_tiny.py run v2_e8 OUT 1`, then `cmp` against step 4's int4int8 output.
Pass: all PASS. Acceptance is meaningless here: the weights are random.

## 6. Full model, first boot (all four Sparks)
Needs: the finished quant, on **Bluey** at `/var/tmp/models/GLM-5.4-Int4-Int8Mix` (Reddie has only 46 GB
free). Bluey exports `/var/tmp/models` over NFS; the other three must mount it, and `WEIGHTS_ROOT` must name
that path on each node (the launcher has no default for it). `quantization_config.json`
placed in the checkpoint's `config.json` under `quantization_config`, replacing what the
quantizer wrote; `check_schemes.py` on that directory reporting 0 wrong (CPU only, reads headers); >= 112 GiB available per node; `repo53/launch/cache_flusher.sh` running during load.
Set `PORT` and `MASTER_PORT`, keep the defaults (eager, no MTP, 65536 context), start ranks 1, 2, 3, 0.
Pass: `/health` answers, no missing or unexpected tensors, and weights per rank within 2 GiB of
the 94.1 GiB that `launch/kv_budget.py` predicts. Record MemAvailable after load.

## 7. Full model, correctness
- Ten short factual and coding prompts, temperature 0: coherent, no repetition loops.
- Needle prompts at 1k, 4k, 16k and 60k tokens: found every time. 4k and up depend on the top-k
  bank; a fluent answer that misses the needle points at the prefix bank or the indexer.
- The same prompt twice, second time from the prefix cache: same answer.

## 8. Speed and size, one change at a time
1. `SPLITS` 1, 4, 8 at one request. 2. `EAGER=0`. 3. `MTP_TOKENS=1`, with about 2.5 GiB more
weights: text must match MTP off, and acceptance should be well above zero.
4. `MAX_MODEL_LEN=131072 KV_CACHE_BYTES=7500000000`. Pass: no OOM and >= 4 GiB* MemAvailable
under load. 262144 leaves about 1.5 GiB by estimate: do not try it without DCP or smaller KV.

## Rollback
Remove the `vllm_glm54` container on each node and restart the previous lane with its own script.
The overlays are mounts; nothing in the image or on the host changes.
