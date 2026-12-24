#!/usr/bin/env bash
set -euo pipefail
# Turnkey v3 launcher for GLM-5.4-Int4-Int8Mix on 4x NVIDIA DGX Spark (sm_121 / GB10).
# Usage:
#   MODE=speed_256k bash engine/launch/launch-glm54-v2.sh <0|1|2|3>
#
# Presets (any env var below may be overridden explicitly):
#   speed_256k       (default) NVFP4 262K ctx (264,996 KV), DCP=1, MTP=2, c=16 -> 86.50 agg, 23.92 code, 585.5 prefill
#   speed_256k_mtp3  NVFP4 262K ctx (264,996 KV), DCP=1, MTP=3, c=16 -> 27.84 math, 27.17 JSON, 45.70 c=4, 6/6 needles to 250K
#   fp8_131k         FP8 131K ctx (135,643-140,816 KV), DCP=1, MTP=3, c=16 -> 28.16 JSON, 86.55 c=16, 633.3 prefill
#   dcp2_512k        NVFP4 524K ctx (536,319 KV), DCP=2 ag_rs no-qrep, MTP=3 -> 20.59 code, 40.16 c=4, 422 prefill
#   dcp4_1m          NVFP4 1M ctx (1,059,987 KV), DCP=4 ag_rs no-qrep, MTP=3, ROCE_1SHOT_DCP=1 -> 25.59 math, 69.61 c=16, 325.9 prefill

RANK="${1:?usage: launch-glm54-v2.sh <0|1|2|3>}"
MODE="${MODE:-speed_256k}"

case "$MODE" in
  speed_256k)
    DEF_KV_DTYPE=nvfp4_ds_mla; DEF_DCP=1; DEF_DCP_BACKEND=""; DEF_NO_DCP_Q_REP=0
    DEF_MAX_MODEL_LEN=262144; DEF_KV_CACHE_BYTES=8400000000; DEF_MTP_TOKENS=2
    DEF_MAX_NUM_SEQS=16; DEF_MAX_BATCHED_TOKENS=4096
    DEF_CG_SIZES="1,2,3,4,6,8,12,16,18,24,36,48"; DEF_ROCE_DCP=0
    ;;
  speed_256k_mtp3)
    DEF_KV_DTYPE=nvfp4_ds_mla; DEF_DCP=1; DEF_DCP_BACKEND=""; DEF_NO_DCP_Q_REP=0
    DEF_MAX_MODEL_LEN=262144; DEF_KV_CACHE_BYTES=8400000000; DEF_MTP_TOKENS=3
    DEF_MAX_NUM_SEQS=16; DEF_MAX_BATCHED_TOKENS=4096
    DEF_CG_SIZES="1,2,3,4,8,12,16,24,32,48,64"; DEF_ROCE_DCP=0
    ;;
  fp8_131k)
    DEF_KV_DTYPE=fp8_ds_mla; DEF_DCP=1; DEF_DCP_BACKEND=""; DEF_NO_DCP_Q_REP=0
    DEF_MAX_MODEL_LEN=131072; DEF_KV_CACHE_BYTES=7900000000; DEF_MTP_TOKENS=3
    DEF_MAX_NUM_SEQS=16; DEF_MAX_BATCHED_TOKENS=4096
    DEF_CG_SIZES="1,2,3,4,8,12,16,24,32,48,64"; DEF_ROCE_DCP=0
    ;;
  dcp2_512k)
    DEF_KV_DTYPE=nvfp4_ds_mla; DEF_DCP=2; DEF_DCP_BACKEND=ag_rs; DEF_NO_DCP_Q_REP=1
    DEF_MAX_MODEL_LEN=524288; DEF_KV_CACHE_BYTES=8500000000; DEF_MTP_TOKENS=3
    DEF_MAX_NUM_SEQS=8; DEF_MAX_BATCHED_TOKENS=2048
    DEF_CG_SIZES="1,2,3,4,8,12,16"; DEF_ROCE_DCP=0
    ;;
  dcp4_1m)
    DEF_KV_DTYPE=nvfp4_ds_mla; DEF_DCP=4; DEF_DCP_BACKEND=ag_rs; DEF_NO_DCP_Q_REP=1
    DEF_MAX_MODEL_LEN=1048576; DEF_KV_CACHE_BYTES=8400000000; DEF_MTP_TOKENS=3
    DEF_MAX_NUM_SEQS=16; DEF_MAX_BATCHED_TOKENS=4096
    DEF_CG_SIZES="1,2,3,4,8,12,16,24,32,48,64"; DEF_ROCE_DCP=1
    ;;
  *)
    echo "Unknown MODE='$MODE' (expected speed_256k|speed_256k_mtp3|fp8_131k|dcp2_512k|dcp4_1m)" >&2
    exit 2
    ;;
esac

IMAGE="${IMAGE:-vllm/vllm-openai:glm54}"
PORT="${PORT:-8010}"
MASTER_PORT="${MASTER_PORT:-29500}"
WEIGHTS_DIRNAME="${WEIGHTS_DIRNAME:-GLM-5.4-Int4-Int8Mix}"
WEIGHTS_ROOT="${WEIGHTS_ROOT:-/mnt/bluey-models}"
SERVED_NAME="${SERVED_NAME:-glm-5.4}"
KV_CACHE_BYTES="${KV_CACHE_BYTES:-$DEF_KV_CACHE_BYTES}"
KV_DTYPE="${KV_DTYPE:-$DEF_KV_DTYPE}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$DEF_MAX_MODEL_LEN}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-$DEF_MAX_NUM_SEQS}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-$DEF_MAX_BATCHED_TOKENS}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.91}"
MIN_FREE_GIB="${MIN_FREE_GIB:-100}"
MTP_TOKENS="${MTP_TOKENS:-$DEF_MTP_TOKENS}"
DCP="${DCP:-$DEF_DCP}"
DCP_BACKEND="${DCP_BACKEND:-$DEF_DCP_BACKEND}"
NO_DCP_Q_REP="${NO_DCP_Q_REP:-$DEF_NO_DCP_Q_REP}"
SPLITS="${SPLITS:-8}"
USE_FLASHINFER="${USE_FLASHINFER:-1}"
FI_MIN_TOKENS="${FI_MIN_TOKENS:-16}"
EAGER="${EAGER:-0}"
ROCE_1SHOT="${ROCE_1SHOT:-1}"
ROCE_1SHOT_DCP="${ROCE_1SHOT_DCP:-$DEF_ROCE_DCP}"
ASYNC_SCHED="${ASYNC_SCHED:-1}"
MARLIN_ATOMIC="${MARLIN_ATOMIC:-1}"
CG_SIZES="${CG_SIZES:-$DEF_CG_SIZES}"
CACHE_DIR="${CACHE_DIR:-/var/tmp/glm54-compile-cache-v2}"
KERNEL_CONFIG="${KERNEL_CONFIG:-}"
ENGINE="$(cd "$(dirname "$0")/.." && pwd)"
ROCE_LIB_HOST="${ROCE_LIB_HOST:-$ENGINE/roce_1shot/libroce_1shot_verbs.so}"
[ -f "$ROCE_LIB_HOST" ] || ROCE_LIB_HOST="/var/tmp/glm54_work/roce_1shot/libroce_1shot_verbs.so"
NAME="${NAME:-vllm_glm54}"
FABRIC_IF="${FABRIC_IF:-enp1s0f0np0}"
HEAD_IP="${HEAD_IP:-192.168.192.2}"
case "$RANK" in
  0) HOST_IP="${HOST_IP:-192.168.192.2}"; ;;
  1) HOST_IP="${HOST_IP:-192.168.192.4}"; ;;
  2) HOST_IP="${HOST_IP:-192.168.192.3}"; ;;
  3) HOST_IP="${HOST_IP:-192.168.192.1}"; ;;
  *) echo "rank must be 0-3" >&2; exit 2 ;;
esac
WEIGHTS="$WEIGHTS_ROOT/$WEIGHTS_DIRNAME"
die() { echo "REFUSED: $*" >&2; exit 3; }

(cd "$ENGINE/overlays" && sha256sum --quiet -c "$ENGINE/SHA256SUMS") || die "overlay sha mismatch"
[ -f "$ROCE_LIB_HOST" ] || die "missing $ROCE_LIB_HOST (run engine/roce_1shot/build.sh first)"
docker ps -a --format '{{.Names}}' | grep -qx "$NAME" && die "container $NAME exists"
busy="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
[ -z "$busy" ] || die "GPU busy: $busy"
free_gib=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
[ "$free_gib" -ge "$MIN_FREE_GIB" ] || die "only $free_gib GiB free, need $MIN_FREE_GIB"

SITE=/usr/local/lib/python3.14/dist-packages
MOUNTS=()
while read -r f; do MOUNTS+=(-v "$ENGINE/overlays/$f:$SITE/$f:ro"); done < "$ENGINE/mounts.txt"
MOUNTS+=(-v "$ROCE_LIB_HOST:/opt/flash-syslib/libroce_1shot_verbs.so:ro")

EXTRA=()
[ "$RANK" = 0 ] || EXTRA+=(--headless)
[ "$EAGER" = 1 ] && EXTRA+=(--enforce-eager)
[ "$DCP" -gt 1 ] && EXTRA+=(--decode-context-parallel-size "$DCP")
[ -n "$DCP_BACKEND" ] && EXTRA+=(--dcp-comm-backend "$DCP_BACKEND")
[ "$NO_DCP_Q_REP" = 1 ] && EXTRA+=(--no-dcp-q-replicate)
[ "$ASYNC_SCHED" = 1 ] && EXTRA+=(--async-scheduling)
[ -n "$KERNEL_CONFIG" ] && EXTRA+=(--kernel-config "$KERNEL_CONFIG")
[ "$MTP_TOKENS" -gt 0 ] && EXTRA+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_TOKENS}")
[ "$EAGER" = 0 ] && [ "$CG_SIZES" != "0" ] && EXTRA+=(--compilation-config "{\"cudagraph_capture_sizes\":[$CG_SIZES]}")
mkdir -p "$CACHE_DIR"

echo "Launching MODE=$MODE rank=$RANK ($KV_DTYPE ctx=$MAX_MODEL_LEN kv=$KV_CACHE_BYTES dcp=$DCP mtp=$MTP_TOKENS seqs=$MAX_NUM_SEQS roce_dcp=$ROCE_1SHOT_DCP)"
docker run -d --name "$NAME" --restart no \
  --cap-add IPC_LOCK --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
  --network host --ipc host --shm-size 10gb --gpus all --device /dev/infiniband:/dev/infiniband \
  -v "$WEIGHTS:/models/glm-5.4:ro" -v "$CACHE_DIR:/compile-cache" "${MOUNTS[@]}" \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e VLLM_CACHE_ROOT=/compile-cache/vllm -e TRITON_CACHE_DIR=/compile-cache/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/compile-cache/inductor -e DG_JIT_CACHE_DIR=/compile-cache/deep_gemm \
  -e TORCH_CUDA_ARCH_LIST=12.1a -e FLASHINFER_CUDA_ARCH_LIST=12.1a \
  -e FLASHINFER_NVCC_THREADS=1 -e MAX_JOBS=2 -e VLLM_USE_FLASHINFER_SAMPLER=0 \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256 -e VLLM_MARLIN_USE_ATOMIC_ADD="$MARLIN_ATOMIC" \
  -e VLLM_SM12X_SPARSE_MLA_SPLITS="$SPLITS" \
  -e VLLM_SM12X_USE_FLASHINFER="$USE_FLASHINFER" \
  -e VLLM_SM12X_FI_MIN_TOKENS="$FI_MIN_TOKENS" \
  -e VLLM_ROCE_1SHOT_ALLREDUCE="$ROCE_1SHOT" \
  -e VLLM_ROCE_1SHOT_DCP="$ROCE_1SHOT_DCP" \
  -e VLLM_ROCE_1SHOT_DEV=rocep1s0f0 \
  -e VLLM_ROCE_1SHOT_LIB=/opt/flash-syslib/libroce_1shot_verbs.so \
  -e VLLM_ALLREDUCE_USE_SYMM_MEM=0 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=rocep1s0f0 -e NCCL_IB_GID_INDEX=3 \
  -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_ADDR_RANGE=192.168.192.0/24 \
  -e NCCL_SOCKET_IFNAME=$FABRIC_IF -e GLOO_SOCKET_IFNAME=$FABRIC_IF \
  -e NCCL_MAX_NCHANNELS=4 -e NCCL_MIN_NCHANNELS=4 -e NCCL_CROSS_NIC=0 -e NCCL_IB_MERGE_NICS=0 \
  -e NCCL_CUMEM_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_DEBUG=WARN \
  -e VLLM_HOST_IP="$HOST_IP" \
  --entrypoint vllm "$IMAGE" serve /models/glm-5.4 \
    --served-model-name "$SERVED_NAME" --host 0.0.0.0 --port "$PORT" \
    --language-model-only --disable-custom-all-reduce \
    --attention-backend FLASHMLA_SPARSE --kv-cache-dtype "$KV_DTYPE" --block-size 64 \
    --sparse-indexer-topk-backend per_row \
    --reasoning-parser glm47 --tool-call-parser glm47 --enable-auto-tool-choice \
    --tensor-parallel-size 4 --distributed-executor-backend mp \
    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" --kv-cache-memory-bytes "$KV_CACHE_BYTES" \
    --nnodes 4 --node-rank "$RANK" --master-addr "$HEAD_IP" --master-port "$MASTER_PORT" "${EXTRA[@]}"
sleep 2
docker ps --format '{{.Names}} {{.Status}}' | grep "^$NAME " || { echo "$NAME exited" >&2; docker logs --tail 40 "$NAME" >&2; exit 1; }
