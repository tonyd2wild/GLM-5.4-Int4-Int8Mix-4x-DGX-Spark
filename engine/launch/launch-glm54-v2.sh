#!/usr/bin/env bash
set -euo pipefail
RANK="${1:?usage: launch-glm54-v2.sh <0|1|2|3>}"

IMAGE="${IMAGE:-vllm/vllm-openai:glm54}"
PORT="${PORT:-8010}"
MASTER_PORT="${MASTER_PORT:-29500}"
WEIGHTS_DIRNAME="${WEIGHTS_DIRNAME:-GLM-5.4-Int4-Int8Mix}"
WEIGHTS_ROOT="${WEIGHTS_ROOT:-/mnt/bluey-models}"
SERVED_NAME="${SERVED_NAME:-glm-5.4}"
KV_CACHE_BYTES="${KV_CACHE_BYTES:-8200000000}"
KV_DTYPE="${KV_DTYPE:-fp8_ds_mla}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.91}"
MIN_FREE_GIB="${MIN_FREE_GIB:-110}"
MTP_TOKENS="${MTP_TOKENS:-4}"
DCP="${DCP:-1}"
DCP_BACKEND="${DCP_BACKEND:-}"
NO_DCP_Q_REP="${NO_DCP_Q_REP:-0}"
SPLITS="${SPLITS:-8}"
USE_FLASHINFER="${USE_FLASHINFER:-1}"
FI_MIN_TOKENS="${FI_MIN_TOKENS:-16}"
EAGER="${EAGER:-0}"
ROCE_1SHOT="${ROCE_1SHOT:-1}"
ASYNC_SCHED="${ASYNC_SCHED:-1}"
MARLIN_ATOMIC="${MARLIN_ATOMIC:-1}"
CG_SIZES="${CG_SIZES:-1,2,3,4,5,6,8,10,12,15,16,20,24,25,30,32}"
CACHE_DIR="${CACHE_DIR:-/var/tmp/glm54-compile-cache-v2}"
KERNEL_CONFIG="${KERNEL_CONFIG:-}"
ENGINE="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${NAME:-vllm_glm54}"
FABRIC_IF=enp1s0f0np0
HEAD_IP=192.168.192.2
case "$RANK" in
  0) HOST_IP=192.168.192.2; ;;
  1) HOST_IP=192.168.192.4; ;;
  2) HOST_IP=192.168.192.3; ;;
  3) HOST_IP=192.168.192.1; ;;
  *) echo "rank must be 0-3" >&2; exit 2 ;;
esac
WEIGHTS="$WEIGHTS_ROOT/$WEIGHTS_DIRNAME"
die() { echo "REFUSED: $*" >&2; exit 3; }

(cd "$ENGINE/overlays" && sha256sum --quiet -c "$ENGINE/SHA256SUMS") || die "overlay sha mismatch"
docker ps -a --format '{{.Names}}' | grep -qx "$NAME" && die "container $NAME exists"
busy="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
[ -z "$busy" ] || die "GPU busy: $busy"
free_gib=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
[ "$free_gib" -ge "$MIN_FREE_GIB" ] || die "only $free_gib GiB free, need $MIN_FREE_GIB"

SITE=/usr/local/lib/python3.14/dist-packages
MOUNTS=()
while read -r f; do MOUNTS+=(-v "$ENGINE/overlays/$f:$SITE/$f:ro"); done < "$ENGINE/mounts.txt"
MOUNTS+=(-v "/var/tmp/glm54_work/roce_1shot/libroce_1shot_verbs.so:/opt/flash-syslib/libroce_1shot_verbs.so:ro")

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
