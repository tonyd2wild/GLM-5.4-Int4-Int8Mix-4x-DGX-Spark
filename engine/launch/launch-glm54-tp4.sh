#!/usr/bin/env bash
# GLM-5.4 Int4-Int8Mix on 4x DGX Spark, TP4 over RoCE, stock arm64 image plus
# bind-mounted overlays. UNTESTED ON HARDWARE: follow ../TESTPLAN.md first.
#
#   ./launch-glm54-tp4.sh <rank 0-3>     start ranks 1, 2, 3, then 0
#
# Modelled on repo53/launch/launch-glm53big-dcp4-nvfp4.sh (credits there:
# ajclark, CosmicRaisins, jasl, B12X). Refuses to start while anything else
# holds the GPU or the port, and never stops or removes a container.
set -euo pipefail
RANK="${1:?usage: launch-glm54-tp4.sh <0|1|2|3>}"

############################ SET THESE ########################################
IMAGE="${IMAGE:-vllm/vllm-openai:glm54}"        # expect the arm64 build in evidence
PORT="${PORT:-__SET_API_PORT__}"
MASTER_PORT="${MASTER_PORT:-__SET_MASTER_PORT__}"
WEIGHTS_DIRNAME="${WEIGHTS_DIRNAME:-GLM-5.4-Int4-Int8Mix}"
# /var/tmp/models on Bluey, which holds the quant; its NFS mount point elsewhere
WEIGHTS_ROOT="${WEIGHTS_ROOT:-__SET_WEIGHTS_ROOT__}"
SERVED_NAME="${SERVED_NAME:-glm-5.4}"
# kv_budget.py: 65536 tokens, no MTP -> 3660435292; 131072 + MTP -> 7407880765
KV_CACHE_BYTES="${KV_CACHE_BYTES:-3700000000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-2048}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.91}"
MIN_FREE_GIB="${MIN_FREE_GIB:-112}"             # MemAvailable required before start
MTP_TOKENS="${MTP_TOKENS:-0}"                   # 0 = off (first boot), then 1
DCP="${DCP:-1}"                                 # decode context parallel size (1, 2, or 4)
SPLITS="${SPLITS:-1}"                           # VLLM_SM12X_SPARSE_MLA_SPLITS
EAGER="${EAGER:-1}"                             # 1 = no CUDA graphs (first boot)
CACHE_DIR="${CACHE_DIR:-/var/tmp/glm54-compile-cache}"
###############################################################################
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

for v in PORT MASTER_PORT; do [[ "${!v}" =~ ^[0-9]+$ ]] || die "set $v (now ${!v})"; done
grep -q '"quantization_config"' "$WEIGHTS/config.json" 2>/dev/null || die "no config.json with quantization_config in $WEIGHTS"
ip -o -4 addr show "$FABRIC_IF" | grep -q "$HOST_IP/" || die "$FABRIC_IF does not hold $HOST_IP; wrong rank?"
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image $IMAGE missing"
(cd "$ENGINE/overlays" && sha256sum --quiet -c "$ENGINE/SHA256SUMS") || die "overlay files differ from SHA256SUMS"
docker ps -a --format '{{.Names}}' | grep -qx "$NAME" && die "container $NAME exists; remove it yourself"
busy="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)" || die "nvidia-smi failed"
[ -z "$busy" ] || die "the GPU is in use: $busy"
ss -ltnH "( sport = :$PORT or sport = :$MASTER_PORT )" | grep -q . && die "port $PORT or $MASTER_PORT is taken"
free_gib=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
[ "$free_gib" -ge "$MIN_FREE_GIB" ] || die "only $free_gib GiB available, need $MIN_FREE_GIB"

SITE=/usr/local/lib/python3.14/dist-packages
# The overlays patch one exact build: check the stock files before covering them.
docker run --rm -i --entrypoint bash "$IMAGE" -c "cd $SITE && sha256sum --quiet -c -" < "$ENGINE/STOCK_SHA256SUMS" \
  || die "this image is not the build the overlays were made for"
MOUNTS=()
while read -r f; do MOUNTS+=(-v "$ENGINE/overlays/$f:$SITE/$f:ro"); done < "$ENGINE/mounts.txt"
EXTRA=()
[ "$RANK" = 0 ] || EXTRA+=(--headless)
[ "$EAGER" = 1 ] && EXTRA+=(--enforce-eager)
[ "$DCP" -gt 1 ] && EXTRA+=(--decode-context-parallel-size "$DCP")
[ "$MTP_TOKENS" -gt 0 ] && EXTRA+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_TOKENS}")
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
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256 -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \
  -e VLLM_SM12X_SPARSE_MLA_SPLITS="$SPLITS" \
  -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=rocep1s0f0 -e NCCL_IB_GID_INDEX=3 \
  -e NCCL_SOCKET_IFNAME=$FABRIC_IF -e GLOO_SOCKET_IFNAME=$FABRIC_IF \
  -e NCCL_MAX_NCHANNELS=4 -e NCCL_MIN_NCHANNELS=4 -e NCCL_CROSS_NIC=1 \
  -e NCCL_CUMEM_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_DEBUG=WARN \
  -e VLLM_HOST_IP="$HOST_IP" \
  --entrypoint vllm "$IMAGE" serve /models/glm-5.4 \
    --served-model-name "$SERVED_NAME" --host 0.0.0.0 --port "$PORT" \
    --language-model-only \
    --attention-backend FLASHMLA_SPARSE --kv-cache-dtype fp8_ds_mla --block-size 64 \
    --sparse-indexer-topk-backend per_row \
    --reasoning-parser glm47 --tool-call-parser glm47 --enable-auto-tool-choice \
    --tensor-parallel-size 4 --distributed-executor-backend mp \
    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" --kv-cache-memory-bytes "$KV_CACHE_BYTES" \
    --nnodes 4 --node-rank "$RANK" --master-addr "$HEAD_IP" --master-port "$MASTER_PORT" "${EXTRA[@]}"
sleep 3
docker ps --format '{{.Names}} {{.Status}}' | grep "^$NAME " || { echo "$NAME exited; docker logs $NAME" >&2; exit 1; }
