#!/usr/bin/env bash
# Run one TESTPLAN step on ONE Spark, in a throwaway container with the overlays.
#   spark-test.sh import | kernel | topk | shell -- <command>
# Refuses while anything holds the GPU. TINY=<dir> is mounted at /tiny.
set -euo pipefail
ENGINE="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-vllm/vllm-openai:glm54}"
SITE=/usr/local/lib/python3.14/dist-packages
busy="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
[ -z "$busy" ] || { echo "REFUSED: the GPU is in use: $busy" >&2; exit 3; }
docker run --rm -i --entrypoint bash "$IMAGE" -c "cd $SITE && sha256sum --quiet -c -" < "$ENGINE/STOCK_SHA256SUMS"
M=(-v "$ENGINE/tests:/tests:ro")
while read -r f; do M+=(-v "$ENGINE/overlays/$f:$SITE/$f:ro"); done < "$ENGINE/mounts.txt"
[ -z "${TINY:-}" ] || M+=(-v "$TINY:/tiny:ro")
case "${1:?step}" in
  import) CMD=(python3 -c '
import torch, vllm, triton
from vllm.platforms import current_platform as p
from vllm.utils.deep_gemm import is_deep_gemm_supported
import vllm.models.glm_loop.nvidia.model, vllm.models.glm_loop.nvidia.mtp as m
from vllm.v1.attention.ops.sm12x_sparse_mla import flash_mla_with_kvcache_sm12x
print(torch.__version__, torch.version.cuda, triton.__version__, p.get_device_capability())
assert p.is_device_capability_family(120) and torch.cuda.is_available()
assert m.GlmLoopMTP.packed_modules_mapping
print("deep_gemm", is_deep_gemm_supported()); assert is_deep_gemm_supported()
print("IMPORT OK")') ;;
  kernel) CMD=(python3 /tests/test_sm12x_kernel.py) ;;
  topk) CMD=(python3 /tests/test_topk_gpu.py) ;;
  shell) shift; [ "${1:-}" = -- ] && shift; CMD=("$@") ;;
  *) echo "unknown step $1" >&2; exit 2 ;;
esac
exec docker run --rm --gpus all --network none --ipc host "${M[@]}" -e NVIDIA_DISABLE_REQUIRE="${NVIDIA_DISABLE_REQUIRE:-0}" -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e TORCH_CUDA_ARCH_LIST=12.1a -e PYTHONDONTWRITEBYTECODE=1 --entrypoint "${CMD[0]}" "$IMAGE" "${CMD[@]:1}"
