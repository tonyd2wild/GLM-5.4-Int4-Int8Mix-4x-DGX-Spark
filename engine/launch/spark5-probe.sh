#!/usr/bin/env bash
# spark5-probe.sh <log name> <command...>: tests/ + overlays, ~/glm54/out writable, tiny/ at /tiny
set -uo pipefail
cd "$HOME/glm54"; mkdir -p out; L=$1; shift
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU in use" >&2; exit 3; }
SITE=/usr/local/lib/python3.14/dist-packages; M=()
while read -r f; do M+=(-v "$PWD/engine/overlays/$f:$SITE/$f:ro"); done < engine/mounts.txt
docker run --rm --name glm54-probe --gpus all --network none --ipc host "${M[@]}" -v "$PWD/engine/tests:/tests:ro" -v "$PWD/tiny:/tiny:ro" -v "$PWD/out:/out" -v "$PWD/out/cache:/root/.cache" \
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e TORCH_CUDA_ARCH_LIST=12.1a -e PYTHONDONTWRITEBYTECODE=1 ${ENVS:-} --entrypoint "$1" vllm/vllm-openai:glm54 "${@:2}" > "out/$L.log" 2>&1
echo "exit $?"; grep -aE "PROBE|rel hidden|HOOKS|Error|error:" "out/$L.log" | cut -c1-900 | tail -${TAIL:-70}
