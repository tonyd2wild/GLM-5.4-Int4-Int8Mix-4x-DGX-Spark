#!/usr/bin/env bash
set -euo pipefail
# Build libroce_1shot_verbs.so inside the stock arm64 vllm/vllm-openai:glm54 container.
IMAGE="${IMAGE:-vllm/vllm-openai:glm54}"
DIR="$(cd "$(dirname "$0")" && pwd)"
echo "Building libroce_1shot_verbs.so in $DIR using $IMAGE..."
docker run --rm -v "$DIR:/src" --entrypoint bash "$IMAGE" -c "
  set -e
  cd /src
  g++ -O3 -shared -fPIC -std=c++17 roce_1shot_verbs.cpp -o libroce_1shot_verbs.so -libverbs -lpthread
  ls -lh libroce_1shot_verbs.so
  nm -D --defined-only libroce_1shot_verbs.so | grep roce_ar_
"
echo "Done: $DIR/libroce_1shot_verbs.so"
