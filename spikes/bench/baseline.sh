#!/bin/sh
# Measure this Mac on its own. Pass model names to override the defaults.
# Models must already be downloaded: the measurement runs offline.
cd "$(dirname "$0")" || exit 1
[ $# -gt 0 ] || set -- mlx-community/Qwen3.5-9B-MLX-4bit mlx-community/gpt-oss-20b-MXFP4-Q4
status=0
for model in "$@"; do
    .venv/bin/python bench.py --label "${model##*/}" -- .venv/bin/mlx_lm.server --model "$model" || status=1
done
exit $status
