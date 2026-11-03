#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in A|B|C) ;; *) echo 'Usage: launch.sh A|B|C' >&2; exit 2 ;; esac
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -m osp_gpu.pilot launch --stage "$1"
