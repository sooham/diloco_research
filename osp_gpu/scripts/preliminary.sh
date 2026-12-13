#!/usr/bin/env bash
# Server-only helper. Each training invocation consumes a separate bounded ledger.
set -euo pipefail
if [[ "$(uname -s)" != Linux ]] || ! command -v nvidia-smi >/dev/null; then
    echo 'Run this script on the Linux GPU server, never on the Mac.' >&2
    exit 1
fi
cd "$(dirname "$0")/../.."
osp_python=/workspace/osp-env/bin/python
osp_output=${OSP_RUN_ROOT:-/workspace/osp-runs}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
case "${1:-}" in
    setup)
        uv venv /workspace/osp-env --python /venv/main/bin/python
        uv pip install --python "$osp_python" -r osp_gpu/requirements.blackwell.lock
        ;;
    test)
        OSP_RUN_MODEL_TESTS=1 OSP_RUN_CUDA_TESTS=1 "$osp_python" -m unittest discover -s osp_gpu/tests -v
        ;;
    prepare)
        "$osp_python" -m osp_gpu prepare-data --config osp_gpu/configs/preliminary_r_c4.json
        ;;
    r|d50|o|c50)
        osp_arm=$1
        if [[ "$osp_arm" == d50 || "$osp_arm" == c50 ]]; then
            osp_previous=r
            [[ "$osp_arm" == c50 ]] && osp_previous=d50
            "$osp_python" - "$osp_output/$osp_previous/report.json" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.is_file() or json.loads(path.read_text()).get('status') != 'complete':
    raise SystemExit('The preceding arm must complete and be reviewed before continuing.')
PY
        fi
        "$osp_python" -m osp_gpu run --config "osp_gpu/configs/preliminary_${osp_arm}_c4.json" --output "$osp_output/$osp_arm"
        ;;
    *) echo 'Usage: bash osp_gpu/scripts/preliminary.sh {setup|test|prepare|r|d50|o|c50}' >&2; exit 2 ;;
esac
