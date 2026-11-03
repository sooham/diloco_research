#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
archive="${1:-phase6-artifacts.tar.gz}"
test ! -e "$archive"
test -d .phase6
tar -czf "$archive" osp_gpu osp_training osp_diloco tests_gpu research/phase6 .phase4/data .phase6 AGENTS.md PROJECT_PHASES.md EXPERIMENT_BACKLOG.md
tar -tzf "$archive" >/dev/null
echo "Collected $archive; terminate the rental separately and verify billing stopped."
