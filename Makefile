# Run from the repository root on the GPU host. Training requires plans and data.
.DEFAULT_GOAL := help
.NOTPARALLEL:
.PHONY: venv download-c4
.PHONY: help ddp ddp-bench ddp-fast ddp-matched diloco sdp c50 clean clean-preview clean-tensorboard clean-logs
.PHONY: clean-all clean-all-preview
.PHONY: diloco-fast sdp-fast c50-fast diloco-bench sdp-bench c50-bench

WORKSPACE ?= /workspace
STUDY ?= screening-60m-seed7
OSP_ENV := $(WORKSPACE)/osp-env
OSP_PYTHON := $(OSP_ENV)/bin/python
PYTHON ?= $(if $(wildcard $(OSP_PYTHON)),$(OSP_PYTHON),python3)
UV ?= uv
BASE_PYTHON ?= $(if $(wildcard /venv/main/bin/python),/venv/main/bin/python,3.12)
C4_ROOT ?= $(WORKSPACE)/osp-data/c4-full
TOKENIZER_THREADS ?= 4
SHARD_WORKERS ?= auto

help:
	@printf '%s\n' \
	  'Study: $(STUDY)    Workspace: $(WORKSPACE)' \
	  'make stress-plan / stress-preview / stress-check / stress-test   Offline four-GPU study setup' \
	  'make stress-prepare   Start study clock and prepare bounded cache separately from full C4' \
	  'Study stages          stress-a, stress-b, stress-c, stress-select, stress-d, stress-holdout-select' \
	  '                      stress-holdout, stress-analyze, stress-export, stress-status' \
	  'Offline results       stress-proof-a, stress-report-b, stress-report-c, stress-verify-b, stress-verify-c' \
	  'Confirmation reports  stress-report-d, stress-report-d-holdout and matching stress-verify targets' \
	  'Extension             stress-e-preview, stress-e-plan, stress-e-prepare, stress-e-run E_SLOT=E-150M-01' \
	  '                      stress-report-e and stress-verify-e E_SCALE=150M or 400M, stress-e-verify' \
	  'GPU stages require STRESS_EXECUTE=1. See osp_gpu/STRESS.md for gates and budgets.' \
	  'make venv            Create or repair the Python 3.12 Blackwell environment' \
	  'make download-c4     Set up the environment and download or resume full English C4' \
	  'C4 options           C4_ROOT, SHARD_WORKERS, TOKENIZER_THREADS (per worker)' \
	  'make ddp             Tuned DDP for C4 (also make ddp-fast)' \
	  'make ddp-matched     Original matched DDP baseline (r.json)' \
	  'make ddp-bench       Eight DDP steps, including initial and final evaluation' \
	  'DDP_HARDWARE=auto    Detect two RTX 5090s (60M/150M) or four (150M/400M)' \
	  'DDP options          DDP_MICROBATCH, DDP_EVAL_BATCH, DDP_COMPILE, DDP_FUSED_CE, DDP_MONITOR' \
	  'make diloco          Pure DiLoCo, H=50 (d50.json)' \
	  'make sdp             Synchronous SDP (o.json)' \
	  'make c50             DiLoCo + SDP, H=50 (c50.json)' \
	  'make diloco-fast, sdp-fast, c50-fast     Two RTX 5090s, or four for 150M/400M C50' \
	  'make diloco-bench, sdp-bench, c50-bench   One local interval or eight SDP steps' \
	  'Tuned options        LM_MICROBATCH, LM_EVAL_BATCH, LM_MONITOR, LM_PREVIEW' \
	  'make tensorboard     Serve study events on localhost (TB_PORT, TB_LOGDIR)' \
	  'make clean-preview   List logs eligible for archiving' \
	  'make clean           Archive TensorBoard events and session logs' \
	  'make clean-tensorboard  Archive only TensorBoard events' \
	  'make clean-logs      Archive only session logs' \
	  'make clean-all-preview  List run and TensorBoard folders across ALL studies' \
	  'make clean-all       Archive ALL studies, checkpoints and TensorBoard comparisons' \
	  'Use STUDY=<plan-directory-name> to switch studies. Preview a launch with make -n ddp.'

# An existing uv environment may still be empty. Never recreate it in place.
# Allow pinned versions missing from the CUDA index to resolve from PyPI.
venv:
	@if [ ! -e "$(OSP_ENV)" ] && [ ! -L "$(OSP_ENV)" ]; then \
	  "$(UV)" venv --python "$(BASE_PYTHON)" "$(OSP_ENV)"; \
	elif [ ! -f "$(OSP_ENV)/pyvenv.cfg" ] || [ ! -x "$(OSP_PYTHON)" ]; then \
	  echo "Invalid environment at $(OSP_ENV). Refusing to overwrite it." >&2; exit 1; \
	fi
	@"$(OSP_PYTHON)" -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 12) else "Expected a Python 3.12 virtual environment")'
	"$(UV)" pip install --python "$(OSP_PYTHON)" --index-strategy unsafe-first-match -r osp_gpu/requirements.blackwell.lock
	"$(UV)" pip check --python "$(OSP_PYTHON)"
	@"$(OSP_PYTHON)" -c 'import torch, numpy, sentencepiece; print("PyTorch", torch.__version__)'

download-c4: venv
	"$(OSP_PYTHON)" -m osp_gpu.scripts.prepare_full_c4 \
	  --data-root "$(C4_ROOT)" --tokenizer-threads "$(TOKENIZER_THREADS)" --shard-workers "$(SHARD_WORKERS)"

# Keep DDP overrides out of the matched plans and all other recipes.
# The GPU host can keep a separate optimized checkout for checkpoint compatibility.
DDP_DIR ?= $(if $(wildcard osp_gpu/fused_ce.py),.,$(WORKSPACE)/osp-ddp-ce)
ddp-bench: ddp_action = bench
ddp_action = run
ddp_options = $(if $(DDP_MICROBATCH),--microbatch "$(DDP_MICROBATCH)") \
              $(if $(DDP_EVAL_BATCH),--eval-batch "$(DDP_EVAL_BATCH)") \
              $(if $(DDP_COMPILE),--compile "$(DDP_COMPILE)") \
              $(if $(DDP_FUSED_CE),--fused-ce "$(DDP_FUSED_CE)") \
              $(if $(DDP_HARDWARE),--hardware "$(DDP_HARDWARE)") \
              $(if $(DDP_MONITOR),--ddp-monitor "$(DDP_MONITOR)") \
              $(if $(filter 1,$(DDP_PREVIEW)),--preview)

ddp ddp-fast ddp-bench:
	cd "$(DDP_DIR)" && "$(PYTHON)" -m osp_gpu.scripts.ddp $(ddp_action) --preset \
	  --config "$(WORKSPACE)/osp-plans/$(STUDY)/r.json" \
	  --experiment-dir "$(WORKSPACE)/osp-runs/$(STUDY)" \
	  --tensorboard-dir "$(WORKSPACE)/osp-tensorboard" $(strip $(ddp_options))

ddp-matched: plan = r
diloco: plan = d50
sdp:    plan = o
c50:    plan = c50
ddp-matched diloco sdp c50:
	"$(PYTHON)" -m osp_gpu run \
	  --config "$(WORKSPACE)/osp-plans/$(STUDY)/$(plan).json" \
	  --experiment-dir "$(WORKSPACE)/osp-runs/$(STUDY)" \
	  --tensorboard --tensorboard-dir "$(WORKSPACE)/osp-tensorboard"

# Keep the original matched commands and their outputs separate from tuning.
diloco-fast diloco-bench: plan = d50
sdp-fast sdp-bench: plan = o
c50-fast c50-bench: plan = c50
diloco-fast sdp-fast c50-fast diloco-bench sdp-bench c50-bench:
	"$(PYTHON)" -m osp_gpu.scripts.methods $(if $(filter %-bench,$@),bench,run) \
	  --config "$(WORKSPACE)/osp-plans/$(STUDY)/$(plan).json" \
	  --experiment-dir "$(WORKSPACE)/osp-runs/$(STUDY)" \
	  --tensorboard-dir "$(WORKSPACE)/osp-tensorboard" \
	  $(if $(LM_MICROBATCH),--microbatch "$(LM_MICROBATCH)") $(if $(LM_EVAL_BATCH),--eval-batch "$(LM_EVAL_BATCH)") \
	  $(if $(LM_MONITOR),--monitor "$(LM_MONITOR)") $(if $(filter 1,$(LM_PREVIEW)),--preview)

clean-preview:     options = --preview
clean-tensorboard: options = --only events
clean-logs:        options = --only sessions
clean clean-preview clean-tensorboard clean-logs:
	@"$(PYTHON)" osp_gpu/scripts/archive_logs.py \
	  --workspace "$(WORKSPACE)" --study "$(STUDY)" $(options)

clean-all-preview: options = --preview
clean-all clean-all-preview:
	@"$(PYTHON)" osp_gpu/scripts/archive_logs.py --workspace "$(WORKSPACE)" --all $(options)

# Separate from the historical pilots and the full-C4 unpacker. No target
# implicitly schedules an earlier GPU stage. The study also locks across makes.
STRESS_ROOT ?= $(CURDIR)/.stress

TB_LOGDIR ?= $(STRESS_ROOT)/tensorboard
TB_PORT ?= 16006
.PHONY: tensorboard
tensorboard:
	"$(PYTHON)" -m tensorboard.main --logdir "$(TB_LOGDIR)" --host 127.0.0.1 --port "$(TB_PORT)"

stress_commands := plan preview check status prepare a b-calibrate b c-calibrate c select \
                   d-150 d-400 d holdout-select holdout analyze export
stress_targets := $(addprefix stress-,$(stress_commands))
.PHONY: $(stress_targets) stress-test
$(stress_targets):
	"$(PYTHON)" -m osp_gpu.stress $(patsubst stress-%,%,$@) --root "$(STRESS_ROOT)" \
	  --full-c4 "$(C4_ROOT)" --threads "$(TOKENIZER_THREADS)" $(if $(filter 1,$(STRESS_EXECUTE)),--execute)

stress-test:
	"$(PYTHON)" -m unittest osp_gpu.tests.test_stress

# Offline regeneration from the published screening trees. Training is never launched here.
REPORT_PYTHON ?= $(PYTHON)
.PHONY: stress-report-b stress-report-c stress-verify-b stress-verify-c stress-proof-a
stress-proof-a:
	"$(PYTHON)" -m osp_gpu.scripts.stage_a_evidence --root "$(STRESS_ROOT)" --destination osp_gpu/reports/stress_a
stress-report-b stress-verify-b:
	"$(REPORT_PYTHON)" -m osp_gpu.scripts.stress_report --stage B --directory osp_gpu/reports/stress_b_150m $(if $(filter stress-verify-b,$@),--verify)
stress-report-c stress-verify-c:
	"$(REPORT_PYTHON)" -m osp_gpu.scripts.stress_report --stage C --directory osp_gpu/reports/stress_c_400m $(if $(filter stress-verify-c,$@),--verify)

# Stage D reporting only. Holdout evaluation is a separate once-only operation.
D_REPORT_DIR ?= osp_gpu/reports/stress_d
.PHONY: stress-report-d stress-verify-d stress-report-d-holdout stress-verify-d-holdout
stress-report-d stress-verify-d stress-report-d-holdout stress-verify-d-holdout:
	"$(REPORT_PYTHON)" -m osp_gpu.scripts.confirmation_report --directory "$(D_REPORT_DIR)" \
	  --stage $(if $(findstring holdout,$@),D-holdout,D) $(if $(findstring verify,$@),--verify)

# Independent 18-hour Stage E allocation. Metadata preview and tests need no GPU.
E_ROOT ?= $(CURDIR)/.stress-e
E_REPORT_DIR ?= osp_gpu/reports/stress_e
E_SCALE ?= 150M
.PHONY: stress-e-preview stress-e-plan stress-e-prepare stress-e-run stress-e-verify stress-e-test stress-report-e stress-verify-e
stress-e-preview stress-e-plan stress-e-prepare stress-e-run stress-e-verify:
	"$(PYTHON)" -m osp_gpu.extended.runner $(patsubst stress-e-%,%,$@) \
	  --root "$(E_ROOT)" --previous "$(STRESS_ROOT)" --full "$(C4_ROOT)" --destination "$(E_REPORT_DIR)" \
	  $(if $(E_SLOT),--slot "$(E_SLOT)") $(if $(filter 1,$(STRESS_EXECUTE)),--execute)
stress-e-test:
	"$(PYTHON)" -m unittest osp_gpu.extended.test_runner osp_gpu.extended.test_analysis
	"$(REPORT_PYTHON)" -m unittest osp_gpu.extended.test_plots
stress-report-e stress-verify-e:
	"$(REPORT_PYTHON)" -m osp_gpu.extended.report --scale "$(E_SCALE)" --directory "$(E_REPORT_DIR)" \
	  $(if $(filter stress-verify-e,$@),--verify)
