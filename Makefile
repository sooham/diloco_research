# Run from the repository root on the GPU host. Plans and data must already exist.
.DEFAULT_GOAL := help
.NOTPARALLEL:
.PHONY: help ddp ddp-bench ddp-fast diloco sdp c50 clean clean-preview clean-tensorboard clean-logs
.PHONY: clean-all clean-all-preview

WORKSPACE ?= /workspace
STUDY ?= screening-60m-seed7
PYTHON ?= $(if $(wildcard $(WORKSPACE)/osp-env/bin/python),$(WORKSPACE)/osp-env/bin/python,python3)

help:
	@printf '%s\n' \
	  'Study: $(STUDY)    Workspace: $(WORKSPACE)' \
	  'make ddp             DDP baseline (r.json)' \
	  'make ddp-fast        Optimized DDP preset for the 60M C4 model' \
	  'make ddp-bench       Eight DDP steps, including initial and final evaluation' \
	  'DDP options          DDP_MICROBATCH=8 DDP_EVAL_BATCH=1 DDP_COMPILE=1' \
	  'make diloco          Pure DiLoCo, H=50 (d50.json)' \
	  'make sdp             Synchronous SDP (o.json)' \
	  'make c50             DiLoCo + SDP, H=50 (c50.json)' \
	  'make clean-preview   List logs eligible for archiving' \
	  'make clean           Archive TensorBoard events and session logs' \
	  'make clean-tensorboard  Archive only TensorBoard events' \
	  'make clean-logs      Archive only session logs' \
	  'make clean-all-preview  List run and TensorBoard folders across ALL studies' \
	  'make clean-all       Archive ALL studies, checkpoints and TensorBoard comparisons' \
	  'Use STUDY=<plan-directory-name> to switch studies. Preview a launch with make -n ddp.'

# Keep DDP overrides out of the matched plans and all other recipes.
# The GPU host can keep a separate optimized checkout for checkpoint compatibility.
DDP_DIR ?= $(if $(wildcard osp_gpu/scripts/ddp.py),.,$(WORKSPACE)/osp-ddp)
ddp-fast: DDP_MICROBATCH ?= 32
ddp-fast: DDP_EVAL_BATCH ?= 4
ddp-fast: DDP_COMPILE ?= 1
ddp-bench: ddp_action = bench
ddp_action = run
ddp_options = $(if $(DDP_MICROBATCH),--microbatch "$(DDP_MICROBATCH)") \
              $(if $(DDP_EVAL_BATCH),--eval-batch "$(DDP_EVAL_BATCH)") \
              $(if $(DDP_COMPILE),--compile "$(DDP_COMPILE)") \
              $(if $(DDP_FUSED_CE),--fused-ce "$(DDP_FUSED_CE)") \
              $(if $(filter 1,$(DDP_PREVIEW)),--preview)
ddp: plan = r
ifeq ($(strip $(ddp_options)),)
matched_ddp := ddp
else
tuned_ddp := ddp
endif

$(tuned_ddp) ddp-fast ddp-bench:
	cd "$(DDP_DIR)" && "$(PYTHON)" -m osp_gpu.scripts.ddp $(ddp_action) \
	  --config "$(WORKSPACE)/osp-plans/$(STUDY)/r.json" \
	  --experiment-dir "$(WORKSPACE)/osp-runs/$(STUDY)" \
	  --tensorboard-dir "$(WORKSPACE)/osp-tensorboard" $(strip $(ddp_options))

diloco: plan = d50
sdp:    plan = o
c50:    plan = c50
$(matched_ddp) diloco sdp c50:
	"$(PYTHON)" -m osp_gpu run \
	  --config "$(WORKSPACE)/osp-plans/$(STUDY)/$(plan).json" \
	  --experiment-dir "$(WORKSPACE)/osp-runs/$(STUDY)" \
	  --tensorboard --tensorboard-dir "$(WORKSPACE)/osp-tensorboard"

clean-preview:     options = --preview
clean-tensorboard: options = --only events
clean-logs:        options = --only sessions
clean clean-preview clean-tensorboard clean-logs:
	@"$(PYTHON)" osp_gpu/scripts/archive_logs.py \
	  --workspace "$(WORKSPACE)" --study "$(STUDY)" $(options)

clean-all-preview: options = --preview
clean-all clean-all-preview:
	@"$(PYTHON)" osp_gpu/scripts/archive_logs.py --workspace "$(WORKSPACE)" --all $(options)
