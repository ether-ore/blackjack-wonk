# Makefile — handy local commands for macOS dev
# Usage examples:
#   make config ARGS="--interactive"
#   make config ARGS="--from choices.json --out data/manifests/generated/"
#   make sim-lite MANIFEST=data/manifests/generated/manifest_*.json ROUNDS=50000
#   make ci-validate

SHELL := /bin/bash

# Python & Node toolchain (customize if you use pyenv/nvm)
PYTHON ?= python3
NPM    ?= npm

# Paths
CONF_DIR := src/python/configurator
LITE_DIR := src/typescript/simulator_lite
MANI_DIR := data/manifests/generated

# Default parameters
ROUNDS   ?= 50000
MANIFEST ?=

.PHONY: help
help:
	@echo "Targets:"
	@echo "  make bjw ARGS='...'         - BJW CLI dashboard (status, rules, manifests, results, compat)"
	@echo "  make config ARGS='...'      - Run configurator CLI (your configurator.py)"
	@echo "  make sim-lite MANIFEST=...  - Run lite simulator on a manifest (ROUNDS=$(ROUNDS))"
	@echo "  make ci-validate            - Validate authoring/manifests (schema & quick checks)"
	@echo "  make verify-docs            - Gate docs against code and experiment prose against its JSON"
	@echo "  make build-lite             - Build TS -> JS for lite simulator"

.PHONY: bjw
bjw:
	@PYTHONPATH=src/python $(PYTHON) -m bjw $(ARGS)

.PHONY: frontend
frontend:
	@cd apps/BJWFrontend && ./make-app.sh && open BJWFrontend.app

.PHONY: config
config:
	@PYTHONPATH=src/python $(PYTHON) -m configurator.configurator $(ARGS)

.PHONY: build-lite
build-lite:
	@cd $(LITE_DIR) && $(NPM) install && $(NPM) run build

.PHONY: sim-lite
sim-lite: build-lite
	@if [ -z "$(MANIFEST)" ]; then echo "ERROR: Provide MANIFEST=path/to/manifest.json"; exit 1; fi
	@cd $(LITE_DIR) && node dist/index.js --manifest "../../$(MANIFEST)" --rounds $(ROUNDS)

.PHONY: verify-docs
verify-docs:
	@echo "== Handoff docs vs code (flags, paths, validator codes) =="
	@$(PYTHON) scripts/docs/verify_handoff_docs.py
	@echo ""
	@echo "== Experiment prose vs committed JSON, and repo vs published archive =="
	@$(PYTHON) scripts/docs/verify_experiment_docs.py

.PHONY: ci-validate
ci-validate:
	@echo "== CI validate authoring and manifests =="
	@PYTHONPATH=src/python $(PYTHON) -m configurator.configurator --ci-validate
	@# Basic JSON lint for all locally generated manifests (dir is gitignored and may be absent).
	@# Paths are fed via stdin: xargs -I{} cannot assemble commands from these long filenames.
	@if [ -d $(MANI_DIR) ]; then \
	  find $(MANI_DIR) -name 'manifest_*.json' -maxdepth 1 -print0 | \
	  $(PYTHON) -c 'import json,sys; paths=[p for p in sys.stdin.buffer.read().split(b"\x00") if p]; [json.load(open(p)) for p in paths]; print("OK   %d manifests parsed" % len(paths))'; \
	fi