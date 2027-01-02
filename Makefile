.PHONY: help install doctor build-rust test test-rust serve pack bench-cq3

PYTHON ?= uv run python
PYTEST ?= uv run pytest
HOST ?= 127.0.0.1
PORT ?= 8791

help: ## Show available Rebar development and runtime targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Bootstrap Python env, dependencies, and native Rust crates
	./scripts/bootstrap.sh
	$(MAKE) build-rust

doctor: ## Check local environment, Rust binaries, model weights, and API readiness
	$(PYTHON) scripts/rebar_doctor.py

build-rust: ## Build release native crates (decoder-rs and organ-rs)
	cargo build --release --manifest-path decoder-rs/Cargo.toml
	cargo build --release --manifest-path organ-rs/Cargo.toml

test: ## Run Python test suite
	$(PYTEST) -q

test-rust: ## Run Rust unit tests for decoder-rs
	cargo test --release --manifest-path decoder-rs/Cargo.toml

serve: ## Start the local Rebar OpenAI-compatible API server
	REBAR_API_KEY=$${REBAR_API_KEY:-dev-secret} $(PYTHON) tool_system/rebar_api.py --host $(HOST) --port $(PORT)

pack: ## Build a portable .rebarpack bundle
	$(PYTHON) scripts/build_rebarpack.py

bench-cq3: ## Benchmark pure-Rust CPU tok/s on decoder-rs
	cargo test --release --manifest-path decoder-rs/Cargo.toml -- --nocapture bench
