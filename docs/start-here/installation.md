# Installation and Setup Guide

This guide walks through installing REBAR from source, building the native Rust inference engines, verifying your setup, and connecting external harnesses like **Concrete (`dsh-rebar`)** or any OpenAI-compatible client.

## 1. System Requirements

- **OS:** Linux (x86_64 AVX2 recommended; runs on older dual-core CPUs at 24-29 tok/s and modern CPUs at 161-181 tok/s).
- **RAM:** ~150-170 MB for the 350M CQ3 writer; under 1 GB total with all specialist organs active (zero GPU / VRAM required).
- **Tools:** Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and Rust `cargo` (stable toolchain).

## 2. Install in Three Commands

```bash
git clone https://github.com/emiliano-go/rebar.git
cd rebar
make install
```

What `make install` does:
1. Runs `./scripts/bootstrap.sh` to create the `.venv` and sync Python dependencies via `uv`.
2. Compiles `decoder-rs` (`librebar_decoder.so`) and `organ-rs` (`librebar_organ.so`) in `--release` mode with native CPU optimizations.

## 3. Verify Your Environment (`make doctor`)

Run the built-in health check:

```bash
make doctor
```

Expected output:

```text
=== Rebar Doctor ===
[OK  ] Python >= 3.11: 3.12.x
[OK  ] uv: /usr/bin/uv
[OK  ] Rust cargo: /usr/bin/cargo
[OK  ] decoder-rs release: .../decoder-rs/target/release/librebar_decoder.so
[OK  ] organ-rs release: .../organ-rs/target/release/librebar_organ.so
[OK  ] 350M CQ3 writer: 135.3 MiB
[OK  ] Support heads: 8421.4 KiB

Summary: 7/7 checks passed.
```

If any check reports `MISS`, `make doctor` prints the exact command to fix it.

## 4. Model Artifacts & Portable `.rebarpack`

REBAR keeps runtime weights small and quantized:
- **350M Graph-Bound Writer (CQ3):** `models/writer_350m/writer_350m_cq3.rbcq` (135.3 MiB).
- **Trained Support Heads:** `models/support_heads/support_heads.pt` (8.4 MiB; `CodeHead`, `PRMHead`, `SemanticRerankHead`, `RecoveryHead`).

To package everything into a single verifiable archive for deployment on another machine:

```bash
make pack
```

## 5. Start the Local Server

```bash
export REBAR_API_KEY=dev-secret
make serve
```

The server listens on `http://127.0.0.1:8791/v1` by default (override with `HOST` and `PORT`).

## 6. Connect External Harnesses

See [External Harnesses (Concrete, OpenAI SDK, Aider, IDEs)](../setup/external-harnesses.md) for copy-paste configs.

## 7. Running Tests & Speed Benchmarks

```bash
make test        # Python test suite
make test-rust   # Rust unit tests for decoder-rs
make bench-cq3   # Pure-Rust CPU tok/s benchmark
```
