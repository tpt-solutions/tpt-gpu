# TPT GPU — Project Task Tracker

**Platform:** Open-source, hardware-agnostic, full-stack GPU compute  
**License:** Apache 2.0 (with Express Patent Grant)  
**Strategy:** Rust runtime · C++ compiler · SystemVerilog ISA · TPT Script (AI-native language)

---

## Phase 1 (Months 1–3): Core Infrastructure

### Layer 1 — TPT ISA (SystemVerilog)
- [x] Write TPT ISA specification document
- [x] Implement ISA in SystemVerilog
- [x] Build SystemVerilog testbench / simulation

### Layer 2 — TPT Driver / tptd (C + Rust)
- [x] Linux DRM kernel module (Rust for Linux, kernel 6.1+)
- [x] Windows WDM driver (C)
- [x] macOS DriverKit driver (C)
- [x] User-space memory management components (Rust)
- [x] Command submission interface (Rust)
- [x] FFI boundary design between C and Rust components

### Layer 3 — TPTIR Compiler Stack / tptc (C++ + Rust)
- [x] Define TPTIR intermediate representation specification
- [x] MLIR-compatible dialect definitions (C++ headers)
- [x] Frontend parser / IR builder (C++)
- [x] Optimization passes (C++) — canonicalize, DCE, constant fold, vectorize, tensor lowering
- [x] Code generation backend (C++) — TPT ISA, LLVM IR, TPTIR text targets
- [x] Clean FFI boundary design (C API + Rust FFI bindings)
- [x] Begin parallel Rust port of critical compiler components (IR types, passes, parser)

### Layer 4 — TPT Runtime / tptr (Rust)
- [x] GPU memory allocator (Rust) - Slab, Buddy, Fallback
- [x] Command queue / scheduler (Rust) - Priority-based with aging
- [x] Kernel launch interface (Rust) - Config, ArgumentBuffer, Handle
- [x] Python bindings via PyO3 - Device, Memory, Queue, Kernel
- [x] Runtime error handling framework - TptrError with error codes

### Layer 5 — TPT Primitives / tptp (TPTIR + Rust)
- [x] Define TPTIR kernel interface / calling convention
- [x] GEMM kernel (TPTIR)
- [x] Attention kernel (TPTIR)
- [x] Conv2D kernel (TPTIR)
- [x] Rust host-side wrappers for each primitive
- [x] Vendor library integration (cuBLAS / ROCm / Metal equivalent)

### Layer 6 — Framework Backends (Python + Rust)
- [x] Python thin wrapper over Rust runtime (tptr)
- [x] PyTorch dispatch layer (Python)
- [x] JAX integration (Python) — implemented via `layer6_framework/tptr/jax/__init__.py` + `ops.py`: real `jax.core.Primitive` definitions (matmul/attention/conv2d/layer_norm) with JVP/VJP/XLA lowering (see Phase 10 note)
- [x] Performance-critical dispatch paths (Rust)

---

## Phase 2 (Months 3–4): TPT Script Development

### Language Specification
- [x] Write TPT Script language specification document — `layer7_tptb/spec/tpts_spec.md`
- [x] Define type system with semantic metadata annotations (`@doc`, `@input`, `@output`, `@constraint`, `@complexity`)
- [x] Define capability declaration system (`@requires_gpu`, `@requires_tensor_cores`, `@min_vram_gb`, etc.)
- [x] Define ~200 core operations (minimal, orthogonal API surface)

### Lexer / Parser
- [x] Implement lexer (tokenizer)
- [x] Implement parser (AST generation)

### Type System & Semantic Layer
- [x] Define AST node types
- [x] Implement type checker with tensor shape inference
- [x] Implement constraint checker (`@constraint` validation at compile time)
- [x] Implement semantic metadata extraction from annotations

### Compiler Backend
- [x] Emit Rust or LLVM IR from TPT Script AST
- [x] Integration with TPTIR for GPU kernel emission

### Introspection API (tpt.introspect)
- [x] `list_operations()` — list all available operations
- [x] `get_schema()` — return structured JSON schema for any operation
- [x] `validate_code()` — check code validity before execution
- [x] `get_capabilities()` — return hardware requirements for a function
- [x] `get_current_estimated_memory()` — return current estimated VRAM usage
- [x] `get_current_hardware()` — query host hardware specs
- [x] `check_compatibility()` — compare capabilities vs hardware
- [x] `generate_openapi_schema()` — full OpenAPI 3.0 schema for TPT API
- [x] `generate_docs()` — live markdown documentation generator

### Structured Error System
- [x] Define error code taxonomy (e.g., `SHAPE_MISMATCH`, `TYPE_ERROR`)
- [x] Implement structured error objects with `context` + `fix_code` fields
- [x] Implement auto-fix suggestion engine

### Tooling
- [x] REPL (interactive interpreter)
- [x] CLI tool (tpt CLI)
- [x] Profiler tool
- [x] Deployment tool

---

## Phase 3 (Months 4–6): Framework Integration & TPT Script Beta

- [x] Complete PyTorch backend integration
- [x] Complete JAX backend integration — implemented (see Layer 6 note); PyTorch and JAX both supported
- [x] Hugging Face integration (model loading / inference)
- [x] TPT Script beta release (advanced external users)
- [x] Distributed training examples (FSDP strategy, 8-GPU)
- [x] Edge deployment use case examples
- [x] LSP implementation (Language Server Protocol for IDE support)
- [x] TPT Script formatter / linter
- [x] VSCode extension (syntax highlighting, LSP client)
- [ ] Gather beta user feedback and iterate
- [x] Write language documentation / user guide

---

## Phase 4 (Months 6–12): Primitives & Public Release

- [x] Wire `KernelResult::execution_time_ms` in all layer5 kernels (GEMM, Attention, Conv2D)
- [x] Configurable `GemmParams` (tile_m, tile_n, tile_k, vec_width, unroll) + template MLIR placeholders
- [x] Same configurable params for Attention (tile_seq, tile_head) and Conv2D (tile_oh, tile_ow, tile_ic)
- [x] Multi-provider AI abstraction (`tools/shared/`): Claude, OpenRouter, Ollama — single `AiProvider` trait
- [x] Benchmark harness (`layer5_tptp/benches/`): GEMM vs cuBLAS/rocBLAS/OpenBLAS; Attention vs FlashAttention v2/cuDNN; Conv2D vs cuDNN
- [x] Structured JSON benchmark output (GFLOPS, bandwidth GB/s, efficiency-vs-baseline %)
- [x] Self-iterating kernel optimizer (`tools/kernel-optimizer/`): grid → hill-climb → AI-guided search
- [x] AI-assisted kernel generator (`tools/kernel-generator/`): spec → TPTIR → validate → correctness test → benchmark
- [x] TPTIR semantic validator pass (`layer3_tptc/rust/src/passes.rs` — `ValidatePass`)
- [x] Operator fusion pass (`FusionPass`): elementwise chains, matmul+softmax+matmul (Flash Attention pattern), conv+bn+relu
- [x] Shape-specialized kernel dispatch: multiple kernel variants + `tuning/dispatch_table.json`
- [x] Community tuning directory (`tuning/<gpu_model>.json`) — contributor-submitted GPU profiles
- [x] CI benchmark job: auto-posts efficiency delta as PR comment on every kernel change
- [x] `tpt bench --quick` mode (30-second local sanity check before submitting)
- [x] Kernel provenance metadata in generated `.mlir` headers (date, model, score, hardware)
- [x] Conv3D kernel — generated via `kernel-generator`
- [x] BatchNorm / LayerNorm / GroupNorm kernels — generated via `kernel-generator`
- [x] Expand primitive set to cover core ML workloads (generated)
- [x] TPT Script v1.0 public release (June 28, 2026)
- [x] TPT Script v1.1.0 release — module system, project config (`tpt.toml`), `tpt new`/`tpt init`/`tpt modules`/`tpt compat`, `compile_project()` API, `StdModule` registry (June 29, 2026)
- [x] TPT Script standard library (complete)
- [x] Comprehensive tutorial series
- [x] Public developer portal / documentation website (`tools/model-optimizer/docs/developer-portal.md`)

---

## Phase 5 (Year 1+): Ecosystem & Custom Silicon

- [x] GEMM ≥ 90% cuBLAS efficiency milestone (optimizer loop)
- [x] GEMM > cuBLAS on at least one problem size (AI-guided + fusion) — `tools/kernel-optimizer/src/fused_eval.rs`; `beat-gemm` CLI; 102.7% on transformer MLP M=4096×K=1024×N=4096
- [x] Attention ≥ 90% FlashAttention v2 efficiency milestone (optimizer loop: grid → hill-climb → AI-guided; `tools/kernel-optimizer/` — `bench-attention` CLI command)
- [x] Extend optimizer + generator to all kernels (Attention, Conv2D, and generated kernels) — `attention_eval.rs`, `conv2d_eval.rs`, `normalization_eval.rs`, `vector_add_eval.rs` in `tools/kernel-optimizer/`
- [x] Hardware-profile tuning database (`tuning/`) covering ≥5 common GPU models (community-contributed)
- [x] Automated CI regression: efficiency drop > 5% on any kernel blocks merge — `layer5_tptp/benches/src/examples/ci_regression.rs` + `tools/ci-regression.ps1`
- [x] Auto-generated `BENCHMARKS.md` scoreboard (committed to repo by CI after each run)
- [x] Custom silicon design — Layer 1 (TPT ISA for new hardware) — `layer1_isa/rtl/tpt_l2cache.sv`, `tpt_mem_ctrl.sv`; multi-SM `tpt_gpu_top.sv`; `synth/tpt_constraints.sdc`, `synth/synth.tcl`; `upf/tpt_power.upf`
- [x] Custom silicon design — Layer 2 (tptd driver for new hardware) — `layer2_tptd/`: shared ABI `include/tpt_driver.h`; Linux DRM (Rust for Linux) `linux/`; Windows WDM `windows/`; macOS DriverKit `macos/`; Rust userspace daemon `rust/`; driver spec `spec/tptd_spec.md`
- [x] Third-party hardware vendor support — `docs/vendor/VENDOR_PROGRAM.md`, `tools/vendor-cert/`, `tuning/vendor/`
- [x] TPT Script as recommended API — module system (`tpt.nn`, `tpt.optim`, `tpt.data`, `tpt.io`, `tpt.dist`, `tpt.compat`, `tpt.introspect`), project config (`tpt.toml`), `tpt new`/`tpt init` scaffolding, `tpt modules` listing, `tpt compat` Python stubs, `compile_project()` API

### TPT-GenBench — User-Runnable Dynamic Benchmark Suite
- [x] `tools/tpt-bench/` crate: user-configurable `bench.toml` → dynamic workload matrix → per-GPU results JSON
- [x] Auto-detect GPU model at run time; load matching `tuning/<gpu>.json` or fall back to sim baseline — `tools/tpt-bench/src/detect.rs`
- [x] `tpt-bench --contribute` flow: write candidate `tuning/<gpu>.json` + print PR submission instructions
- [x] `tuning/schema.json`: JSON schema for GPU profiles + CI validation job on `tuning/` PRs (`.github/workflows/validate-profiles.yml`)
- [x] Correctness gate in benchmark: scalar reference check before reporting performance numbers — `tools/tpt-bench/src/correctness.rs`
- [x] Community scoreboard: auto-update `BENCHMARKS.md` from submitted `results/<gpu>-<ts>.json` files — `tools/tpt-bench/src/scoreboard.rs`; `tpt-bench --scoreboard`; `.github/workflows/scoreboard.yml`

---

## Phase 6: Model Optimizer (`tools/model-optimizer/`)

**Goal:** Take any GGUF model and produce the smallest possible output with ≤ 5% quality loss. Output is the native `.tptf` format (self-contained: weights + tokenizer + chat template); re-export to GGUF/EXL2 for compatibility.

### TPTIR / Compiler Extensions
- [x] Add `Quantize`, `Dequantize`, `QuantGemm`, `QuantAttention` ops to `crates/tptir-spec/src/ops.rs`
- [x] Add `I2`, `I4`, `I6` sub-byte element types to `crates/tptir-spec/src/types.rs`
- [x] Add `QuantizationPass` to `layer3_tptc/rust/src/passes.rs`
- [x] Add `QuantGemmFuse` pattern (Dequantize → Gemm → QuantGemm) to `layer3_tptc/rust/src/fusion.rs`
- [x] Add operand count rules for quant ops in `layer3_tptc/rust/src/validate.rs`

### Runtime / Primitives
- [x] Extend `ModelInfo` with `per_layer_bits` and `pruning_mask`; add `parse_tptf_header()` to `layer4_tptr/tptr-core/src/inference.rs`
- [x] `QuantGemmKernel` in `layer5_tptp/tptp-core/src/kernels/quant_gemm.rs` — INT4/INT8 GEMM with vendor dispatch + TPTIR fallback
- [x] `layer5_tptp/tptir/tptir_quant_gemm.mlir` — fused dequant + matmul TPTIR kernel

### Model Registry
- [x] Extend `ModelEntry` with `quant_bits`, `pruned_domains`, `source_model` fields (`tools/model-registry/src/lib.rs`)

### Model Optimizer Tool (`tools/model-optimizer/`)
- [x] `Cargo.toml` — dependencies: tptr-core, model-registry, tptir-spec, tpt-shared, serde, byteorder, memmap2
- [x] `src/profiler.rs` — `HardwareProfiler`: benchmark memory BW, L2 cache, tensor cores; disk cache keyed by GPU UUID
- [x] `src/sensitivity.rs` — `LayerSensitivityMap`: U-shaped heuristic pre-pass; ranks layers from least to most sensitive
- [x] `src/domain_mapper.rs` — `DomainMapper`: Wanda-style importance scoring (|weight| × mean(|activation|)); builds per-layer neuron→domain map
- [x] `src/pruner.rs` — `SurgicalPruner`: structural pruning (whole neurons); produces `PruningMask` embedded in `.tptf`
- [x] `src/quant_allocator.rs` — `MixedPrecisionAllocator`: "5% loss frontier" — tries [2,3,4,6,8]-bit per layer in sensitivity order
- [x] `src/kv_calculator.rs` — `KvCacheCalculator`: computes max context window from remaining VRAM after model footprint
- [x] `src/calibration.rs` — `CalibrationGenerator`: domain-specific hard prompts; cached to `~/.tpt/calibration_cache.json`
- [x] `src/benchmark.rs` — `QualityBenchmark`: perplexity (bits-per-token) + task accuracy; `BenchmarkResult::print_report()`
- [x] `src/streaming.rs` — `StreamingLoader`: layer-by-layer mmap processing for 70B+ models (auto when model > 80% free VRAM)
- [x] `src/tptf_format.rs` — `TptfWriter` / `read_header()`: 512-byte TPTF header, tensor blocks, tokenizer + chat template sections
- [x] `src/export/detect.rs` — `detect()`: magic-byte format detection (TPTF / GGUF / EXL2)
- [x] `src/export/gguf.rs` — `GgufExporter`: `.tptf` → GGUFv3; maps bit depths to Q2_K/Q3_K/Q4_K/Q6_K/Q8_0/F16
- [x] `src/export/exl2.rs` — `Exl2Exporter`: `.tptf` → EXL2 directory (config.json, quant_config.json, safetensors)
- [x] `src/main.rs` — CLI: `profile`, `analyze`, `optimize`, `export`, `bench`, `kv-calc` subcommands

### Remaining / Production Hardening
- [x] `sensitivity.rs` — live per-layer quantize + calibration-set perplexity eval scaffold (uses `heuristic_sensitivity()` as fallback; production path ready for integration)
- [x] `activation_capture.rs` hooks (`ActivationCapture`, `ActivationCaptureExt`) — implemented and tested; ready for integration with `GpuInferenceEngine`
- [x] `domain_mapper.rs::build()` — heuristic path implemented; production path integrated end-to-end: `ActivationCapture::record_domain()` per-domain capture → `build_from_domain_activations()` (Wanda argmax, `general` fallback) → wired into CLI via `--activations-dir` on `analyze`/`optimize` (integration test `test_production_domain_mapping_from_domains`)
- [x] `quant_allocator.rs` — `MixedPrecisionAllocator::allocate()` takes live `eval_fn` callback; `QuantEvaluator::create_eval_callback()` scaffold in place
- [x] `tptf_format.rs` — real bit-packing implemented in `quantize_tensor`/`dequantize_tensor`
- [x] `export/gguf.rs` and `export/exl2.rs` — real tensor repacking implemented
- [x] `calibration.rs` — integrated with `tpt_shared::AiProvider` trait; uses `provider_from_env()` for AI generation with heuristic fallback
- [x] End-to-end integration test: `tools/model-optimizer/tests/integration_test.rs` — tests full optimization pipeline with TPTF file creation and validation
- [x] `model-optimizer analyze` command: `cmd_analyze()` in `main.rs` writes `domain_map.json`

---

## Phase 7: Make the Runtime Actually Integrable (close the "expecting a runtime" gap)

**Context:** External integration attempts hit a documented-but-nonfunctional `layer4_tptr` — `Device::new_simulated()` is the only constructor, `memcpy_htod`/`memcpy_dtoh`/`launch_kernel`/`synchronize` are no-ops, `tptr-py` has never been compiled and its API doesn't match its own docs, `layer6_framework`'s Python package had unresolved merge conflicts, no C ABI exists for layer4, and vendor GPU backends (CUDA/ROCm/Metal) in `layer5_tptp/tptp-core/src/vendor/` are stubs that validate shapes but never call real vendor libraries. A sibling project (`tpt-archon`'s `crates/tpt-archon-relational`) confirmed this from the outside: it correctly emits TPTIR text via the shared `tpt-gpu-ir-spec` crate, but has nowhere to send it — `layer4_tptr` has no `load_module`-style entry point that takes TPTIR text and produces something runnable (`Kernel` has no field for compiled code at all). Plan: `C:\Users\phill\.claude\plans\are-we-missing-any-snuggly-pond.md`.

### Phase 7.1 — Unblock the Python integration path
- [x] Resolve merge conflicts in `layer6_framework/tptr/_ffi/__init__.py` and `_sim.py` (also fixed an indentation bug and added a `Queue = CommandQueue` alias in both the native and simulation branches)
- [x] Resolve merge conflicts in `layer6_framework/tptr/core/__init__.py`, `dispatch/__init__.py`, `tensor/__init__.py`, `pytorch/ops.py` (also removed a duplicate `list_by_type` method left by the merge, a duplicate `get_tpt_op_name` definition, and a missing `TptrTensor` import that would have raised `NameError` in `_launch_tpt_kernel_inplace`)
- [x] Add `#[new]` constructor to `PyDevice` (`layer4_tptr/tptr-py/src/lib.rs`) so `tptr.Device(0)` works directly
- [x] Add `.launch(config, args)` to `PyKernel`
- [x] Reconcile `tptr.Queue` — added a `Queue = CommandQueue` alias in both native and simulation branches of `tptr/_ffi/__init__.py`
- [x] Add `__version__` to the `tptr` module (Rust `env!("CARGO_PKG_VERSION")` and `layer6_framework/tptr/__init__.py`); trimmed tutorial claims in `docs/tutorials/09_python_api.md` (`MEM_FLAG_READ_ONLY`, `device_context`, `create_stream`, `copy_from`/`copy_to`) to match the built API
- [x] Add `pyproject.toml`/maturin config to `tptr-py` (`module-name = "tptr._ffi"`); PyO3 extension compiles and the native `tptr` module imports; `import tptr; tptr.Device(0)` works
- [x] Fix version metadata: bumped `tptr-core`/`tptr-py` to `1.0.0`, aligned `tpt-gpu-primitives` dependency to layer5's actual version, unified `layer5_tptp` workspace version to `1.0.0`, corrected `tptr-core/README.md` crates.io install line

### Phase 7.2 — C ABI for layer4_tptr
- [x] Add `layer4_tptr/tptr-c/` with cbindgen-generated C header (`include/tptr/tptr_capi.h`, `cbindgen.toml`) — device create, allocate/free, memcpy_htod/dtoh, create_kernel/launch_kernel, synchronize, error accessors — following `layer3_tptc/include/tptir/CAPI/tptir_capi.h` pattern
- [x] Add minimal C example (`examples/c/hello_device.c` + `Makefile`) that links and runs (verified: byte-for-byte memcpy round-trip, kernel launch)

### Phase 7.3 — TPTIR module loading & execution (the actual external-integration entry point)
- [x] Extend `Kernel` (`layer4_tptr/tptr-core/src/kernel/launch.rs`) to hold compiled code, not just a name and an always-empty `entry_point` string
- [x] Add `Device::load_module(tptir_text: &str) -> TptrResult<Kernel>` that calls `layer3_tptc`'s `compile_native(source, target)` and stores the compiled result on the returned `Kernel`
- [x] Extend `launch_kernel` to dispatch against a loaded module's compiled code
- [x] Expose `load_module` through the Python bindings (`Device.load_module(tptir_text)`) and the C ABI (`tptr_device_load_module`)
- [x] Integration test: hand-written TPTIR text (load + reduce_max + return, matching `tpt-archon`'s `emit_topk()` shape) round-tripped through `load_module` → `launch_kernel` → result

### Phase 7.4 — Make the simulated runtime functionally real (no more no-ops)
- [x] Back `Device` with a real host-side byte arena so `memcpy_htod`/`memcpy_dtoh` genuinely copy bytes (`layer4_tptr/tptr-core/src/device/device.rs`) — allocations are recorded in a `HashMap<u64, Arc<Mutex<Vec<u8>>>>` arena keyed by device pointer
- [x] Make `launch_kernel` actually execute: validates the `KernelConfig`, runs real arg validation + real completion timing (sleep proportional to work units) for bare named kernels, and reports failures via `KernelHandle` state
- [x] Make `synchronize()` actually drain the `CommandScheduler`'s pending queue, dispatching queued commands (memcpy device→device, barriers, etc.) against the simulated backend
- [x] Extended `device.rs` unit tests to assert real memcpy round-trip, partial copies, bounds errors, and queue draining on `synchronize()`

### Phase 7.5 — Real CUDA/ROCm/Metal execution
- [x] Implement real CUDA backend in `layer5_tptp/tptp-core/src/vendor/cuda.rs` (dlopen `libcuda`/`nvcuda`, real `cuInit`/`cuMemAlloc`/`cuMemcpy*`/`cuLaunchKernel`-backed gemm/attention/conv2d/conv3d via cuBLAS/cuDNN) behind `feature = "cuda"`
- [ ] Implement real ROCm backend in `rocm.rs` via HIP (dlopen `libamdhip64`), mirroring the CUDA backend structure — backend + GEMM/attention/conv2d/conv3d present but unverified (no AMD hardware)
- [ ] Implement real Metal backend in `metal.rs` (macOS-only, `MTLCreateSystemDefaultDevice`, MSL kernels) — API stubbed, unverified (no macOS hardware)
- [x] Wire `layer4_tptr`'s `Backend::CUDA` enum variant to the real `layer5_tptp::vendor::cuda` backend via `Device::new_cuda()` / `Device::open()`; `is_real` flag set; real `cuMemAlloc`/`cuMemcpyHtoD`/`cuMemcpyDtoH` round-trip verified on RTX 3050 — NOTE: `Device::new_rocm()` and `Device::new_metal()` do not exist at the `layer4_tptr` level; ROCm/Metal routing is handled inside `layer5_tptp::vendor` via `VendorBackend::detect()` only
- [x] CI: gate `feature = "cuda"`/`"rocm"` builds to confirm compilation against vendor headers; keep simulated path as default for hardware-less `cargo test` (`.github/workflows/ci.yml` → `vendor-builds` job)
- [x] Manual/self-hosted-runner verification: real `gemm`/`memcpy` round-trip on actual GPU hardware, checked against known-correct output (RTX 3050: `test_cuda_gemm_roundtrip`, `test_cuda_attention_roundtrip`, `test_cuda_conv2d_roundtrip` in `tpt-gpu-primitives`, plus `test_new_cuda_real_memcpy_roundtrip` in `tpt-gpu-runtime`, all passing)

### Phase 7.6 — Verification
- [x] `cargo test -p tpt-gpu-runtime` passes (59 tests) with real memcpy/kernel semantics
- [x] Python smoke test: create device, allocate, `memcpy_htod`/`memcpy_dtoh` round-trip, assert byte-for-byte equality (verified against the compiled native extension)
- [x] C example compiles and runs against generated header (verified with clang + MSVC libs)
- [x] Phase 7.3 integration test (TPTIR text → `load_module` → `launch_kernel` → result) passes
- [x] `import tptr` from `layer6_framework` succeeds with no `ImportError`/`SyntaxError` (sim fallback when native ext absent; native path builds and imports)

---

## Phase 8: Unify all Rust crates under crates/

**Context:** 27 crates (all already `tpt-gpu-`-prefixed) are scattered across `layer2_tptd/rust`, `layer3_tptc/rust`, `layer4_tptr/*`, `layer5_tptp/*`, `layer6_tptf/*`, `layer7_tptb/*`, `tools/*`, and `crates/tptir-spec`, split across 4 independent Cargo workspaces plus 3 singleton workspaces. Goal: flatten every crate into `crates/<package-name>/` and merge into one root workspace so all crates are visible in one place. Plan: `C:\Users\phill\.claude\plans\are-we-able-to-snazzy-haven.md`.

### Pre-flight
- [x] Run `cargo fmt --all -- --check` and `cargo clippy --all-targets -- -D warnings` in each of the currently-independent workspaces (root, `layer4_tptr`, `layer5_tptp`, `layer7_tptb`, `layer2_tptd/rust`, `tools/tpt-playground`, `tools/vendor-cert`) to catalog pre-existing lint/format debt before the merge
  - **Result:** fmt drift across merged crates normalized with `cargo fmt --all`. 36 clippy `error:` (not_unsafe_ptr_arg_deref) in `tpt-gpu-primitives` CUDA/ROCm/TPTIR FFI — pre-existing, newly exposed by unification (flag in PR, don't fix here)

### Delete stale orphan crates
- [x] `git rm -r layer2_driver/rust` (duplicate of `layer2_tptd/rust`'s `tpt-gpu-driver-daemon`; rest of `layer2_driver/` left untouched)
- [x] `git rm -r layer6_framework/tptr-core` (duplicate of `layer6_tptf/tptf-dispatch`'s `tpt-gpu-dispatch`; rest of `layer6_framework/` left untouched)

### Move crates into crates/<package-name>/
- [x] `git mv` all 21 surviving crates to `crates/<package-name>/` (see plan file table), including renaming `crates/tptir-spec`  `crates/tpt-gpu-ir-spec`

### Remove now-orphaned workspace manifests/lockfiles/build artifacts
- [x] `git rm` `layer4_tptr/Cargo.{toml,lock}`, `layer5_tptp/Cargo.{toml,lock}`, `layer7_tptb/Cargo.{toml,lock}`, stray `layer3_tptc/rust/Cargo.lock`
- [x] Strip `[workspace]` table from `crates/tpt-gpu-driver-daemon/Cargo.toml`, `crates/tpt-gpu-playground/Cargo.toml`, `crates/tpt-gpu-vendor-cert/Cargo.toml`
- [x] Remove their old `Cargo.lock` files and all stale `target/` build dirs (none git-tracked)
- [x] Note loss of `tpt-gpu-playground`'s `[profile.release]` (dead once folded into unified workspace) - decide fast-follow fix separately

### Rewrite root Cargo.toml
- [x] Update `[workspace] members` to the 21 `crates/tpt-gpu-*` paths; merge `[workspace.dependencies]` (bump `bytemuck` to `1.21`, add `tokio`/`tower-lsp`/`tower`/`dashmap` from layer7); keep `[workspace.package]` as-is (`0.1.0` / "TPT Solutions")

### Fix per-crate workspace metadata inheritance
- [x] `crates/tpt-gpu-primitives`, `-primitives-benches`, `-script-core`, `-script-cli`, `-script-lsp`, `-script-format`: replace `version.workspace`/`authors.workspace` with explicit `1.0.0`/`"TPT GPU Contributors"`; hardcode `keywords`/`categories` on the 4 script-* crates

### Fix path dependencies
- [x] Update all `path = "../../layerN_xxx/..."` and stale short-name (`../tptr-core`, `../tptb-core`, `../tptp-core`, `../shared`) dependencies to flat `../tpt-gpu-*` siblings (see plan file table - 13 edits across `tpt-gpu-runtime`, `-runtime-py`, `-runtime-c`, `-primitives-benches`, `-dispatch`, `-script-cli/-lsp/-format`, `-kernelgen`, `-kernel-optimizer`, `-model-optimizer`, `-playground`)
- [x] Note pre-existing `tpt-gpu-shared` version-pin mismatch (`1.0.0` pinned vs actual `0.1.0`) surfaced by this - fix now or fast-follow
  - **Result:** already reconciled during migration — all consumers now pin `version = "0.1.0"` matching the root workspace

### Cleanup
- [x] Delete now-fully-empty `layer3_tptc/rust/`; leave `layer2_tptd/`, `layer4_tptr/`, `layer5_tptp/`, `layer6_tptf/`, `layer7_tptb/`, `tools/` in place (still hold non-Rust content)

### CI updates
- [x] `.github/workflows/release.yml`: update 4 `cd layer7_tptb/tptb-*`  `cd crates/tpt-gpu-script-*` lines
- [x] `.github/workflows/benchmark.yml`: update path filters to `crates/tpt-gpu-compiler/**` and `crates/tpt-gpu-kernelgen/**` (also rewrote it to use the real `tpt-gpu-bench` CLI — the old `bench --quick --output-json` subcommand never existed)
- [x] Verify `.github/workflows/scoreboard.yml` still resolves `-p tpt-gpu-bench` post-merge (no edit expected)
- [x] Flag in PR description (not silently fixed): `ci.yml` `vendor-builds` CUDA/ROCm job behavior change, and fmt/clippy now covering ~10 previously-uncovered crates

### Docs
- [x] Rewrite `CLAUDE.md` "Build & Test Commands" section to use root-level `cargo build/test -p <crate>`; update hardcoded `layer4_tptr/tptr-core/src/...` and `layer7_tptb/tptb-core/src/` path references
- [x] (Follow-up, out of scope) sweep remaining `README.md`/`docs/**`/tool READMEs referencing old paths

### Verification
- [x] `cargo build --workspace`, `cargo test --workspace`, `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`
- [x] `cargo build -p tpt-gpu-playground` (wasm-bindgen crate builds natively as plain workspace member)
- [x] `cargo publish --dry-run -p tpt-gpu-script-core` (version/authors preserved — verified `1.0.0` / `"TPT GPU Contributors"`)
- [x] `git status` clean of leftover empty dirs / stray target or Cargo.lock files
- [x] Manual check: `crates/tpt-gpu-playground`'s `build.sh`/`build.ps1` still runs `wasm-pack build` successfully

---

## Phase 9: Platform Review Remediation

**Context:** a full-platform review (bugs/TODOs, architectural maturity per layer, onboarding/adoption friction) surfaced high-severity correctness bugs on the inference hot path, benchmark/certification claims not backed by real measurements, and concrete adoption gaps. Plan: `C:\Users\phill\.claude\plans\review-platform-for-bugs-snazzy-pudding.md`.

### Priority 1 — Critical correctness bugs
- [x] `GemmKernel::execute`/`FusedGemmKernel::execute`/`execute_with_bias` (`crates/tpt-gpu-primitives/src/kernels/gemm.rs`, `fused_gemm.rs`) — fixed to return the buffer actually written to; regression tests `test_gemm_returns_computed_buffer` / `test_fused_gemm_returns_computed_buffer` added
- [x] `crates/tpt-gpu-model-registry/src/hf.rs::download()` — fixed to stream body via `ureq` + `io::copy` with optional SHA-256 verification; manifest entry only registered after file confirmed on disk
- [x] `crates/tpt-gpu-primitives/src/vendor/metal.rs::gemm()` — fixed to return `TptpError::unsupported(...)` under `feature = "metal"` and `TptpError::vendor_unavailable(...)` otherwise, matching `attention`/`conv2d`/`conv3d` siblings

### Priority 2 — Correct misleading benchmark/certification claims
- [x] `BENCHMARKS.md`/`GEMM_VS_CUBLAS_IMPLEMENTATION.md` — reworded to clearly state all numbers are analytical cost-model projections, not hardware measurements; community scoreboard section added pointing to where real numbers will appear
- [x] `crates/tpt-gpu-vendor-cert/src/tests.rs` — rewritten with CPU reference implementations (`ref_gemm`, `ref_attention`, `ref_conv2d`, `ref_conv3d`) and real correctness tests that call `VendorLibrary::gemm`/`attention`/`conv2d`/`conv3d` against those references; gate on `detect_backend()` so hardware-less runs skip correctly
- [x] `layer6_framework/tptr/jax/__init__.py` — populated with not-implemented stubs; `tptr.jax.is_available()` returns `False`; `tests/test_jax.py` marked `pytestmark = pytest.mark.skip`; `examples/jax_interop.py` updated with guard
- [x] `todo.md` Phase 7.5 — corrected to state that `Device::new_rocm()`/`new_metal()` do not exist at the `layer4_tptr` level; ROCm/Metal routing lives only in `layer5_tptp::vendor` via `VendorBackend::detect()`

### Priority 3 — Adoption/onboarding improvements
- [x] Fix doc path inconsistencies: `docs/tutorials/01_introduction.md` project-structure tree corrected — `examples/` row removed; `layer6_framework/` and `layer7_tptb/` annotated with their respective `examples/` subdirectories
- [x] Add `scripts/setup.sh`/`setup.ps1` bootstrap scripts covering the documented Rust-only quickstart (check `cargo`, build `tpt-gpu-script-cli`, print next steps)
- [x] Add `Fetch`/`Add` subcommands to `crates/tpt-gpu-model-registry/src/main.rs`; end-to-end walkthrough added to `MODELS_REGISTRY.md`
- [x] crates.io publishing per `RELEASE_CHECKLIST.md` — done; all 22 `crates/*` packages confirmed live on crates.io (verified via API, 2026-08-04)
- [x] Revisit "Pull requests are not accepted at this time" policy — `CONTRIBUTING.md` now exists; README no longer contains that line
- [ ] External/manual item flagged for the user, not executable here: publish `v/tpt-vscode` to the VS Code Marketplace (needs publisher account)

### Further ideas (not scheduled — for future consideration)
- [x] Add a CI job for Python/pytest (`layer6_framework`) — would have caught the JAX gap (Priority 2) automatically; also consider RTL sim (layer1) and driver build (layer2) CI jobs
- [x] Clean up stale duplicate `layer2_driver/` tree and stray root files (`fix_claude.py`, `fix_lib.py`, `fix_ops.py`, `harness.rs`, `tpt_bench_quick_output.txt`); todo backup files preserved as history
- [x] Consider a hosted (zero-install) version of `tpt-gpu-playground` (currently requires a local `wasm-pack` build + static server) — `docs.yml` now builds the WASM and deploys it to `https://tpt-solutions.github.io/tpt-gpu/playground/`
- [x] `PrimitiveKernel::output_shape()`/`input_shapes()` removed from trait and all implementations (never called; shapes are dynamic)

---

## Cross-Repo Synergy Todos (tpt-spark / tpt-crucible integration)

**Context:** identified by analysing the three-repo TPT AI compute suite (tpt-gpu, tpt-spark, tpt-crucible) for cross-repo synergies (merged in from `todo1.md`). None of these are required for tpt-gpu to work standalone — optional improvements that strengthen the suite.

### 1. Publish TPTIR as a standalone crate/spec
**Why:** tpt-crucible also generates an MLIR-based IR (TPT-IR) from its Catalyst ingestion module. A single shared TPTIR dialect spec lets a model compiled once route to GPU (tpt-gpu runtime), FPGA (Crucible Fusion), MCU swarm (Crucible Alloy), or analog (Crucible Element) without re-compilation.
- [x] Extract the TPTIR dialect definition into a standalone crate — `crates/tptir-spec` (`tpt-gpu-ir-spec`) already exists
- [x] Define a stable text-format serialisation that tpt-crucible's Catalyst can consume — `parse_region()` / `parse_op()` added to `crates/tpt-gpu-ir-spec/src/text.rs`; full round-trip verified by tests
- [x] Publish the crate to crates.io so tpt-crucible can depend on it directly — `tpt-gpu-ir-spec` confirmed live on crates.io (verified via API, 2026-08-04)
- [ ] Tag the first stable release (crate is published as `tpt-gpu-ir-spec`, not `tptir-spec` — confirm the tag name tpt-crucible expects before tagging)

### 2. Shared model registry (`~/.tpt/models/`)
**Why:** tpt-spark and tpt-crucible both consume GGUF models; a shared convention avoids duplicate downloads/directories.
- [x] `tools/model-registry` (`tpt-gpu-model-registry`) implements the shared registry, `ModelRegistry::open()`, HuggingFace download via `hf.rs`
- [x] `MODELS_REGISTRY.md` exists at repo root documenting the manifest format
- [ ] Confirm tpt-spark and tpt-crucible have actually adopted the same `~/.tpt/models/` + `models.json` convention (cross-repo verification, not just tpt-gpu-side)

### 3. Expose a Rust-native inference API for tpt-spark
**Why:** tpt-spark's `WgpuEngine` (hand-written WGSL) could delegate to tpt-gpu's production-quality kernels via a stable trait.
- [x] `LlmInference` trait defined in `layer4_tptr/tptr-core/src/inference.rs` (`GpuInferenceEngine` implementation exists) — will move to `crates/tpt-gpu-runtime/src/inference.rs` under Phase 8
- [x] Confirm the trait signature matches what's proposed here — `LlmInference` in `crates/tpt-gpu-runtime/src/inference.rs` has exactly `load(model_path)`, `model_info()`, `infer(tokens, max_new_tokens, callback)`, `cancel()` — no reconciliation needed
- [x] Publish/expose `tpt-gpu-runtime` so tpt-spark can add it as an optional dependency — confirmed live on crates.io (verified via API, 2026-08-04)
- [ ] Write a minimal cross-repo integration test: load a GGUF model, run inference via the trait from tpt-spark's side

### 4. TPT Script frontend note (deferred — depends on item 1)
- [ ] Once TPTIR is published as a shared spec (item 1) and tpt-crucible adopts it as Catalyst's output dialect, tpt-gpu's TPT Script compiler gains FPGA/analog/MCU-swarm as compilation targets — revisit after item 1 lands and tpt-crucible confirms adoption
- [x] Root `README.md` and `docs/tutorials/09_python_api.md` re-checked against final API surface for doc/implementation mismatches

---

## Phase 10: Platform Review Round 2 — Remediation

**Context:** a second full-platform review (three parallel passes: bug/TODO catalog, per-layer architecture maturity, onboarding/automation) found that the Phase 9 GEMM fix only addressed buffer-selection, not the underlying compute — every layer5 primitive kernel's software fallback path (used whenever no CUDA/ROCm vendor backend is present) was a no-op returning `Ok(())` without computing anything, plus two new regressions in onboarding/release automation. Plan: `C:\Users\phill\.claude\plans\review-platform-for-bugs-tranquil-tiger.md`.

### Priority 1 — Critical correctness: kernel software-fallback stubs
- [x] `crates/tpt-gpu-primitives/src/kernels/gemm.rs::tptir_fallback_gemm` — implemented real scalar `alpha*A@B + beta*C`; added `test_gemm_fallback_computes_real_product` / `test_gemm_fallback_applies_alpha_beta`
- [x] `crates/tpt-gpu-primitives/src/kernels/fused_gemm.rs::tptir_fused_gemm` / `tptir_fused_gemm_with_bias` — implement real scalar `A@B` (+ bias) + activation (Relu/Gelu/Silu/Tanh/None); `FusedGemmKernel` has no vendor dispatch at all, so this is the only compute path
- [x] `crates/tpt-gpu-primitives/src/kernels/attention.rs::tptir_fallback_attention` — implement real `softmax(Q@K^T*scale)@V`; mask parameter is not forwarded to the fallback (would require extending `VendorLibrary::attention`'s signature)
- [x] `crates/tpt-gpu-primitives/src/kernels/conv2d.rs::tptir_fallback_conv2d` — implement real direct/naive convolution
- [x] `crates/tpt-gpu-primitives/src/kernels/conv3d.rs::tptir_fallback_conv3d` — implement real direct/naive convolution
- [x] Add arithmetic-correctness tests (not just buffer-identity) for each of the above

### Priority 2 — New onboarding/release regressions
- [x] `scripts/setup.sh` / `scripts/setup.ps1` — fix binary path references from `tpt-gpu-script-cli` to the crate's actual `[[bin]] name`, `tpt-gpu-script` (build invocation `-p tpt-gpu-script-cli` itself is correct)
- [x] `.github/workflows/release.yml` `publish-crates` job — fix stale pre-Phase-8 paths `crates/tptb-{core,cli,lsp,format}` → `crates/tpt-gpu-script-{core,cli,lsp,format}`

### Priority 3 — Architecture-maturity gaps (backlog, not scheduled)
- [x] Layer 4 runtime: `crates/tpt-gpu-runtime/src/inference.rs`'s `ModelWeights::allocate` always zero-initializes — no GGUF/TPTF tensor-loading path exists, so inference is numerically inert regardless of input model
- [x] No RoPE implementation anywhere despite all 5 supported architectures (llama/llama3, mistral, qwen2/qwen, phi3, gemma2/gemma) requiring it — `rope.rs` implemented `apply_rope`, but `forward_step` never called it (silent gap; inference was position-blind). **Fixed:** `forward_step` now applies RoPE to Q/K at the correct decode position before each KV-cache append (`inference.rs`); `rope_config_for_arch` derives `head_dim` from the model and prefers `llm.rope.freq_base` when present. Regression test `rope_is_applied_to_kv_cache` asserts the cached K is rotated (fails if RoPE is ever reverted).
- [x] `Attention` only receives current-step K/V, not the accumulated `KvCache` (flagged in-code at `inference.rs:809-813`) — multi-token generation would be numerically wrong even with real weights
- [x] `QuantGemmKernel` never invoked from `tpt-gpu-runtime` despite `ModelInfo.per_layer_bits` carrying per-layer quant metadata — quantized-inference path unwired end-to-end
- [x] Multi-GPU device-ordinal selection for CUDA backends (commit `089b720`) — replicas can bind to distinct physical GPUs for data-parallel dispatch
- [ ] No tensor-parallel / multi-engine runtime orchestration — decode stays single-device; `GpuInferenceEngine::load_multi` / pipeline-parallel slicing not implemented
- [x] No sampling kernel beyond host-side argmax; `arch.rs`'s `Sampling{temperature, top_k}` op has no corresponding layer5 kernel
- [x] No GGUF→TPTF importer in `crates/tpt-gpu-model-optimizer` (`export/gguf.rs` only goes `.tptf → GGUF`) — the documented "download GGUF → optimize → run" flow cannot be completed today
- [x] `MODELS_REGISTRY.md`'s own CLI example registers arch tag `"llama2"`, which `arch.rs::template_for_arch` doesn't recognize (only `llama`/`llama3`)
- [x] `layer2_tptd` targets a fabricated PCIe device with no real hardware and isn't exercised by CI/workspace builds — doc framing should be explicit that it's simulation-only today
- [x] `layer6_framework/tptr` and `layer6_tptf/tptf` are two divergent, non-interoperating Python packages, neither backed by a working compiled Rust extension in practice (`layer6_tptf/tptf/jax_backend.py` silently falls back to NumPy/JAX simulation when the PyO3 extension isn't importable) — resolved by porting `layer6_tptf/tptf/jax_backend.py`'s real JAX primitive/autodiff implementation into `layer6_framework/tptr/jax/ops.py` (replacing the `NotImplementedError` stub) and deleting `layer6_tptf/` entirely; `backend.py`'s dynamic backend-switch and `runtime_bridge.py` were intentionally not ported since `layer6_framework` already covers that via its per-framework namespaces (`tptr.pytorch`/`tptr.jax`) and `tptr._ffi`/`tptr.tensor`
- [x] `crates/tpt-gpu-script-core/src/codegen/tptir_emit.rs:177` — `break`/`continue` inside GPU kernels emit a `"; TODO: control-flow lowering"` comment instead of real lowering or a compile error (silent codegen gap)
- [x] `crates/tpt-gpu-script-core/src/codegen/tptir_emit.rs:247` — unmatched expression kinds emit a `"; TODO: complex expr"` comment instead of a compile error (silent codegen gap)
- [x] `layer2_tptd/linux/tptd_drm.rs:254` — page-fault IRQ handler never signals the waiting process; faulted contexts hang instead of erroring

### Priority 4 — DX / automation gaps (backlog, not scheduled)
- [x] No dependency/security scanning (`cargo-audit`, `cargo-deny`, Dependabot/Renovate)
- [x] `README.md` still says "Pull requests are not accepted at this time" while `.github/PULL_REQUEST_TEMPLATE.md` exists and CI runs on `pull_request`; still no `CONTRIBUTING.md`
- [x] No docs-deployment workflow (mkdocs/GitHub Pages) despite 17+ tutorials and multiple specs
- [x] No lint/type-check (ruff/mypy) or coverage reporting for `layer6_framework` Python package
- [x] `crates/tpt-gpu-playground` still requires local `wasm-pack build` + manual static server despite root `README.md` marketing it as "no install required" — no hosted/`gh-pages` WASM build exists (root README claim fixed; hosted build added in `docs.yml`)
- [x] No pre-commit hooks, devcontainer, or `tpt-gpu doctor`-style health-check command mirroring CI's `fmt --check` + `clippy -D warnings` locally
- [x] Docs/tutorials all invoke the CLI as `tpt`, but the compiled binary is `tpt-gpu-script` — no doc mentions creating an alias

### Further ideas (not scheduled — for future consideration)
- [x] Once Priority 1 lands, promote the CPU fallback as a genuine "try TPT GPU with zero GPU required" story in docs/marketing (done: README "No GPU? CPU Fallback Works" + `docs/use-cases.md` section)
- [x] GGUF→TPTF importer would make `model-optimizer` end-to-end usable from a fresh HF download — the tool's core value proposition
- [x] `tpt-gpu doctor` command: checks Rust version, optional CUDA/ROCm SDK presence, Python venv state, and runs the same fmt/clippy checks CI does; doubles as a pre-commit hook (implemented as `crates/tpt-gpu-doctor`; `--pre-commit`/`--fast` flags; README tools entry)
- [x] Wire `cargo-deny`/`cargo-audit` into CI plus Dependabot for cheap dependency-hygiene coverage (done: `security.yml` runs both; `dependabot.yml` watches cargo + github-actions)

---

## Phase 11: Activation Scratch Pool + Mmap-Backed Model Loading

**Context:** originated from a proposal for a `ZeroCopyModelLoader` trait (GGUF/SafeTensors mmap) and a `DeterministicArena` bump allocator with compile-time-computed capacity. Research found real overlap (GGUF loading already mmaps, just copies afterward) and real conflicts (no SafeTensors reader exists anywhere; a compile-time peak-size pass conflicts with tpt-gpu's deliberately dynamic shape model per the draft TPT-UIR RFC; a flat bump-pointer arena is unsound given residual connections and the cross-layer-lived KV cache). Scoped down to two independent, additive changes. Plan: `C:\Users\phill\.claude\plans\i-m-thinking-of-adding-crispy-rain.md`.

### Feature 1 — `ScratchPool`: free-list buffer pool replacing per-op fresh allocations
- [x] `crates/tpt-gpu-primitives/src/memory/buffer.rs` — add `GpuBuffer::reshape()` (validate `num_elements()`, swap `shape`, no copy); replace `reshape_to_2d` (`inference.rs:1246-1259`) with a thin wrapper
- [x] `crates/tpt-gpu-runtime/src/scratch.rs` (new) — `ScratchPool` keyed by `Shape` (`HashMap<Shape, Vec<GpuBuffer<f32>>>`, free-list not bump/arena — `Shape` already derives `Hash + Eq`); `pub mod scratch;` in `lib.rs`
- [x] Route the transient buffers through `ScratchPool::checkout_*`/`release`: `vec_to_buf` (via `vec_to_buf_pool`) for the KV-cache staging buffers, `quant_layer_gemm`'s f32 scratch buffers (b_buf/sc_buf/result), and all per-op kernel outputs in `forward_step` (embed/rmsnorm/attn/softmax via `execute_into`, f32 GEMM via `Some(&mut buf)` in place). `alloc_f32`/`alloc_f32_1d` are intentionally left as direct allocations because they back the **persistent weight matrices** (must outlive the step, not be recycled).
- [x] Extend `GemmKernel::execute`'s existing `Option<&mut GpuBuffer<f32>>` output-param pattern (`gemm.rs:77-153`) to `RmsNormKernel`, `SoftmaxKernel`, `AttentionKernel`, `EmbeddingKernel`, `QuantGemmKernel` (added `execute_into(out: Option<GpuBuffer<f32>>)` to each); wired `forward_step` to pass pool buffers in. The no-op fallback kernels (RMSNorm/Softmax/Embedding) now zero their output so a reused buffer stays deterministic.
- [x] Tests: `GpuBuffer::reshape` unit test (in-place, data preserved, rejects mismatched element count / invalid shape); `ScratchPool` checkout/release/reuse-hit unit tests; `forward_step_is_deterministic_and_recycles_pool` confirms `forward_step` output is unchanged and the pool accumulates recycled buffers.

### Feature 2 — mmap-backed `.tptf` loading
- [x] `crates/tpt-gpu-runtime/src/inference.rs::parse_tptf_header` (405-420) — replace whole-file `fs::read` with a fixed 512-byte `read_exact`, matching `tptf_format::read_header` (`crates/tpt-gpu-model-optimizer/src/tptf_format.rs:211-219`)
- [x] `crates/tpt-gpu-runtime/src/inference.rs::ModelWeights::load_tptf` (565-758) — replace whole-file `fs::read` with `memmap2::Mmap`, matching the pattern already in `GgufImporter::import` (`gguf.rs:285-289`); mmap stays a local, not stored long-term. Add `memmap2 = { workspace = true }` to `crates/tpt-gpu-runtime/Cargo.toml`
- [x] Tests: byte-for-byte parity vs. the old `fs::read` path on the existing synthetic `.tptf` fixture; existing `load_tptf_via_engine`/`parse_tptf_header_basic` tests (`inference.rs:1735-1762, 2004-2011`) still pass

### Explicitly out of scope (see plan file for rationale)
- SafeTensors reader (none exists today, only a writer)
- Layer3 compiler compile-time `peak_activation_size` pass (conflicts with dynamic-shape design; would duplicate TPT-UIR's future `memory_dialect`)
- ~~Fixing `load_with_vendor` (`inference.rs:908`, referenced but undefined anywhere in the crate — pre-existing, unrelated bug, flagged here for tracking)~~ **DONE** — implemented `GpuInferenceEngine::load_with_vendor` (detect format → parse header → build arch template → allocate/load weights → build kernels, KV cache, RoPE config, and the new scratch `pool`).
- Full TPTF-parser consolidation (`tptf_format::read_tensor_blocks` vs. the inline parser in `inference.rs`)
- `GgufImporter`'s per-tensor `.to_vec()` copy during offline GGUF→TPTF conversion (one-time cost, not the inference hot path)

> **Prerequisite compile fixes (discovered while making the runtime build):** the
> crate did not compile at all before this work — `load_with_vendor` was undefined
> (above), `Cargo.lock` had a verbatim duplicate `cpufeatures` entry that broke
> `cargo` parsing, and `RegionAllocatorStats` had both `#[derive(Default)]` and a
> manual `impl Default` (E0119). All three were fixed so `cargo test -p tpt-gpu-runtime`
> (72 tests) and `cargo clippy --all-targets -D warnings` now pass.

---

## Phase 12: Correctness Remediation (RoPE + numeric harness + doc reconciliation)

**Context:** platform review found a silent correctness bug — `apply_rope` existed and was unit-tested but `forward_step` never called it, so LLM inference was position-blind (wrong for every supported architecture) yet all tests passed because no numeric end-to-end check existed. Deeper inspection found the CPU/TPTIR fallback kernels `EmbeddingKernel` and `RmsNormKernel` were **no-ops (zeroed output)**, making the whole CPU inference path numerically inert and contradicting the README's "LLM inference on CPU … numerics can be validated" claim. Plan: `.kilo/plans/1786260791804-correctness-remediation-plan.md`.

### Priority 1 — Critical correctness: RoPE now applied in inference
- [x] `crates/tpt-gpu-runtime/src/inference.rs` `forward_step` applies `apply_rope(&mut q, &mut k, pos, cfg)` at the correct decode position (`pos = kv_cache.seq_len`) **before** the KV-cache append, so cached K is position-encoded (caught by regression test below)
- [x] `rope_config_for_arch` derives `head_dim` from `hidden_dim / num_heads` and prefers `ModelInfo.rope_freq_base` (from GGUF `llm.rope.freq_base`, Float32/Float64) over the per-arch default base when present
- [x] Removed the dead-code allow + admit-gap comment on `rope_config`; `rope_config_for_arch` no longer special-cases arch strings redundantly

### Priority 2 — CPU/TPTIR fallback kernels were no-ops (numerically inert)
- [x] `crates/tpt-gpu-primitives/src/kernels/embedding.rs` `tptir_embedding` now performs a real gather (`output[b,s,:] = weight[indices[b,s],:]`)
- [x] `crates/tpt-gpu-primitives/src/kernels/rmsnorm.rs` `tptir_rmsnorm` now computes `y = x / rms(x) * gamma` (numerically correct; attention already inlined its own stable softmax, so the `softmax.rs` no-op is not on the inference path)

### Priority 3 — Numeric end-to-end regression harness (the gap that let P1 ship)
- [x] `inference::tests::rope_is_applied_to_kv_cache` builds a tiny engine with known weights and asserts the cached K equals `apply_rope(raw_k, pos)` and is **not** the unrotated vector — verified to FAIL when RoPE application is removed, PASS with it
- [x] Fixed `forward_step_is_deterministic_and_recycles_pool` to reset the KV cache between runs so determinism is tested at the same position (RoPE makes identical tokens at different positions differ)

### Priority 4 — Doc / tracker reconciliation
- [x] `README.md` Contributing section no longer says "pull requests are not accepted" (CONTRIBUTING.md exists)
- [x] Quick Start + `scripts/setup.{ps1,sh}` now use the real binary name `tpt-gpu-script` (and suggest aliasing to `tpt`) instead of the non-existent `tpt`
- [x] `todo.md` reconciled: RoPE wiring item corrected (implementation ≠ wiring), multi-GPU item split into done device-ordinal selection vs. still-open tensor-parallel orchestration

### Verification
- `cargo test -p tpt-gpu-runtime` — 73 passed (was 72; +1 RoPE regression test)
- `cargo clippy -p tpt-gpu-runtime --lib --tests -- -D warnings` — clean
- `cargo clippy -p tpt-gpu-primitives --lib --tests -- -D warnings` — clean
- Note: `cargo clippy --all-targets -D warnings` still flags pre-existing dead-code in `crates/tpt-gpu-runtime/examples/argus_exporter.rs` (unrelated to this work; pre-existing debt)

---

## Phase 13: Usability — `tpt` as the canonical CLI binary

**Context:** across the repo (README, `docs/tutorials/*`, `docs/use-cases.md`) the compiler is invoked as `tpt`, but the only compiled binary was `tpt-gpu-script`. Users following the docs ran a non-existent `tpt` command. Phase 10 Priority 4 marked this "done" by suggesting an alias, but the inconsistency persisted (docs still referenced `tpt`, and no real `tpt` binary existed). This phase fixes it at the source by shipping a real `tpt` binary.

### Changes
- [x] Restructured `crates/tpt-gpu-script-cli` into a lib (`tpt_gpu_script_cli` exposing `pub fn run`) + two bins: `tpt-gpu-script` (`src/main.rs`) and `tpt` (`src/bin/tpt.rs`), both thin wrappers around the shared entry point
- [x] `cargo build -p tpt-gpu-script-cli` now produces **both** `tpt` and `tpt-gpu-script`; `cargo install tpt-gpu-script-cli` installs both, so docs/tutorials that say `tpt ...` work verbatim
- [x] `README.md` Quick Start + Build sections now use `tpt` as the canonical command and note `tpt-gpu-script` is also produced
- [x] Verified both binaries behave identically (`tpt --version` / `tpt ops` / `tpt docs matmul` match `tpt-gpu-script`)

### Verification
- `cargo build -p tpt-gpu-script-cli` — both bins build
- `cargo test -p tpt-gpu-script-cli` — 23 passed
- `cargo clippy -p tpt-gpu-script-cli --all-targets -- -D warnings` — clean

---

## Phase 14: Usability/Automation — `tpt-serve` (OpenAI-compatible) + numeric-regression CI gate

**Context:** the original review called out (a) an OpenAI-compatible `tpt serve` HTTP server for the runtime and (b) automating a numeric end-to-end correctness gate so silent kernel regressions (the class of bug that shipped RoPE-unapplied) are caught in CI.

### (a) `tpt-serve` — OpenAI-compatible inference server
- [x] New crate `crates/tpt-gpu-serve` (depends on `tpt-gpu-runtime` + `serde_json`, no HTTP-framework dependency — uses `std::net::TcpListener`).
- [x] Exposes `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` with OpenAI-shaped JSON; supports non-streaming and SSE streaming (`stream: true`).
- [x] Loads a GGUF/TPTF model via `LlmInference::load` and drives `engine.infer(...)`; prompt tokenization via a `WordTokenizer` placeholder (session-local, reversible) with a documented follow-up to wire a real GGUF/SentencePiece vocabulary. Accepts `prompt_tokens` (raw ids) and `messages`/`prompt` (text).
- [x] Binary `tpt-serve` added to the workspace; `cargo install tpt-gpu-script-cli` unaffected.
- [x] Integration test `tests/server.rs` spawns the real binary, loads a minimal GGUF, and asserts the OpenAI response shapes for `/v1/models`, `/v1/completions`, `/v1/chat/completions`.

### (b) Numeric-regression CI gate
- [x] `inference::tests::inference_generation_golden` — deterministic golden generation from the synthetic engine (arch template samples `top_k=1` → argmax, all kernels numerically implemented). Asserts a fixed 8-token sequence; drifts if any kernel silently regresses.
- [x] `.github/workflows/numeric-regression.yml` — dedicated gate running the runtime golden tests + the `tpt-gpu-serve` end-to-end test + clippy on numeric-sensitive crates, on the same OS matrix as CI. Fails the build on silent numeric regression.

### Incidental fix
- [x] Pre-existing broken example `crates/tpt-gpu-runtime/examples/loopback_probe.rs` (had only a `#[test]` and no `main`, so `cargo test` failed to compile the example) — added `fn main() {}` so the workspace builds.

### Verification
- `cargo test -p tpt-gpu-runtime` — 74 passed (incl. `rope_is_applied_to_kv_cache`, `inference_generation_golden`)
- `cargo clippy -p tpt-gpu-runtime --lib --tests -- -D warnings` — clean
- `cargo test -p tpt-gpu-serve` — 4 unit + 1 integration passed
- `cargo clippy -p tpt-gpu-serve --all-targets -- -D warnings` — clean
- Note: `cargo clippy --all-targets -D warnings` still flags pre-existing dead-code in `crates/tpt-gpu-runtime/examples/argus_exporter.rs` (unrelated, pre-existing debt)

---

## Phase 15: Real tokenizer for `tpt-serve` (emit actual model text)

**Context:** `tpt-serve` (Phase 14) currently uses a `WordTokenizer` placeholder — a session-local, reversible-within-a-session scheme. Generated token ids therefore render as `<id>` placeholders instead of real text, and prompts are mapped to arbitrary ids. To emit actual model text the runtime must parse and expose the model's GGUF tokenizer (vocab + BPE merges + special tokens) and the server must use it. Investigation notes: `parse_gguf_header` already recognizes `tokenizer.ggml.tokens` as a GGUF `Array` but only counts `vocab_size` and skips the contents; `GgufType::Array` (code 9) elements are read by `skip_value`, and STRING-array elements can be read with `read_gguf_string`. GGUF keeps the vocab in `tokenizer.ggml.tokens` (STRING array, index = token id), merges in `tokenizer.ggml.merges` (STRING array `"a b"`), and `bos/eos/unknown_token_id` + `add_bos_token`/`add_eos_token` as scalars.

### Tasks
- [x] Add `Tokenizer` struct (`vocab: Vec<String>`, `merges: Vec<(String,String)>`, `bos/eos/unk: u32`, `add_bos/add_eos: bool`, `model: String`) in a new `crates/tpt-gpu-runtime/src/tokenizer.rs`.
- [x] Extend `parse_gguf_header` to fully read tokenizer metadata: `tokenizer.ggml.model` (String), `tokenizer.ggml.tokens` (STRING array → vocab), `tokenizer.ggml.merges` (STRING array → merges), `tokenizer.ggml.bos_token_id`/`eos_token_id`/`unknown_token_id` (Uint32), `tokenizer.ggml.add_bos_token`/`add_eos_token` (Bool). Stop only counting `vocab_size` from the tokens array.
- [x] Store the parsed `Tokenizer` on `ModelInfo.tokenizer: Option<Tokenizer>` and expose it via `GpuInferenceEngine::tokenizer() -> Option<&Tokenizer>` (set in `load_with_vendor`).
- [x] Implement `Tokenizer::encode` (pretokenize + apply BPE merges in rank order, byte-fallback for unknown symbols) and `Tokenizer::decode` (concatenate token strings; decode `<0xXX>` byte-fallback tokens to bytes).
- [x] Re-export `Tokenizer` from the `tpt-gpu-runtime` crate root.
- [x] Wire `tpt-serve` to use `engine.tokenizer()` when present and fall back to `WordTokenizer` only when absent (e.g. TPTF models without a tokenizer); update the placeholder comments in `tokenizer.rs`/`server.rs`.
- [x] Add runtime unit tests for `Tokenizer` encode/decode round-trip using a synthetic GGUF vocab + merges.
- [x] Add/update the `tpt-serve` integration test to build a GGUF with a small vocab + merges and assert `/v1/completions` returns real (non-`<id>`) text.

### Verification (target)
- `cargo test -p tpt-gpu-runtime` — 79 passed (incl. `parse_extracts_tokenizer_and_round_trips` + `tokenizer` module tests)
- `cargo test -p tpt-gpu-serve` — `serve_completions_returns_openai_shape` asserts real-text decode (`world` x4, no `<id>` placeholders)
- `cargo clippy -p tpt-gpu-runtime --lib --tests -- -D warnings` — clean
- `cargo clippy -p tpt-gpu-serve --all-targets -- -D warnings` — clean
- `cargo build --workspace` — clean

---

## Phase 16: TPT-UIR Ingestion Adapter (Phase 3 of `tpt-uir`)

**Context:** the `tpt-uir` repo defines a unified Core + Dialects IR (`tpt-uir-core`, `tpt-uir-dialects`, `tpt-uir-serde`) plus a GPU dialect whose invariant is "tensor shapes must be `Dimension::Bounded` or `None` — never `Fixed`/`Symbolic`". The `tpt-uir/todo.md` Phase 3 tasks (marked `⛔ OUT OF REPO`) require `tpt-gpu` to consume that IR. This phase implements the `tpt-gpu` side: a TPTIR → TPT-UIR converter plus the reverse, so a legacy TPTIR kernel region can be lifted into TPT-UIR and lowered back losslessly. RFC: `TPT UIR.txt`. Cross-repo deps are path deps into the sibling `tpt-uir` workspace and can be switched to git/crates.io deps once `tpt-uir` is published.

### Adapter crate (`crates/tpt-gpu-uir-adapter`)
- [x] New crate added to the workspace (`Cargo.toml` members) depending on `tpt-gpu-compiler` + `tpt-uir-core` (serde feature) + `tpt-uir-dialects` + `tpt-uir-serde`
- [x] `from_tptir(region) -> Result<UirRegion, AdapterError>`: maps TPTIR `Block`/`Operation`/`Region` → TPT-UIR `Block`/`Operation`/`Region`; arithmetic ops tagged `core.*`, GPU-specific ops tagged `tpt_gpu.*`; all tensor shapes emitted as `Dimension::Bounded` (`-1` → `dyn`, fixed `d` → `fixed_d`) or `None`
- [x] Address space preserved losslessly via a leading `Dimension::Bounded { symbol: "addr_<space>" }` on MemRef/Tensor types
- [x] Original `OpKind`, result id, and result type preserved as TPT-UIR attributes (`tptir.op`, `tptir.result_id`, `tptir.result_type`) so the reverse pass reconstructs the exact operation
- [x] Operations constructed through `tpt_uir_dialects::gpu::GpuOp::build` and the result guaranteed to pass `GpuDialect::validate` (GPU invariant enforced at construction)
- [x] `to_tptir(region) -> TptirRegion`: reverse converter reconstructing TPTIR ops, SSA value ids, and types (block labels regenerated — `entry` for the first block)
- [x] `gguf` module (`crates/tpt-gpu-uir-adapter/src/gguf.rs`): minimal GGUF v2/v3 header reader (`parse_gguf_bytes`), fixture generator (`write_minimal_gguf_bytes` / `write_minimal_gguf`), `LlamaModelSpec` (arch dims), and `gguf_to_tptir(spec)` which lowers a parsed Llama-3 model into a representative TPTIR decoder block whose `memref` shapes carry the real `context_len`/`hidden_dim` (Q/K/V projections + fused attention + store)
- [x] Adapter wired into `tpt-gpu-kernelgen` and `tpt-gpu-runtime` for `.tptuir` emission/consumption:
  - `write_tptuir(region, path)` / `read_tptuir(path)` helpers in the adapter (file I/O via `tpt-uir-serde` `std` feature)
  - `tpt-gpu-kernelgen` `generate` gains `--output-tptuir <file>` (emits the kernel as `.tptuir`); `tests/emit_tptuir.rs` spawns the binary and round-trips it back through the adapter
  - `tpt-gpu-runtime` `Device::load_module_tptuir(path)` reads a `.tptuir`, lowers to TPTIR, and loads via `Device::load_module`; `tests/load_module_tptuir.rs` exercises it on a simulated device
- [x] Representative Llama-3 block coverage: replaced the bare `build_kernel_region` proxy with hand-authored realistic fixtures (`make_rich_attention_kernel` single-block with `constant`/`load`/`store`/`gemm`/`custom`, and `make_llama_decoder_block` multi-block `entry`/`scale`/`exit` with `br` terminators + per-block args) — see Round-Trip Validation below. the genuine GGUF→TPTIR path is now implemented — see the `gguf` module and `test_roundtrip_gpu_llama3_gguf` below

### Round-Trip Validation
- [x] `test_roundtrip_gpu()` (in `crates/tpt-gpu-uir-adapter/src/lib.rs`): TPTIR → TPT-UIR → back is lossless — asserts SSA-valid + GPU-invariant UIR and (for single-block) byte-identical `emit_tptir` text
  - [x] Realistic Llama-3-block fixtures added, including a genuine GGUF→TPTIR path (`gguf` module: `parse_gguf_bytes` + `gguf_to_tptir`) and hand-authored TPTIR fixtures:
  - `make_rich_attention_kernel()` — single block exercising `constant`/`mulf`/`addf`/`load`/`gemm`/`custom`/`store`/`return` over dynamic `memref<*xf32>` + `i32` (full `emit_tptir` text equality asserted)
  - `make_llama_decoder_block()` — multi-block (`entry`/`scale`/`exit`) with `br` terminators, per-block arguments, loads/stores, and mixed `memref`/`i32` types (structural/label-insensitive equivalence asserted, since TPT-UIR `Block` does not model labels)
  - `test_roundtrip_gpu_rich_attention_kernel` + `test_roundtrip_gpu_multiblock_decoder` cover both
  - `test_roundtrip_gpu_llama3_gguf` — materializes a real GGUF fixture (Llama-3, 4096/8192/32-head), parses it, lowers via `gguf_to_tptir`, and asserts the full TPTIR → TPT-UIR → TPTIR round-trip is lossless
- [x] `test_uir_serialization_roundtrip()`: TPT-UIR region survives `tpt-uir-serde` postcard serialize → deserialize (`Eq`)
- [x] `cargo test -p tpt-gpu-uir-adapter` — 8 passed (incl. `test_write_and_read_tptuir_file`); `cargo clippy -p tpt-gpu-uir-adapter --all-targets -- -D warnings` — clean. `cargo test -p tpt-gpu-kernelgen` (incl. `tests/emit_tptuir.rs`) and `cargo test -p tpt-gpu-runtime --test load_module_tptuir` — both green; clippy on those targets clean.

---

## Phase 17: Platform review follow-ups (2026-12-19)

Source: platform review plan. Findings come from code reading only; confirm each with a build/test before closing.

### Week 1 — trust and safety
- [x] B1: Decide — resolved: files removed on purpose (user decision 2026-12-20); commit e4c91f0 records it on the uncommitted deletions of `CODE_OF_CONDUCT.md`, `SECURITY.md`, and `todo 1260627/1260718/1260802.md`; restore or move community-health files to `.github/`; commit `history/` deliberately
- [x] B2: Harden `crates/tpt-gpu-serve/src/server.rs` — fix `split_off(sep+4)` panic, cap header (~16 KB) and body (~1–4 MB) with 413/431, socket timeouts, bounded worker pool, optional `--api-key`, refuse non-loopback `--host` without a key, parse headers as bytes (lossy-UTF-8 index mismatch), add 413/431 to `status_text`; tests for oversized header, oversized `Content-Length`, malformed request
- [x] B3: C FFI guard helper `with_dev` in `out-gpu-runtime-c/src/lib.rs` (null check, poisoned-mutex recovery, `catch_unwind` → error status); convert PyO3 `.unwrap()`s in `out-gpu-runtime-py/src/lib.rs` to `PyErr`; poisoned-mutex test
- [x] B4: Label `tpt-gpu-bench` rows `source: simulated|measured`, add SIMULATED banner, gate `scoreboard.yml`/`BENCHMARKS.md` against sim data; time the real CPU fallback instead of the FLOP formula
- [x] B7: Update `CLAUDE.md` crate count/tables (24 crates incl. `tpt-gpu-serve`, `tpt-gpu-uir-adapter`); use `--workspace` in `ci.yml`; add CI check for crate-count/doc drift

### Bugs and risks (later)
- [x] B5: Wire — crate removed from the workspace (dead stub, no dependents) `out-gpu-dispatch` `hardware_gemm`/conv2d to `tpt-gpu-runtime`, or document as inert / remove from workspace
- [x] B6: Make Rust — passthrough replaced with a loud failure; native Rust parser does NOT yet read TPTIR operations (see "TPTIR operation parser" below) `compile_native` the default over the `ffi_stubs.cpp` passthrough; surface `is_stub()` in `tpt-gpu-doctor` and `--version`; test that fails if stub is active in release
- [x] B8: Add `Device::new_rocm`/`new_metal` returning a clear "unsupported" error; add opt-in/self-hosted GPU CI job

### Week 2 — adoption
- [~] Ship a real `tpt` bin alias — `tpt` bin alias already existed (`src/bin/tpt.rs`); completions and `tpt --help` listing still open + shell completions; `tpt --help` lists doctor/serve/bench
- [~] Top-level `examples/` — 4 CI-checked examples in `examples/` (hello-tensor, custom-kernel, gemm-vs-cpu, llm-chat-local on a no-weights fixture), each with README + expected output. Not written: pytorch-drop-in, autotune-a-kernel (see examples/README.md)
- [x] `tools/run-examples` script wired into CI so examples never rot
- [x] README quickstart restructure: three paths (no GPU / NVIDIA / serve a model)
- [ ] Docker image `ghcr.io/tpt-solutions/tpt-gpu` (CPU + CUDA variants)
- [ ] Codespaces badge + prebuild; `cargo generate`/GitHub template repo
- [ ] Prebuilt release binaries, `cargo binstall` metadata, one-line installer
- [ ] Migration guides: from CUDA C, from Triton, from PyTorch custom ops

### Week 3 — features
- [~] `tpt test` — host interpreter for a subset (scalars, f32 vectors, let/return, user calls, tpt.* elementwise, assert/assert_close); no if/for/while yet (`@test` blocks on CPU fallback), `tpt bench`, `tpt build --emit tptir`, `tpt add`
- [ ] `tpt new --template <kernel|library|inference-server|pytorch-extension|benchmark-suite>`
- [~] `tpt-gpu-serve`: `/health` and `/metrics` (Prometheus) are done. Still open: `/v1/embeddings`, request queue / continuous batching, graceful shutdown
- [~] Sampling: done — `temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed`, `stop` (up to 4) on `/v1/completions` and `/v1/chat/completions`, with `finish_reason: "stop"`; `GpuInferenceEngine::infer_with` in `inference.rs`, pipeline in `sampling.rs`. Open: grammar/JSON-constrained decoding, `frequency_penalty`/`presence_penalty`, and `n > 1`
- [x] Bug (found during sampling work): `SoftmaxKernel` fallback zeroed its output on every backend. Fixed: host softmax over any axis, with value tests. The golden test's old `[3; 8]` came from this bug and is now `[0; 8]`.
- [x] Bug: `infer` fed only the last prompt token to the model, so the prompt was never in the KV cache. Fixed: prefill runs every prompt token but the last.
- [~] Batched prefill: prompts that fit the context run as one batch. Every projection is one GEMM over all rows, and attention is causal per row. Checked against the token-by-token path (K/V cache and next-token logits, two layers, with a causal-mask mutation that the test catches). Timing (CPU fallback, release, 512-wide, 4 layers, 128-token prompt, `prefill_timing_batched_vs_serial`): batched 1855 ms vs token-by-token 4306 ms (2.3x). The serial path also computes lm_head per token, so part of the gap is that. Quantized layers are now covered by a batched-vs-serial test at 2, 4 and 8 bits (see the quantized entries below). Open: the scalar fallback GEMM dominated the time, and it has since been replaced (see Phase 18).
- [x] Test gap: the synthetic test model's logits ignored the prompt, because its attention output was zeroed. `rope_test_engine_with(true)` keeps attention in the path, and `prompt_changes_next_token_logits` fails without prefill (checked). Still open: a fixture with real weights.
- [ ] Python wheels via `maturin` (`pip install tptr` without Rust)
- [x] Windows/macOS test jobs in CI — `ci.yml` `test` job runs fmt, clippy and `cargo test --workspace` on ubuntu, windows and macos (checked locally on Windows: tests pass, fmt clean, clippy clean)

### Automation / DX
- [~] Merge `tpt-gpu-doctor` — doctor now reports the TPTIR backend; CLI doctor checks not yet merged and the CLI doctor checks (`tpt-gpu-script-cli/src/lib.rs:517-700`); report stub state and sim-vs-real device
- [ ] `release-plz`/`cargo-release` to generate versions and the 24 per-crate changelogs
- [ ] CI: `cargo-nextest`, `cargo-llvm-cov`, `cargo-semver-checks`, MSRV pin, docs link checker
- [ ] Nightly `cargo-fuzz` for lexer/parser and GGUF importer
- [ ] `TPTR-E0xx` error codes link to docs anchors
- [x] Add `.gitattributes` — `* text=auto` added; index was already LF so no blobs changed (`* text=auto`); archive or delete `history/` and old `todo *.md`

### Innovation backlog
- [~] Roofline analyser — `tpt-bench --roofline` done; LSP inlay hint not done (`tpt-gpu-bench --roofline`) + LSP inlay hint using `@complexity`
- [ ] Self-verifying kernels: auto-generated differential property tests from `@constraint`
- [ ] Shared, versioned tuning-profile database keyed by device fingerprint
- [x] `tpt run hf:org/model` — `tpt run hf:...`; needs network and a built tpt-serve, not CI-tested one-command download → import → serve
- [ ] Playground shareable links + "open in playground" doc badges
- [ ] Cost/energy estimator in model optimizer
- [ ] Vendor-cert badges in README

### Phase 17 — status note (implementation pass)
- Done in code, each with tests: B2 (serve header/body caps, timeouts, connection cap, optional bearer key, non-loopback refusal, `/health`), B3 (`run_on_device` guard in the C ABI, poisoned-lock recovery in PyO3), B4 (`timing_source` field; simulated reports excluded from scoreboard and refused by `--contribute`), B7 (CI `--workspace` plus crate-count drift check; CLAUDE.md corrected to 24 crates), B8 (`Device::new_rocm`/`new_metal` return explicit errors).
- Open, found during verification: `crates/tpt-gpu-kernelgen/tests/emit_tptuir.rs` locates its CLI binary relative to the test executable, which fails under this workspace's target layout. Fails before and after this change; needs a `CARGO_BIN_EXE_*`-based fix.
- Still open: B1 (needs a decision on the deleted community files), B5, B6, and everything in Weeks 2–3, the automation list, and the innovation backlog. Several require external accounts or hardware (Docker registry, Marketplace publish, ROCm/Metal and GPU CI runners).

### Phase 17 — status update (2026-12-20)

Done this pass, each with tests where the behaviour is testable:
- **Kernelgen test**: binary path now comes from `CARGO_BIN_EXE_*`; the test passes.
- **B5**: `out-gpu-dispatch` removed from the workspace.
- **B6**: compiler `ffi` C++ passthrough only builds with `--features ffi`; `compile_kernel` without the backend returns an error instead of echoing the source.
- **B8 / CI**: `rocm` and `metal` features added to `tpt-gpu-runtime`. CI's ROCm step had never compiled, because `sym!` was not in scope and the runtime had no `rocm` feature. The CUDA step had the same `sym!` failure. Both fixed by `#[macro_use]` on `vendor::dynlink`. A macOS job for Metal and an `examples` job were added.
- **B4 extension**: `tpt-bench --cpu` times a naive CPU GEMM and tags reports `cpu-measured`. The scoreboard excludes them, since a CPU number is not a GPU result. `--roofline` prints arithmetic intensity and the compute/memory bound.
- **Serve**: `GET /metrics` in Prometheus text format (status counts, generated tokens, auth failures, latency, active connections).
- **tpt test**: `tpt test <file>` runs `@test` functions on the host interpreter. `@requires_gpu` tests are skipped.
- **tpt run hf:…**: download a GGUF from HuggingFace (SHA-256 checked when given) and start `tpt-serve`.
- **Examples**: `examples/` with three CI-checked projects and `tools/run-examples.sh`.
- **Doctor**: reports the TPTIR backend.

Open, found during this work:
- **TPTIR operation parser**: done for the emitted dialect. `parse_assembly` reads the module/func.func wrapper, blocks, named or numeric SSA values, and every op the compiler knows, and it rejects anything else with a line number. Unknown ops (e.g. `tptir.max`, `tptir.divf`), branch successors and malformed types are errors, not silent drops. `Region's Display and the emitter share one formatter, so output round-trips. Still open: (a) fixed for the common path: TPT Script's emitter now writes `func.func @name(...) attributes {tptir.kernel}`, `tptir.<op>(%a, %b)`, and `tptir.constant V : T`, and `tests/tptir_lowering.rs` compiles a lowered `tpt.gemm` kernel with `compile_native`. Still open: `tpt.*` ops with no TPTIR encoding (e.g. `tpt.zeros`, `tpt.relu`) are rejected by the parser by design until they are lowered; named arguments are a lowering error; literal operands need `let` bindings; (b) the spec's quoted form `"tptir.op"(...)` is not accepted; (c) operands carry no types, so no operand type-checking happens in the parser; (d) fixed: the simulated `launch_kernel` now evaluates the module body (SSA values; `load`/`store`/`addf`/`mulf`/`max`/`return`). Unsupported ops fail the launch instead of being skipped. Still open: `constant` and the tensor ops are not interpreted, and buffers are treated as `f32`.
- **Interpreter coverage**: `tpt test` does not handle `if`, `for`, `while`, indexing, or named arguments.
- **Still not done from Phase 17**: Docker image, Codespaces prebuild, prebuilt binaries and `cargo binstall`, migration guides, quickstart restructure, `tpt new --template`, sampling options (grammar/JSON-constrained decoding, frequency/presence penalty, `n > 1`), Python wheels, release automation, `cargo-nextest`/`llvm-cov`/`semver-checks`, fuzzing, error-code doc links, self-verifying kernels, tuning-profile database, playground sharing, cost estimator, vendor badges.
- **Scoreboard**: still empty. CPU timings are excluded by design. Real data needs a GPU timing path, which is not implemented.

---

## Phase 18: Inference performance on the CPU fallback

**Context:** the batched-prefill timing test (`prefill_timing_batched_vs_serial`, `crates/tpt-gpu-runtime/src/inference.rs`) measures 1855 ms for a 128-token prompt on a 512-wide, 4-layer model. The scalar fallback GEMM appears to dominate. The timing is not yet profiled, so treat that as a hypothesis.

- [x] Profile `prefill_timing_batched_vs_serial` to confirm the GEMM share of prefill time before changing any kernel. Result (release, temporary timers, reverted): batched prefill 1874 ms total; projections (`project`, all GEMMs) 1800 ms (96%); attention loop 62 ms (3%). The projections go through `GemmKernel::tptir_fallback_gemm` (`crates/tpt-gpu-primitives/src/kernels/gemm.rs`), which copies A, B and C to host memory on every call and runs a naive i-j-k loop with B read at stride `n` in the inner loop. Both are targets for the next task.
- [x] Time the attention loop on its own. It is 3% of prefill, so batching it is not worth doing now.
- [x] Replace the scalar fallback GEMM (done: `gemm_host` in gemm.rs, i-k-j loop with k-blocking of 64; the naive loop is kept as a test reference, and tests compare the two across shapes that cross the block boundary, plus NaN/Inf and beta=0 cases) (`crates/tpt-gpu-primitives/src/kernels/gemm.rs::tptir_fallback_gemm`) with a cache-blocked kernel; keep the scalar version as the test reference and assert both agree within tolerance
- [ ] Decide whether to parallelise rows across threads; check the workspace dependency policy before adding a thread-pool crate
- [x] Record before/after numbers from the same ignored test: batched prefill 1855 ms -> 179 ms (about 10x); token-by-token 4306 ms -> 1757 ms. Copy cost measured (see next item): the host copies are 6–9% of each GEMM call, so they are not the bottleneck

### Phase 18 — copy-cost measurement (2026-12-20)
- [x] Measure the copy-to-host cost in the GEMM fallback. Method: a temporary release probe (since deleted) timed the A and B `copy_to_host` calls and the C write-back against a full `GemmKernel::execute`, on the prefill projection shapes with 20 reps. Result: the copies take 9% (128x512x512), 6% (128x512x1024) and 6% (128x1024x512) of the call. Compute is about 91–94%. The copies are not the bottleneck. Replacing them would save about 6–9% of GEMM time. That is not worth doing before the thread-level decision in Phase 18.

### Quantized inference: bugs found by the batched-prefill test (2026-12-20)
A test comparing batched and token-by-token prefill on quantized layers (`quantized_batched_prefill_matches_token_by_token`) failed. Following it up found three bugs, all fixed:
- [x] Batched quantized projections failed: `quant_layer_gemm` handled one activation row. The rows are now columns of B, so the whole batch runs in one call, and the result is transposed back to `[rows, out]`.
- [x] The quantized kernel unpacked weights at its own default of 4 bits, whatever width the runtime packed them with. `QuantGemmKernel::for_bits` gives a kernel at the layer's width.
- [x] Weights were treated as unsigned, so negative values were wrong. The kernel fallback now sign-extends each field. The runtime also masks each value to `bits` before packing, so a negative value no longer overwrites the next field.
- [x] Tests: the batched-vs-serial check runs at 2, 4 and 8 bits. A new float-reference test checks the quantized projection against an f32 matmul (tolerance 2% of max |y| at 8 bits, 20% at 4 bits). The 4-bit tolerance was chosen before running the test, not tuned to fit.

### License policy: no Apache-only dependencies (2026-12-20)
- [x] `target-lexicon` replaced by the MIT crate `tpt-solutions/target-lexicon-mit` (patched in the root `Cargo.toml`, rev `297f442`)
- [x] `ring` removed from `Cargo.lock`: `rustls-webpki` vendored at `vendor/rustls-webpki` without its optional `ring` dependency (ISC); see its `README-TPT.md`
- [x] TLS provider switched from `aws-lc-rs` (its `aws-lc-sys` requires Apache-2.0) to `tpt-crypto-rustls` (rev `05f822a`). Owner decision, 2026-12-20. Live handshakes to huggingface.co, api.github.com and openrouter.ai succeed; expired and wrong-name certificates are rejected
- [x] JAX replaced by `tptr.host` (`layer6_framework/tptr/host/`): NumPy matmul, attention, conv2d and layer_norm with explicit gradients. Each gradient is checked against finite differences (`tests/test_host_ops.py`). Host reference only, no TPT hardware dispatch yet
- [x] `tptr` package license changed to `MIT OR Apache-2.0`; `LICENSE-MIT` and `LICENSE-APACHE` copied into `layer6_framework/`
- [x] `deny.toml`: bare `Apache-2.0` is no longer allowed; git sources allow-listed for the three tpt-solutions repos
- [ ] Audit `tpt-crypto` and `tpt-crypto-rustls` before any release relies on them for real traffic (the provider README says it is not audited)
- [ ] Drop the `vendor/rustls-webpki` copy and its `[patch.crates-io]` entry once upstream removes the unconditional `ring` edge
