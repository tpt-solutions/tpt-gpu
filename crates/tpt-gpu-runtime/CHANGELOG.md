# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Versioning note.** This crate is published to
> [crates.io](https://crates.io) as part of the TPT GPU workspace at `0.1.0`.
> `0.1.x` is pre-1.0, so the public API is **not yet guaranteed stable** and may
> change in a `0.2.0` release.

---
## [Unreleased]

Pending changes for the next crate release after `0.1.0`.

### Added

- `Device::load_module_tptuir(path)` — compile a TPT-UIR file into a runnable `Kernel` (via `tpt-gpu-uir-adapter`).
- GGUF tokenizer (`tokenizer.rs`) exposing the model's vocabulary, BPE merges, and special tokens; `tpt-serve` uses it to emit real model text.
- `GpuInferenceEngine::load_with_vendor` — end-to-end constructor (format detection → header parse → arch template → weight load → kernels, KV cache, RoPE, scratch pool).
- Multi-GPU device selection for the CUDA backend via `Device::new_cuda(id)`.
- Numeric end-to-end regression test `inference_generation_golden`.

### Fixed

- RoPE is now applied at the correct decode position in `forward_step`. Previously the RoPE code existed but was never called, so inference was position-blind. Regression test `rope_is_applied_to_kv_cache`.
- `LlmInference` engine compilation fixes and wiring of the `load_with_vendor` constructor.
- Clippy `-D warnings` failures (dead code, unused imports) in the `argus_exporter` and `loopback_probe` examples.

### Changed

- Depends on `tpt-gpu-uir-adapter` for TPT-UIR module loading.
- `tokio`, `ureq`, `toml`, and `cc` dependency bumps (Dependabot) are lock-file updates only; no public API change.

## [0.1.0]

### Added

- Initial release: Core GPU runtime: three-tier allocator, priority scheduler with aging, kernel launch, LLM inference engine, and sliding-window KV cache.
- Published as part of the TPT GPU `0.1.0` workspace release.

---

*For workspace-wide changes, see the [root CHANGELOG](../../CHANGELOG.md).*
