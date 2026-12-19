# tpt-gpu-runtime

TPT Runtime — core allocator, scheduler, and kernel launch library for the TPT GPU stack.

## Overview

`tpt-gpu-runtime` implements the fundamental GPU runtime services used across the TPT compute platform:

- **Three-tier allocator** — Slab (fast path) → Buddy (medium) → Fallback (system)
- **Priority queue scheduler** — with aging to prevent starvation
- **Kernel launch** — `KernelConfig`, `ArgumentBuffer`, `KernelHandle`
- **LLM inference engine** — routes forward-pass ops through layer5 kernel handles; auto-detects CUDA → ROCm → Metal → TPTIR
- **KV cache** — sliding-window host-side K/V cache for indefinite-length decoding
- **Module loading** — `Device::load_module(tptir_text)` compiles TPTIR text into a runnable `Kernel`; `Device::load_module_tptuir(path)` does the same from a TPT-UIR file
- **GGUF tokenizer** — exposes the model's vocabulary, BPE merges, and special tokens
- **Multi-GPU** — `Device::new_cuda(id)` selects a CUDA device by index
- **Vendor-aware engine** — `GpuInferenceEngine::load_with_vendor` loads a GGUF model with the vendor backend you choose

## Usage

```toml
[dependencies]
tpt-gpu-runtime = "0.1"
```

## License

Dual-licensed under MIT or Apache 2.0 WITH LLVM-exception. See [LICENSE-MIT](../../LICENSE-MIT) / [LICENSE-APACHE](../../LICENSE-APACHE) for details.
