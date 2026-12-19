# Examples

Each example is a small project with a README that gives the command and the
expected output. The examples marked **CI** are run by `tools/run-examples.sh`
on every push. CI checks their output, so they stay correct.

| Example | What it shows | Needs | Status |
|---|---|---|---|
| [hello-tensor](hello-tensor/README.md) | TPT Script basics and `@test` functions | nothing | **CI** |
| [custom-kernel](custom-kernel/README.md) | a fused kernel whose behaviour is pinned by tests | nothing | **CI** |
| [gemm-vs-cpu](gemm-vs-cpu/README.md) | measured CPU reference GEMM and roofline analysis | nothing | **CI** |
| [llm-chat-local](llm-chat-local/README.md) | serve a fixture model with `tpt-serve` and chat with it over the OpenAI API | Python 3 (stdlib only) | **CI** (fixture has no weights) |

Run all CI examples:

```
bash tools/run-examples.sh
```

## One-command model run

`tpt run hf:<owner>/<repo>/<file>.gguf` downloads a GGUF from HuggingFace into
`~/.tpt/models/`, checks its SHA-256 when you pass `--sha256`, and starts
`tpt-serve` on it. It needs network access and a built `tpt-serve`, so it is not
run in CI.

```
cargo build -p tpt-gpu-serve
tpt run hf:TheBloke/Llama-2-7B-GGUF/llama-2-7b.Q4_K_M.gguf --port 8080
curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}],"max_tokens":32}'
```

## Not yet written

These are planned, not implemented. They are listed so nobody assumes they exist.

- **pytorch-drop-in**: swap a `matmul` for `tptr`. Blocked on a working compiled
  backend for the Python package, and on PyTorch in CI.
- **autotune-a-kernel**: an end-to-end run of `tpt-gpu-kernel-optimizer`. Needs
  a device that can measure kernels, so it cannot be a CI check yet.
- **custom-kernel to hardware**: `tpt test` runs kernels on the host
  interpreter. Running them on a GPU needs the TPTIR compiler (see todo.md,
  "TPTIR operation parser").
