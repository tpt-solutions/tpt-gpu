#!/usr/bin/env bash
# Run the CI-checked examples and verify their output. Exits non-zero on any failure.
#
#   tools/run-examples.sh            # run all CI examples
#
# Examples that need a model download, a GPU, or extra Python packages are
# documented in examples/README.md and are not run here. llm-chat-local runs
# on a generated fixture with the Python standard library only.
set -euo pipefail
cd "$(dirname "$0")/.."

fail=0
note() { printf '\n== %s\n' "$1"; }

note "hello-tensor: tpt test"
out=$(cargo run -q -p tpt-gpu-script-cli --bin tpt -- test examples/hello-tensor/main.tpts)
echo "$out"
grep -q "test result: 3 passed, 0 failed, 0 skipped" <<<"$out" || { echo "FAIL hello-tensor"; fail=1; }

note "custom-kernel: tpt test"
out=$(cargo run -q -p tpt-gpu-script-cli --bin tpt -- test examples/custom-kernel/main.tpts)
echo "$out"
grep -q "test result: 2 passed, 0 failed, 0 skipped" <<<"$out" || { echo "FAIL custom-kernel"; fail=1; }

note "gemm-vs-cpu: measured CPU reference timing"
out_dir=$(mktemp -d)
out=$(cargo run -q --release -p tpt-gpu-bench -- \
    --config examples/gemm-vs-cpu/bench.toml --cpu --output "$out_dir")
echo "$out"
grep -q "2/2 cases valid" <<<"$out" || { echo "FAIL gemm-vs-cpu (validity)"; fail=1; }
ls "$out_dir"/cpu-reference-*.json >/dev/null 2>&1 || { echo "FAIL gemm-vs-cpu (no cpu-reference report)"; fail=1; }
grep -q '"timing_source": "cpu-measured"' "$out_dir"/cpu-reference-*.json \
    || { echo "FAIL gemm-vs-cpu (report not tagged cpu-measured)"; fail=1; }

note "gemm-vs-cpu: roofline analysis"
out=$(cargo run -q -p tpt-gpu-bench -- \
    --config examples/gemm-vs-cpu/bench.toml --roofline --peak-tflops 20 --peak-gbps 900)
echo "$out"
grep -q "gemm_128x128x128" <<<"$out" || { echo "FAIL gemm-vs-cpu (roofline)"; fail=1; }

note "llm-chat-local: serve a fixture model and chat with it"
# Python is needed for the stdlib-only fixture writer and chat client.
PY=""
for cand in "${PYTHON:-}" python3 python; do
    [ -n "$cand" ] || continue
    if "$cand" -c 'import sys' >/dev/null 2>&1; then PY=$cand; break; fi
done
if [ -z "$PY" ]; then
    echo "FAIL llm-chat-local (no working python; set PYTHON=...)"; fail=1
else
    cargo build -q -p tpt-gpu-serve
    serve_bin=target/debug/tpt-serve
    [ -f "$serve_bin.exe" ] && serve_bin="$serve_bin.exe"
    chat_dir=$(mktemp -d)
    port=18080
    "$PY" examples/llm-chat-local/make_fixture.py "$chat_dir/tiny.gguf" >/dev/null
    "$serve_bin" --model "$chat_dir/tiny.gguf" --port "$port" >"$chat_dir/serve.log" 2>&1 &
    serve_pid=$!
    trap 'kill "$serve_pid" 2>/dev/null || true' EXIT
    ready=0
    for _ in $(seq 1 60); do
        if curl -fs "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ready=1; break; fi
        sleep 1
    done
    if [ "$ready" -ne 1 ]; then
        echo "FAIL llm-chat-local (server did not become healthy)"; cat "$chat_dir/serve.log"; fail=1
    elif reply=$("$PY" examples/llm-chat-local/chat.py --url "http://127.0.0.1:$port" --message "hello"); then
        echo "reply: $reply"
    else
        echo "FAIL llm-chat-local (no reply)"; cat "$chat_dir/serve.log"; fail=1
    fi
    kill "$serve_pid" 2>/dev/null || true
    trap - EXIT
fi

if [ "$fail" -ne 0 ]; then
    echo; echo "examples: FAILED"; exit 1
fi
echo; echo "examples: all passed"
