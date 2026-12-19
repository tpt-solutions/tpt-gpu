#!/usr/bin/env bash
# Run the CI-checked examples and verify their output. Exits non-zero on any failure.
#
#   tools/run-examples.sh            # run all CI examples
#
# Examples that need a model, a GPU, or Python packages are documented in
# examples/README.md and are not run here.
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

if [ "$fail" -ne 0 ]; then
    echo; echo "examples: FAILED"; exit 1
fi
echo; echo "examples: all passed"
