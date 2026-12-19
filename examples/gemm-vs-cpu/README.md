# gemm-vs-cpu

Measures this host's naive f32 GEMM with `tpt-bench --cpu`. This is a real
measurement, but it is a CPU number, not a GPU result. Reports are tagged
`cpu-measured` and never enter the community scoreboard.

```
cargo run --release -p tpt-gpu-bench -- --config examples/gemm-vs-cpu/bench.toml --cpu --output target/example-results
```

Expected output: one line per case with a GFLOPS figure, then
`2/2 cases valid (0 correctness failures)`. The GFLOPS values depend on your
machine. Run with `--release`, because a debug build is much slower.

To see the arithmetic-intensity analysis for the same cases, without timing:

```
cargo run -p tpt-gpu-bench -- --config examples/gemm-vs-cpu/bench.toml --roofline --peak-tflops 20 --peak-gbps 900
```
