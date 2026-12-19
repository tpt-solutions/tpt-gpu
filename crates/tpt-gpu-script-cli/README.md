# tpt-gpu-script-cli

Command-line interface for the TPT Script compiler — the `tpt` binary (also installed as `tpt-gpu-script`).

## Overview

`tpt-gpu-script-cli` exposes `tpt-gpu-script-core`'s full pipeline (lex → parse → type-check → codegen) as a command-line tool. It compiles `.tpts` source files to TPTIR or Rust output.

`cargo install tpt-gpu-script-cli` installs **both** the `tpt` and `tpt-gpu-script` binaries, so either name works.

## Installation

```sh
cargo install tpt-gpu-script-cli
```

## Usage

```sh
tpt check my_kernel.tpts        # type-check only
tpt compile my_kernel.tpts -o out.rs   # compile to Rust + TPTIR (single combined output file)
tpt run my_kernel.tpts          # compile and run
tpt ops                         # list all standard-library operations
tpt docs matmul                 # show docs for one operation
tpt modules                     # list standard-library modules
tpt inspect matmul              # inspect one standard-library operation
tpt doctor                      # environment health check
tpt new my_project              # scaffold a project with tpt.toml
```

Run `tpt` with no arguments, or with an unknown subcommand, for the full list.

## License

Dual-licensed under MIT or Apache 2.0 WITH LLVM-exception. See [LICENSE-MIT](../../LICENSE-MIT) / [LICENSE-APACHE](../../LICENSE-APACHE) for details.
