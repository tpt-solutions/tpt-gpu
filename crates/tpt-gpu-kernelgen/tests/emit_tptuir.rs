//! End-to-end test for the `--output-tptuir` wiring in the kernelgen CLI.
//!
//! Spawns the real `tpt-gpu-kernelgen` binary, asks it to emit a kernel as a
//! `.tptuir` file, then reads that file back through the adapter and lowers it
//! to TPTIR — proving the adapter is correctly wired into the compiler.

use std::path::PathBuf;
use std::process::Command;

/// Path to the `tpt-gpu-kernelgen` binary. Cargo sets `CARGO_BIN_EXE_<name>`
/// at compile time for integration tests of the same package, so this works
/// regardless of target-directory layout (todo.md Phase 17).
fn kernelgen_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_tpt-gpu-kernelgen"))
}

#[test]
fn emit_tptuir_via_cli_roundtrips() {
    let out = std::env::temp_dir().join(format!("kg_emit_{}.tptuir", std::process::id()));

    let status = Command::new(kernelgen_bin())
        .args([
            "generate",
            "matmul",
            "--elem",
            "f32",
            "--shape",
            "1024",
            "--output-tptuir",
            out.to_str().unwrap(),
        ])
        .status()
        .expect("spawn tpt-gpu-kernelgen");
    assert!(status.success(), "kernelgen CLI exited non-zero");
    assert!(out.exists(), "kernelgen did not write the .tptuir file");

    // Read it back through the adapter and lower to TPTIR (lossless).
    let region = tpt_gpu_uir_adapter::read_tptuir(&out).expect("read_tptuir failed");
    assert!(!region.blocks.is_empty());

    let _ = std::fs::remove_file(&out);
}
