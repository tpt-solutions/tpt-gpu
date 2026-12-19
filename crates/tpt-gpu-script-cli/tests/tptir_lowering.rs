//! TPT Script → TPTIR lowering must produce text the layer3 compiler accepts.

use tpt_gpu_script_core::compile_full;

fn lower(src: &str) -> String {
    let (_, output) = compile_full(src).expect("TPT Script should compile");
    output.tptir_source
}

#[test]
fn gpu_gemm_kernel_lowers_to_compilable_tptir() {
    let src = r#"
@requires_gpu(true)
fn matmul(a: Tensor[f32, m, k], b: Tensor[f32, k, n], c: Tensor[f32, m, n]) {
    tpt.gemm(a, b, c)
}
"#;
    let tptir = lower(src);
    assert!(tptir.contains("func.func @matmul"), "{tptir}");
    assert!(tptir.contains("tptir.gemm(%a, %b, %c)"), "{tptir}");
    tpt_gpu_compiler::compile_native(&tptir, "tptisa")
        .unwrap_or_else(|e| panic!("layer3 rejected emitted TPTIR: {e}\n{tptir}"));
}

#[test]
fn unknown_operation_is_rejected_by_layer3_with_its_name() {
    // `tpt.zeros` has no TPTIR encoding yet; the parser must say so instead
    // of accepting it.
    let src = r#"
@requires_gpu(true)
fn k() {
    let z = tpt.zeros([4, 4])
}
"#;
    let tptir = lower(src);
    let err = tpt_gpu_compiler::compile_native(&tptir, "tptisa").unwrap_err();
    assert!(err.contains("zeros"), "{err}");
}
