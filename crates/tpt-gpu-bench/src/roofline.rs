//! Roofline analysis (`--roofline`).
//!
//! For each GEMM case, computes arithmetic intensity (FLOPs per byte of ideal
//! DRAM traffic, f32 operands) and, when device peaks are supplied, whether the
//! case is compute- or memory-bound and the attainable GFLOPS ceiling:
//!
//! `attainable = min(peak_compute, intensity × peak_bandwidth)`
//!
//! Only GEMM has a traffic model here. Other kinds are reported as `n/a`.

use serde_json::Value;

use crate::config::BenchCase;

#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub label: String,
    pub flops: u64,
    pub bytes: Option<u64>,
    pub intensity: Option<f64>,
    pub attainable_gflops: Option<f64>,
    pub bound: Option<&'static str>,
}

/// Ideal f32 traffic for `C = A·B`: read A (m×k), read B (k×n), write C (m×n).
pub fn gemm_bytes(params: &Value) -> Option<u64> {
    let m = params.get("M")?.as_u64()?;
    let n = params.get("N")?.as_u64()?;
    let k = params.get("K")?.as_u64()?;
    Some(4 * (m * k + k * n + m * n))
}

/// Compute roofline points. Peaks are in TFLOPS and GB/s.
pub fn analyse(
    cases: &[BenchCase],
    peak_tflops: Option<f64>,
    peak_gbps: Option<f64>,
) -> Vec<Point> {
    cases
        .iter()
        .map(|case| {
            let bytes = if case.kind == "gemm" {
                gemm_bytes(&case.params)
            } else {
                None
            };
            let intensity = bytes.map(|b| case.flops as f64 / b as f64);
            let (attainable_gflops, bound) = match (intensity, peak_tflops, peak_gbps) {
                (Some(ai), Some(tf), Some(bw)) => {
                    let compute_gflops = tf * 1e3;
                    let memory_gflops = ai * bw;
                    if memory_gflops < compute_gflops {
                        (Some(memory_gflops), Some("memory"))
                    } else {
                        (Some(compute_gflops), Some("compute"))
                    }
                }
                _ => (None, None),
            };
            Point {
                label: case.label.clone(),
                flops: case.flops,
                bytes,
                intensity,
                attainable_gflops,
                bound,
            }
        })
        .collect()
}

pub fn print(points: &[Point], peak_tflops: Option<f64>, peak_gbps: Option<f64>) {
    match (peak_tflops, peak_gbps) {
        (Some(tf), Some(bw)) => println!(
            "Roofline ceilings: compute {tf} TFLOPS, bandwidth {bw} GB/s, ridge at {:.1} FLOP/byte\n",
            tf * 1e3 / bw
        ),
        _ => println!(
            "No device peaks given (--peak-tflops/--peak-gbps): showing arithmetic intensity only.\n"
        ),
    }
    println!(
        "{:44} {:>12} {:>12} {:>14} {:>10}",
        "case", "FLOP/byte", "bytes", "attainable", "bound"
    );
    for p in points {
        let ai = p
            .intensity
            .map(|x| format!("{x:.2}"))
            .unwrap_or_else(|| "n/a".into());
        let bytes = p
            .bytes
            .map(|b| b.to_string())
            .unwrap_or_else(|| "n/a".into());
        let att = p
            .attainable_gflops
            .map(|g| format!("{g:.1} GFLOPS"))
            .unwrap_or_else(|| "n/a".into());
        let bound = p.bound.unwrap_or("n/a");
        println!(
            "{:44} {:>12} {:>12} {:>14} {:>10}",
            p.label, ai, bytes, att, bound
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn gemm_case(m: u64, n: u64, k: u64) -> BenchCase {
        BenchCase {
            kind: "gemm".into(),
            label: format!("gemm_{m}x{n}x{k}"),
            params: json!({"M": m, "N": n, "K": k}),
            flops: 2 * m * n * k,
        }
    }

    #[test]
    fn square_gemm_traffic_and_intensity() {
        // 1024³: flops = 2·1024³, bytes = 4·3·1024² → intensity = 1024/6 ≈ 170.7
        let pts = analyse(&[gemm_case(1024, 1024, 1024)], None, None);
        assert_eq!(pts[0].bytes, Some(4 * 3 * 1024 * 1024));
        let ai = pts[0].intensity.unwrap();
        assert!((ai - 1024.0 / 6.0).abs() < 1e-9);
        assert_eq!(pts[0].bound, None);
    }

    #[test]
    fn small_gemm_is_memory_bound_under_realistic_peaks() {
        // Ridge for 10 TFLOPS / 500 GB/s is 20 FLOP/byte. A 4×4×4 GEMM is far below.
        let pts = analyse(&[gemm_case(4, 4, 4)], Some(10.0), Some(500.0));
        assert_eq!(pts[0].bound, Some("memory"));
    }

    #[test]
    fn large_gemm_is_compute_bound_under_realistic_peaks() {
        let pts = analyse(&[gemm_case(4096, 4096, 4096)], Some(10.0), Some(500.0));
        assert_eq!(pts[0].bound, Some("compute"));
        assert_eq!(pts[0].attainable_gflops, Some(10_000.0));
    }

    #[test]
    fn non_gemm_cases_have_no_traffic_model() {
        let case = BenchCase {
            kind: "attention".into(),
            label: "attn".into(),
            params: json!({}),
            flops: 1000,
        };
        let pts = analyse(&[case], Some(10.0), Some(500.0));
        assert_eq!(pts[0].bytes, None);
        assert_eq!(pts[0].bound, None);
    }
}
